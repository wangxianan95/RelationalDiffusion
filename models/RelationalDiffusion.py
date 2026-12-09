"""Edge-token diffusion and shared relational prompt completion.

This revision replaces the order-dependent patch snapshot. Historical snapshot
checkpoints are intentionally not loaded silently into the revised architecture.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.EncDec import TransformerEncoder, Diffusion
from layers.edge_builder import EdgeBuilder
from layers.relation_gpe import RelationGPE
from data_provider.relation_graph_loader import graph_to_edge_sequence
from utils.masking import masked_mse

ARCHITECTURE_VERSION = "edge_token_prompt_completion_v2"


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.patch_len != 1 or args.stride != 1:
            raise ValueError("Paper-aligned edge tokens require patch_len=stride=1; old patch checkpoints are incompatible.")
        self.input_len = args.input_len
        self.max_edges = getattr(args, "max_edges", args.input_len)
        self.d_model = args.d_model
        self.edge_dim = args.enc_in
        self.input_edge_dim = getattr(args, "edge_input_dim", args.enc_in)
        self.task_name = args.task_name
        self.pred_len = args.pred_len
        self.patch_len = self.stride = 1
        self.use_norm = bool(args.use_norm)
        self.node_in_dim = getattr(args, "node_in_dim", self.input_edge_dim)
        self.edge_attr_dim = getattr(args, "edge_attr_dim", 0)
        self.input_edge_proj = (nn.Linear(self.input_edge_dim, self.edge_dim)
                                if self.input_edge_dim != self.edge_dim else nn.Identity())
        self.input_layer_norm = nn.LayerNorm(self.edge_dim, elementwise_affine=False)
        self.enc_embedding = nn.Linear(self.edge_dim, self.d_model)
        self.gpe_encoding = nn.Linear(getattr(args, "gpe_dim", self.d_model), self.edge_dim)
        self.edge_builder = EdgeBuilder(
            node_in_dim=self.node_in_dim,
            node_hidden_dim=getattr(args, "node_hidden_dim", self.d_model),
            edge_feat_dim=self.edge_dim, edge_attr_dim=self.edge_attr_dim,
            gnn_layers=getattr(args, "gnn_layers", 2), dropout=args.dropout,
            gnn_type=getattr(args, "gnn_type", "GAT"),
        )
        self.relation_gpe = RelationGPE(getattr(args, "rw_steps", 8),
                                        getattr(args, "gpe_dim", self.d_model), dropout=args.dropout)
        self.diffusion = Diffusion(args.time_steps, args.device, args.scheduler)
        self.encoder = TransformerEncoder(
            d_model=self.d_model, num_heads=args.n_heads,
            num_layers=args.e_layers, feedforward_dim=args.d_ff, dropout=args.dropout)
        self.projection = nn.Linear(self.d_model, self.edge_dim)
        self.time_projection = nn.Sequential(nn.Linear(self.d_model, self.d_model),
                                              nn.SiLU(), nn.Linear(self.d_model, self.d_model))

    def project_input_edge(self, x):
        if x.size(-1) == self.edge_dim:
            return x
        if x.size(-1) != self.input_edge_dim:
            raise ValueError(f"edge feature width {x.size(-1)} does not match {self.input_edge_dim} or {self.edge_dim}")
        return self.input_edge_proj(x)

    def reconstruction_target(self, x):
        x = self.project_input_edge(x)
        return self.input_layer_norm(x) if self.use_norm else x

    def prepare_context(self, x, padding_mask=None, gpe=None):
        if x.dim() != 3:
            raise ValueError("edge_seq must have shape [batch, edges, features]")
        if padding_mask is None:
            padding_mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        padding_mask = padding_mask.bool().to(x.device)
        if padding_mask.shape != x.shape[:2]:
            raise ValueError("padding_mask shape must match the edge sequence")
        # Keep all positions up to the last valid token; never silently drop tails.
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0) + 1
        length = max(1, int((positions * padding_mask).max().item())) if x.size(1) else 0
        if length == 0:
            x = x.new_zeros(x.size(0), 1, x.size(-1))
            padding_mask = torch.zeros(x.size(0), 1, dtype=torch.bool, device=x.device)
            length = 1
        x = x[:, :length]
        padding_mask = padding_mask[:, :length]
        tokens = self.reconstruction_target(x)
        if gpe is not None:
            tokens = tokens + self.gpe_encoding(gpe[:, :length].to(tokens))
        return tokens, padding_mask

    def timestep_embedding(self, t):
        half = self.d_model // 2
        rates = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        angles = t.float().view(-1, 1) * rates.view(1, -1)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if emb.size(-1) < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.size(-1)))
        return self.time_projection(emb.to(self.enc_embedding.weight.dtype))

    def denoise(self, tokens, t, valid_mask):
        if (~valid_mask.any(dim=1)).any():
            raise ValueError("Denoiser needs at least one valid token per sequence")
        z = self.enc_embedding(tokens) + self.timestep_embedding(t).unsqueeze(1)
        hidden = self.encoder(z, is_mask=False, key_padding_mask=~valid_mask)
        return self.projection(hidden)

    def pretrain(self, x, gpe=None, padding_mask=None):
        target = self.reconstruction_target(x)
        if gpe is not None:
            target = target + self.gpe_encoding(gpe.to(target))
        valid = (torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
                 if padding_mask is None else padding_mask.bool())
        noisy, _, t = self.diffusion(target)
        return self.denoise(noisy, t, valid)

    def encode(self, x, gpe=None, padding_mask=None):
        tokens, valid = self.prepare_context(x, padding_mask, gpe)
        return self.denoise(tokens, torch.zeros(x.size(0), dtype=torch.long, device=x.device), valid)

    def _build_from_graph_batch(self, batch):
        if "x_list" not in batch:
            return batch["edge_seq"], batch.get("edge_gpe"), batch.get("padding_mask")
        seqs, masks, gpes = [], [], []
        for x, edges, attrs, n in zip(batch["x_list"], batch["edge_index_list"],
                                      batch["edge_attr_list"], batch["num_nodes_list"]):
            features, _ = self.edge_builder(x, edges, attrs)
            seq, mask, _ = graph_to_edge_sequence(edges, features, self.max_edges, n)
            pe = self.relation_gpe(edges, n)
            pe_seq, _, _ = graph_to_edge_sequence(edges, pe, self.max_edges, n)
            seqs.append(seq); masks.append(mask); gpes.append(pe_seq)
        return torch.stack(seqs), torch.stack(gpes), torch.stack(masks)

    def forward(self, batch_x, batch_gpe=None, batch_padding_mask=None):
        if isinstance(batch_x, dict):
            batch_x, derived_gpe, derived_mask = self._build_from_graph_batch(batch_x)
            batch_gpe = derived_gpe if batch_gpe is None else batch_gpe
            batch_padding_mask = derived_mask if batch_padding_mask is None else batch_padding_mask
        if self.task_name == "pretrain":
            return self.pretrain(batch_x, batch_gpe, batch_padding_mask)
        return self.encode(batch_x, batch_gpe, batch_padding_mask)


class RelationalPromptCompletion(nn.Module):
    """One shared denoiser; labels are decoded by cosine similarity, not an MLP.

    A task bank permits one binary prompt per molecular assay. Prediction holds
    observed edges and the task prompt clean, and denoises one Gaussian result
    token in a single network pass. Training jointly denoises the full sequence.
    """
    def __init__(self, args, num_classes, task_type="node", num_tasks=1):
        super().__init__()
        self.backbone = Model(args)
        self.task_type = task_type
        self.num_classes = int(num_classes)
        self.num_tasks = int(num_tasks)
        self.task_prompts = nn.Parameter(torch.randn(num_tasks, args.enc_in) * 0.02)
        self.result_embeddings = nn.Parameter(torch.randn(num_tasks, num_classes, args.enc_in))
        self.query_roles = nn.Linear(4, args.enc_in, bias=False)
        self.inference_seed = int(getattr(args, "inference_seed", 0))
        self.task_batch_size = int(getattr(args, "task_batch_size", 8))
        if self.task_batch_size < 1 or self.num_classes < 2 or self.num_tasks < 1:
            raise ValueError("Need positive task batch size, at least one task and two classes")

    def load_pretrained(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        if any(k.startswith("backbone.") for k in state):
            state = {k[len("backbone."):]: v for k,v in state.items() if k.startswith("backbone.")}
        try:
            self.backbone.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError("Checkpoint does not match this revised edge-token architecture. Old patch/MLP snapshot checkpoints require retraining; parameters were not silently skipped.") from error

    def _context(self, edges, padding_mask, edge_index=None, roots=None, gpe=None):
        context, valid = self.backbone.prepare_context(edges, padding_mask, gpe)
        if roots is not None:
            if edge_index is None:
                raise ValueError("Query tasks require sorted_edge_index and root node IDs")
            edge_index = edge_index[:, :, :context.size(1)].to(edges.device)
            roots = roots.to(edges.device).long().view(edges.size(0), -1)
            if (roots < 0).any():
                raise ValueError("query root IDs must be nonnegative")
            src, dst = edge_index[:, 0], edge_index[:, 1]
            role = torch.zeros(*src.shape, 4, dtype=context.dtype, device=context.device)
            role[..., 0] = (src == roots[:, :1]).to(context.dtype)
            role[..., 1] = (dst == roots[:, :1]).to(context.dtype)
            if roots.size(1) > 1:
                role[..., 2] = (src == roots[:, 1:2]).to(context.dtype)
                role[..., 3] = (dst == roots[:, 1:2]).to(context.dtype)
            context = context + self.query_roles(role) * valid.unsqueeze(-1)
        return context, valid

    def _complete(self, context, valid, task_ids, targets=None, target_mask=None):
        b = context.size(0)
        prototypes = F.normalize(self.result_embeddings[task_ids], dim=-1)
        prompt = self.task_prompts[task_ids].unsqueeze(1)
        if targets is None:
            # Fixed Gaussian initialization makes evaluation invariant to loader
            # batch order and does not reset or consume the training RNG.
            gen = torch.Generator(device="cpu").manual_seed(self.inference_seed)
            result = torch.randn(1, 1, context.size(-1), generator=gen).to(context).expand(b, -1, -1)
            tokens = torch.cat([context, prompt, result], dim=1)
            t = torch.full((b,), self.backbone.diffusion.time_steps - 1, dtype=torch.long, device=context.device)
            full_valid = torch.cat([valid, torch.ones(b, 2, dtype=torch.bool, device=valid.device)], dim=1)
            output = self.backbone.denoise(tokens, t, full_valid)
            pred_result = output[:, -1]
            scores = F.cosine_similarity(pred_result.unsqueeze(1), prototypes, dim=-1)
            return scores, None
        targets = targets.long().view(-1)
        if ((targets < 0) | (targets >= self.num_classes)).any():
            raise ValueError("label index outside result-token vocabulary")
        result = prototypes[torch.arange(b, device=context.device), targets].unsqueeze(1)
        clean = torch.cat([context, prompt, result], dim=1)
        noisy, _, t = self.backbone.diffusion(clean)
        full_valid = torch.cat([valid, torch.ones(b, 2, dtype=torch.bool, device=valid.device)], dim=1)
        output = self.backbone.denoise(noisy, t, full_valid)
        observed = torch.ones(b, dtype=torch.bool, device=context.device) if target_mask is None else target_mask.bool().view(-1)
        weight = full_valid & observed.unsqueeze(1)
        # Stop target gradients: reconstruction must not directly shrink its own
        # learnable targets. Unit-norm label tokens keep their scale defined.
        loss = masked_mse(output, clean, weight)
        scores = F.cosine_similarity(output[:, -1].unsqueeze(1), prototypes, dim=-1)
        return scores, loss

    def query(self, edges, padding_mask, edge_index=None, roots=None, targets=None, gpe=None):
        context, valid = self._context(edges, padding_mask, edge_index, roots, gpe)
        task_ids = torch.zeros(edges.size(0), dtype=torch.long, device=edges.device)
        return self._complete(context, valid, task_ids, targets=targets)

    def graph(self, edges, padding_mask, targets=None, target_mask=None, gpe=None):
        context, valid = self._context(edges, padding_mask, gpe=gpe)
        b = edges.size(0)
        all_scores, losses = [], []
        observed_counts = []
        for start in range(0, self.num_tasks, self.task_batch_size):
            task_ids = torch.arange(start, min(start+self.task_batch_size, self.num_tasks), device=edges.device)
            k = task_ids.numel()
            c = context.unsqueeze(1).expand(-1, k, -1, -1).reshape(b*k, context.size(1), -1)
            v = valid.unsqueeze(1).expand(-1, k, -1).reshape(b*k, valid.size(1))
            ids = task_ids.unsqueeze(0).expand(b, -1).reshape(-1)
            y = None if targets is None else targets[:, start:start+k].reshape(-1)
            m = None if target_mask is None else target_mask[:, start:start+k].reshape(-1)
            scores, loss = self._complete(c, v, ids, y, m)
            all_scores.append(scores.reshape(b, k, self.num_classes))
            if loss is not None:
                # Reweight chunk means by the count of valid sequence positions.
                count = (v.sum(-1)+2).to(context.dtype)
                if m is not None:count = count*m.to(count)
                losses.append(loss * count.sum())
                observed_counts.append(count.sum())
        scores = torch.cat(all_scores, dim=1)
        loss = None if not losses else sum(losses)/torch.stack(observed_counts).sum().clamp_min(1)
        return scores, loss
