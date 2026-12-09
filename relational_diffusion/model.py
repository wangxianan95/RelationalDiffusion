"""Topological edge tokenization and prompted diffusion (Sections 4 and C)."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv


@dataclass
class ModelConfig:
    input_dim: int = 4096
    node_dim: int = 112
    edge_dim: int = 224
    gat_heads: int = 4
    layers: int = 4
    heads: int = 8
    feedforward: int = 448
    dropout: float = 0.1
    diffusion_steps: int = 1000
    rw_steps: int = 8
    max_edges: int = 2048


class EdgeTokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.input_dim, config.node_dim)
        self.gat = nn.ModuleList([
            GATConv(config.node_dim, config.node_dim, heads=config.gat_heads,
                    concat=False, dropout=config.dropout) for _ in range(2)
        ])
        self.dropout = nn.Dropout(config.dropout)
        self.edge_projection = nn.Linear(2 * config.node_dim + 4, config.edge_dim)
        self.rw_projection = nn.Linear(config.rw_steps, config.edge_dim)

    def forward(self, graph):
        x, edges = graph["x"], graph["edge_index"]
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError("Node features must be frozen text embeddings of the configured width")
        if edges.shape[1] > self.config.max_edges:
            raise ValueError("Sample the raw graph to the edge budget before tokenization")
        structure, rwpe = graph["structure"], graph["rwpe"]
        if structure.shape != (edges.shape[1], 4):
            raise ValueError("Each edge needs four endpoint structural scalars")
        if rwpe.shape != (x.shape[0], self.config.rw_steps):
            raise ValueError("RWPE must provide all configured return probabilities per node")
        h = self.input_projection(x)
        h = self.dropout(F.gelu(self.gat[0](h, edges)))
        h = self.gat[1](h, edges)
        src, dst = edges
        edge = self.edge_projection(torch.cat((h[src], h[dst], structure), dim=-1))
        topology = self.rw_projection((rwpe[src] + rwpe[dst]) * 0.5)
        return edge + topology


class DenoisingTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config.edge_dim
        block = nn.TransformerEncoderLayer(
            d_model=config.edge_dim, nhead=config.heads,
            dim_feedforward=config.feedforward, dropout=config.dropout,
            activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(
            block, config.layers, norm=nn.LayerNorm(config.edge_dim),
            enable_nested_tensor=False)
        self.output = nn.Linear(config.edge_dim, config.edge_dim)

    def forward(self, tokens, timesteps, valid):
        if not valid.any(dim=1).all():
            raise ValueError("Every sequence must contain an observed edge or prompt/result token")
        half = self.width // 2
        frequencies = torch.exp(-math.log(10000.) * torch.arange(
            half, device=tokens.device, dtype=torch.float32) / max(half - 1, 1))
        angles = timesteps.float()[:, None] * frequencies[None]
        time = torch.cat((angles.sin(), angles.cos()), dim=-1)
        time = F.pad(time, (0, self.width - time.shape[-1])).to(tokens)
        # No edge-index positional embeddings and no causal attention mask.
        hidden = self.encoder(tokens + time[:, None], src_key_padding_mask=~valid)
        return self.output(hidden)


class RelationalDiffusion(nn.Module):
    def __init__(self, config=None, num_classes=None, task="node", num_assays=1):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        if c.diffusion_steps < 1 or c.edge_dim % c.heads or c.max_edges < 1:
            raise ValueError("Invalid diffusion steps, attention width, or edge budget")
        self.tokenizer = EdgeTokenizer(c)
        self.denoiser = DenoisingTransformer(c)
        self.task = task
        self.num_assays = num_assays
        if num_classes is not None:
            if num_classes < 2 or num_assays < 1:
                raise ValueError("At least two outcomes and one assay are required")
            # Multi-label molecular tasks use one binary completion per assay.
            self.prompts = nn.Parameter(torch.randn(num_assays, c.edge_dim) * 0.02)
            self.results = nn.Parameter(torch.randn(num_assays, num_classes, c.edge_dim) * 0.02)
        else:
            self.register_parameter("prompts", None)
            self.register_parameter("results", None)
        steps = torch.linspace(0, c.diffusion_steps, c.diffusion_steps + 1)
        cumulative = torch.cos(((steps / c.diffusion_steps + 0.008) / 1.008) * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(0, 0.999)
        # Index 0 is the clean state. Training uses t in {1, ..., T}.
        self.register_buffer("alpha_bar", torch.cat((torch.ones(1), (1 - betas).cumprod(0))))

    def pack(self, graphs):
        if not graphs:
            raise ValueError("Empty graph batch")
        sequences = [self.tokenizer(graph) for graph in graphs]
        length = max(1, max(sequence.shape[0] for sequence in sequences))
        tokens = torch.stack([F.pad(x, (0, 0, 0, length - x.shape[0])) for x in sequences])
        lengths = torch.tensor([x.shape[0] for x in sequences], device=tokens.device)
        valid = torch.arange(length, device=tokens.device)[None] < lengths[:, None]
        return tokens, valid

    def corrupt(self, clean, timesteps=None, generator=None):
        if timesteps is None:
            timesteps = torch.randint(1, self.config.diffusion_steps + 1,
                                      (clean.shape[0],), device=clean.device, generator=generator)
        noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
        alpha = self.alpha_bar[timesteps][:, None, None]
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise, timesteps

    @staticmethod
    def reconstruction_loss(output, clean, valid):
        # Eq. (7)/(8): sum over valid tokens/features, expectation over samples.
        return ((output - clean).square().sum(-1) * valid).sum(-1).mean()

    def pretrain_loss(self, graphs, generator=None):
        clean, valid = self.pack(graphs)
        keep = valid.any(-1)
        if not keep.any():
            raise ValueError("Edge-only pretraining needs at least one nonempty graph")
        clean, valid = clean[keep], valid[keep]
        noisy, t = self.corrupt(clean, generator=generator)
        return self.reconstruction_loss(self.denoiser(noisy, t, valid), clean, valid)

    def _prompted(self, context, valid, assay_ids, labels=None, generator=None, result_noise=None):
        if self.prompts is None:
            raise ValueError("Configure task outcome embeddings before fine-tuning")
        b = context.shape[0]
        prompt = self.prompts[assay_ids, None]
        full_valid = torch.cat((valid, torch.ones(b, 2, dtype=torch.bool, device=valid.device)), -1)
        if labels is not None:
            if not torch.all(labels == labels.long()) or (labels < 0).any() or (labels >= self.results.shape[1]).any():
                raise ValueError("Result labels must be integer outcome indices in the task vocabulary")
            result = self.results[assay_ids, labels.long(), None]
            clean = torch.cat((context, prompt, result), 1)
            noisy, t = self.corrupt(clean, generator=generator)
            return self.reconstruction_loss(self.denoiser(noisy, t, full_valid), clean, full_valid)
        if result_noise is None:
            result_noise = torch.randn(b, 1, context.shape[-1], device=context.device,
                                       dtype=context.dtype, generator=generator)
        tokens = torch.cat((context, prompt, result_noise), 1)
        t = torch.full((b,), self.config.diffusion_steps, device=context.device, dtype=torch.long)
        prediction = self.denoiser(tokens, t, full_valid)[:, -1]
        return F.cosine_similarity(prediction[:, None], self.results[assay_ids], dim=-1)

    def task_loss(self, graphs, labels, generator=None):
        context, valid = self.pack(graphs)
        labels = labels.reshape(len(graphs), self.num_assays)
        observed = torch.isfinite(labels)
        if not observed.any():
            return None
        row, assay = observed.nonzero(as_tuple=True)
        # Chunk completion sequences to bound memory for 128-assay molecules.
        total, count = context.sum() * 0, 0
        for start in range(0, row.numel(), 32):
            r, a = row[start:start+32], assay[start:start+32]
            value = self._prompted(context[r], valid[r], a, labels[r, a], generator)
            total = total + value * r.numel()
            count += r.numel()
        return total / count

    def predict(self, graphs, generator=None, result_noise=None):
        context, valid = self.pack(graphs)
        outputs = []
        for assay in range(self.num_assays):
            ids = torch.full((len(graphs),), assay, dtype=torch.long, device=context.device)
            outputs.append(self._prompted(context, valid, ids, generator=generator, result_noise=result_noise))
        return torch.stack(outputs, 1)

    def forward(self, graphs, labels=None):
        if self.prompts is None:
            return self.pretrain_loss(graphs)
        return self.predict(graphs) if labels is None else self.task_loss(graphs, labels)

    def load_backbone(self, checkpoint):
        state = checkpoint["model_state_dict"]
        expected = {k for k in self.state_dict() if k not in ("prompts", "results")}
        backbone = {k: v for k, v in state.items() if k not in ("prompts", "results")}
        if set(backbone) != expected:
            raise ValueError("Pretraining checkpoint does not contain the matching complete backbone")
        self.load_state_dict({**self.state_dict(), **backbone}, strict=True)
