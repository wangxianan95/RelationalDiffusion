"""Relation-type ranking for queried node pairs."""
import torch
from torch.utils.data import Dataset
from data_provider.relation_graph_loader import RelationSeqDataset
from exp.exp_basic import (finetune_parser, build_model_args, make_loaders,
                           fit, resolve_device, set_seed)
from models.RelationalDiffusion import RelationalPromptCompletion


def parse_args():
    return finetune_parser(__doc__, "./data/link/FB15K237").parse_args()


def _tensor_scalar(v, default=-1):
    if torch.is_tensor(v):
        if v.numel() == 0:
            return int(default)
        return int(v.view(-1)[0].item())
    if isinstance(v, (int, float)):
        return int(v)
    return int(default)


def extract_link_label(sample):
    if "label" in sample:
        return _tensor_scalar(sample["label"], default=-1)
    edge_types = sample.get("edge_types", None)
    root_edge_local = sample.get("root_edge_local", None)
    if torch.is_tensor(edge_types) and torch.is_tensor(root_edge_local) and root_edge_local.numel() > 0:
        idx = int(root_edge_local.view(-1)[0].item())
        if 0 <= idx < int(edge_types.numel()):
            return int(edge_types.view(-1)[idx].item())
    return -1


class LinkSeqLabelDataset(Dataset):
    def __init__(self, base_dataset, label_map):
        self.base_dataset = base_dataset
        self.label_map = label_map
        self.indices = []
        for i in range(len(base_dataset)):
            label = extract_link_label(base_dataset[i])
            if label in label_map:
                self.indices.append(i)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        item = dict(self.base_dataset[self.indices[idx]])
        raw_label = extract_link_label(item)
        item["label"] = torch.tensor(self.label_map[int(raw_label)], dtype=torch.long)
        return item


class RelationalDiffusionLinkCls(RelationalPromptCompletion):
    def __init__(self, args, num_classes):
        super().__init__(args, num_classes=num_classes, task_type="relation")


def _forward_link_logits_from_batch(model, batch, device, targets=None):
    x = batch["edge_seq"].float().to(device)
    valid = batch["padding_mask"].to(device)
    edges = batch["sorted_edge_index"].to(device)
    if "root_u_local" not in batch or "root_v_local" not in batch:
        raise ValueError("Relation samples require root_u_local and root_v_local.")
    u = torch.as_tensor(batch["root_u_local"], device=device).long().view(-1)
    v = torch.as_tensor(batch["root_v_local"], device=device).long().view(-1)
    n = torch.as_tensor(batch["num_nodes_list"], device=device).long().view(-1)
    indices = ((u>=0)&(v>=0)&(u<n)&(v<n)).nonzero(as_tuple=True)[0]
    if indices.numel()==0:
        return (None,None,None) if targets is not None else (None,None)
    roots = torch.stack([u,v],dim=-1).index_select(0,indices)
    query_edges = edges.index_select(0,indices)
    query_valid = valid.index_select(0,indices).clone()
    # Mask query pair before using its feature/structure as context. Cached
    # features must already have been built without held-out/query edges.
    pair_mask = ((query_edges[:,0]==roots[:,:1]) & (query_edges[:,1]==roots[:,1:2]))
    reverse_mask = ((query_edges[:,0]==roots[:,1:2]) & (query_edges[:,1]==roots[:,:1]))
    query_valid &= ~(pair_mask | reverse_mask)
    y = None if targets is None else targets.index_select(0,indices)
    scores, loss = model.query(x.index_select(0,indices), query_valid,
                               edge_index=query_edges, roots=roots, targets=y,
                               gpe=batch["edge_gpe"].to(device).index_select(0,indices) if batch.get("edge_gpe") is not None else None)
    return (scores,indices,loss) if targets is not None else (scores,indices)


def forward_batch(model, batch, training):
    labels = batch["label"].long().view(-1)
    device = batch["edge_seq"].device
    if training:
        scores, indices, loss = _forward_link_logits_from_batch(model, batch, device, targets=labels)
    else:
        scores, indices = _forward_link_logits_from_batch(model, batch, device)
        loss = None
    if scores is None:
        raise ValueError("Batch contains no valid relation queries")
    return scores, labels.index_select(0, indices), loss


def relation_mrr(target, scores):
    true = scores.gather(1, target[:, None])
    rank = 1 + (scores > true).sum(-1) + ((scores == true).sum(-1)-1)/2
    return float((1/rank).mean())


def run_finetune_link(cfg):
    set_seed(cfg.seed)
    base = RelationSeqDataset(cfg.data_path)
    labels = sorted({extract_link_label(item) for item in base} - {-1})
    label_map = {label:i for i,label in enumerate(labels)}
    data = LinkSeqLabelDataset(base, label_map)
    loaders, splits = make_loaders(data, cfg)
    args = build_model_args(cfg, data[0], resolve_device(cfg.device))
    model = RelationalDiffusionLinkCls(args, len(labels))
    return fit(model, loaders, forward_batch, relation_mrr, "mrr", cfg,
               {"label_map":label_map, "splits":splits})


if __name__ == "__main__":
    run_finetune_link(parse_args())
