"""Node classification through relational prompt completion."""
import torch
from torch.utils.data import Dataset
from data_provider.relation_graph_loader import RelationSeqDataset
from exp.exp_basic import (finetune_parser, build_model_args, make_loaders,
                           fit, resolve_device, set_seed)
from models.RelationalDiffusion_NodeCls import RelationalDiffusionNodeCls


def parse_args():
    return finetune_parser(__doc__, "./data/node/Cora").parse_args()


def node_label(item):
    if "label" in item:
        return int(torch.as_tensor(item["label"]).item())
    root = int(torch.as_tensor(item["root_local_idx"]).item())
    return int(torch.as_tensor(item["y"]).view(-1)[root])


class SeqLabelRemapDataset(Dataset):
    def __init__(self, base_dataset, label_map):
        self.base_dataset, self.label_map = base_dataset, label_map
    def __len__(self):
        return len(self.base_dataset)
    def __getitem__(self, index):
        item = dict(self.base_dataset[index])
        item["label"] = torch.tensor(self.label_map[node_label(item)])
        return item


def _forward_root_logits_from_batch(model, batch, device, targets=None):
    x = batch["edge_seq"].float().to(device)
    mask = batch["padding_mask"].to(device)
    edges = batch["sorted_edge_index"].to(device)
    roots = batch.get("root_local_idx", batch.get("root_local"))
    if roots is None:
        raise ValueError("Node samples must include root_local_idx; a query cannot be guessed.")
    roots = torch.as_tensor(roots, device=device).long().view(-1)
    n_nodes = torch.as_tensor(batch["num_nodes_list"], device=device).long().view(-1)
    indices = ((roots >= 0) & (roots < n_nodes)).nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return (None, None, None) if targets is not None else (None, None)
    y = None if targets is None else targets.index_select(0, indices)
    scores, loss = model(x.index_select(0,indices), edges.index_select(0,indices),
                         mask.index_select(0,indices), roots.index_select(0,indices), targets=y,
                         gpe=batch["edge_gpe"].to(device).index_select(0,indices) if batch.get("edge_gpe") is not None else None)
    return (scores, indices, loss) if targets is not None else (scores, indices)


def forward_batch(model, batch, training):
    labels = batch["label"].long().view(-1)
    device = batch["edge_seq"].device
    if training:
        scores, indices, loss = _forward_root_logits_from_batch(model, batch, device, targets=labels)
    else:
        scores, indices = _forward_root_logits_from_batch(model, batch, device)
        loss = None
    if scores is None:
        raise ValueError("Batch contains no valid node queries")
    return scores, labels.index_select(0, indices), loss


def accuracy(target, scores):
    return float((target == scores.argmax(-1)).float().mean())


def run_finetune_subgraphs(cfg):
    set_seed(cfg.seed)
    base = RelationSeqDataset(cfg.data_path)
    labels = sorted({node_label(item) for item in base})
    label_map = {label:i for i,label in enumerate(labels)}
    data = SeqLabelRemapDataset(base, label_map)
    loaders, splits = make_loaders(data, cfg)
    args = build_model_args(cfg, data[0], resolve_device(cfg.device))
    model = RelationalDiffusionNodeCls(args, len(labels))
    return fit(model, loaders, forward_batch, accuracy, "accuracy", cfg,
               {"label_map":label_map, "splits":splits})


if __name__ == "__main__":
    run_finetune_subgraphs(parse_args())
