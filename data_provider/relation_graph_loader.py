"""Edge-token caches, batching and reproducible data partitions."""
from pathlib import Path
import torch
from torch.utils.data import Dataset


def sort_edges(edge_index, edge_feat, num_nodes=None):

    src = edge_index[0].long()
    dst = edge_index[1].long()
    if num_nodes is None:
        base = int(dst.max().item()) + 1 if dst.numel() > 0 else 1
    else:
        base = int(num_nodes) + 1
    key = src * base + dst
    order = torch.argsort(key)
    edge_index = edge_index[:, order]
    edge_feat = edge_feat[order]
    return edge_index, edge_feat


def graph_to_edge_sequence(edge_index, edge_feat, max_edges, num_nodes=None):


    sorted_edge_index, sorted_edge_feat = sort_edges(edge_index, edge_feat, num_nodes)
    num_edges = sorted_edge_feat.size(0)
    feat_dim = sorted_edge_feat.size(-1)

    if num_edges >= max_edges:
        seq = sorted_edge_feat[:max_edges]
        seq_edge_index = sorted_edge_index[:, :max_edges]
        mask = torch.ones(max_edges, dtype=torch.bool, device=sorted_edge_feat.device)

        return seq, mask, seq_edge_index
    pad_len = max_edges - num_edges
    feat_pad = torch.zeros(
        pad_len,
        feat_dim,
        dtype=sorted_edge_feat.dtype,
        device=sorted_edge_feat.device,
    )
    edge_pad = torch.full(
        (2, pad_len),
        -1,
        dtype=sorted_edge_index.dtype,
        device=sorted_edge_index.device,
    )
    seq = torch.cat([sorted_edge_feat, feat_pad], dim=0)
    seq_edge_index = torch.cat([sorted_edge_index, edge_pad], dim=1)
    mask = torch.cat(
        [
            torch.ones(num_edges, dtype=torch.bool, device=sorted_edge_feat.device),
            torch.zeros(pad_len, dtype=torch.bool, device=sorted_edge_feat.device),
        ],
        dim=0,
    )
    return seq, mask, seq_edge_index


class RelationSeqDataset(Dataset):
    def __init__(self, dataset_dir):
        super().__init__()
        path = Path(dataset_dir)
        manifest_path = path / "manifest.pt"
        if not manifest_path.exists():
            raise ValueError(f"manifest.pt not found in {dataset_dir}")
        self.manifest = torch.load(manifest_path, map_location="cpu")
        self.graph_files = self.manifest.get("graph_files", [])
        self.base_dir = path

    def __len__(self):
        return len(self.graph_files)

    def __getitem__(self, index):
        file_path = self.base_dir / self.graph_files[index]
        data = torch.load(file_path, map_location="cpu")

        data["edge_seq"] = data["edge_seq"].float()
        return data


def seq_collate_fn(batch):
    if len(batch) == 0:
        raise ValueError("batch is empty")

    edge_seq = torch.stack([item["edge_seq"] for item in batch], dim=0)
    padding_mask = torch.stack([item["padding_mask"] for item in batch], dim=0)
    sorted_edge_index = torch.stack([item["sorted_edge_index"] for item in batch], dim=0)
    num_nodes_list = [item["num_nodes"] for item in batch]

    output = {
        "edge_seq": edge_seq,
        "padding_mask": padding_mask,
        "sorted_edge_index": sorted_edge_index,
        "num_nodes_list": num_nodes_list,
    }


    keys_to_skip = {"edge_seq", "padding_mask", "sorted_edge_index", "num_nodes"}
    first_item = batch[0]
    for key in first_item.keys():
        if key in keys_to_skip:
            continue


        if all(key in item for item in batch):
            vals = [item[key] for item in batch]
            if all(torch.is_tensor(v) for v in vals):
                try:
                    output[key] = torch.stack(vals, dim=0)
                except Exception:
                    output[key] = vals
            else:
                output[key] = vals

    return output


def independent_split_indices(total, seed=42, train_ratio=0.6, val_ratio=0.2, explicit=None):
    """Validate explicit sample IDs or create deterministic disjoint partitions."""
    if total < 3:
        raise ValueError("Need at least three examples for independent train/val/test sets")
    if explicit is not None:
        required = {"train", "val", "test"}
        if not required.issubset(explicit):
            raise ValueError("Explicit splits must define train, val, and test indices")
        splits = {k: [int(i) for i in explicit[k]] for k in required}
        seen = set()
        for name in ("train", "val", "test"):
            ids = splits[name]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError(f"{name} split is empty or repeats sample IDs")
            if min(ids) < 0 or max(ids) >= total or seen.intersection(ids):
                raise ValueError("Split IDs are out of range or overlap across partitions")
            seen.update(ids)
        return splits
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than one")
    train_size = max(1, int(total * train_ratio))
    val_size = max(1, int(total * val_ratio))
    if train_size + val_size >= total:
        train_size = total - val_size - 1
    permutation = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
    return {"train": permutation[:train_size], "val": permutation[train_size:train_size+val_size],
            "test": permutation[train_size+val_size:]}
