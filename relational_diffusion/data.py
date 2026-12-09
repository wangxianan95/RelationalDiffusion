"""Raw-graph sampling, structural features, and leakage-free link queries."""
import json
from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


def split_ids(size, seed=42):
    if size < 5:
        raise ValueError("At least five items are required for a 60/20/20 partition")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    ntrain, nval = int(size * 0.6), int(size * 0.2)
    return {"train": order[:ntrain], "val": order[ntrain:ntrain+nval], "test": order[ntrain+nval:]}


def topology(edge_index, num_nodes, rw_steps=8):
    """Four endpoint scalars and diag(P^1), ..., diag(P^r), before neural encoding."""
    src, dst = edge_index.cpu().numpy()
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(zip(src.tolist(), dst.tolist()))
    centrality = nx.betweenness_centrality(graph, normalized=True)
    clustering = nx.clustering(graph)
    # Both endpoint betweenness and clustering coefficients, ds=4 (C.2).
    structure = torch.tensor([[centrality[int(u)], clustering[int(u)],
                               centrality[int(v)], clustering[int(v)]]
                              for u, v in zip(src, dst)], dtype=torch.float32).reshape(-1, 4)
    adj = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    adj.sum_duplicates()
    adj.data.fill(1.)
    degree = np.asarray(adj.sum(1)).ravel()
    transition = sp.diags(1 / np.maximum(degree, 1.)) @ adj
    walk = sp.eye(num_nodes, format="csr")
    probabilities = []
    for _ in range(rw_steps):
        walk = (walk @ transition).tocsr()
        probabilities.append(walk.diagonal())
    return structure, torch.tensor(np.stack(probabilities, -1), dtype=torch.float32)


class GraphSampler:
    """Queries are removed from the message-passing graph before all computations."""
    def __init__(self, x, edge_index, seed=42, max_edges=2048, rw_steps=8):
        self.x = x.detach().cpu().float()
        if self.x.ndim != 2 or not torch.isfinite(self.x).all():
            raise ValueError("Expected finite node feature matrix")
        edges = edge_index.detach().cpu().long()
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, M]")
        if edges.numel() and (edges.min() < 0 or edges.max() >= len(x)):
            raise ValueError("Edge endpoints out of range")
        self.edges = torch.unique(edges, dim=1)
        self.rng = np.random.default_rng(seed)
        self.max_edges, self.rw_steps = max_edges, rw_steps
        self.incident = [[] for _ in range(len(x))]
        for index, (u, v) in enumerate(self.edges.t().tolist()):
            self.incident[u].append((v, index))
            if v != u:
                self.incident[v].append((u, index))

    @staticmethod
    def _is_query(u, v, query):
        return query is not None and ((u, v) == query or (v, u) == query)

    def _budget(self, indices):
        if len(indices) <= self.max_edges:
            return indices
        # Uniform target seeds, then breadth-first expansion through edge
        # neighborhoods. Never keep the lexicographically smallest edge prefix.
        candidates = set(indices)
        order = self.rng.permutation(indices).tolist()
        selected, seen = [], set()
        for seed in order:
            if len(selected) == self.max_edges:
                break
            queue = deque([(seed, 0)])
            while queue and len(selected) < self.max_edges:
                index, depth = queue.popleft()
                if index in seen:
                    continue
                seen.add(index)
                selected.append(index)
                if depth >= 2:
                    continue
                neighbors = set()
                for node in self.edges[:, index].tolist():
                    neighbors.update(i for _, i in self.incident[node] if i in candidates and i not in seen)
                queue.extend((int(i), depth + 1) for i in self.rng.permutation(sorted(neighbors)))
        return selected

    def sample(self, roots=None, query=None, neighbor_cap=0, full_graph=False):
        if full_graph:
            indices = list(range(self.edges.shape[1]))
            if len(indices) > self.max_edges:
                raise ValueError("Full molecular graph exceeds the configured edge budget; increase max_edges")
            nodes = set(range(len(self.x)))
        else:
            if not roots or any(v < 0 or v >= len(self.x) for v in roots):
                raise ValueError("Valid query roots are required")
            nodes, frontier = set(roots), set(roots)
            for _ in range(2):
                following = set()
                for u in sorted(frontier):
                    neighbors = sorted({v for v, _ in self.incident[u]
                                        if not self._is_query(u, v, query)})
                    if neighbor_cap and len(neighbors) > neighbor_cap:
                        neighbors = self.rng.choice(neighbors, neighbor_cap, replace=False).tolist()
                    following.update(neighbors)
                frontier = following - nodes
                nodes.update(following)
            indices = [i for i in sorted({i for u in nodes for _, i in self.incident[u]})
                       if int(self.edges[0, i]) in nodes and int(self.edges[1, i]) in nodes
                       and not self._is_query(*self.edges[:, i].tolist(), query)]
            indices = self._budget(indices)
            # Retain only participating nodes and query roots after sampling.
            nodes = set(roots) | set(self.edges[:, indices].reshape(-1).tolist())
        ordered = sorted(nodes)
        remap = {node: i for i, node in enumerate(ordered)}
        edges = self.edges[:, indices]
        local = torch.tensor([[remap[u], remap[v]] for u, v in edges.t().tolist()], dtype=torch.long).t().reshape(2, -1)
        if local.numel():
            local = local[:, torch.argsort(local[0] * max(len(ordered), 1) + local[1])]
        structure, rwpe = topology(local, len(ordered), self.rw_steps)
        return {"x": self.x[ordered], "edge_index": local, "structure": structure, "rwpe": rwpe,
                "node_ids": torch.tensor(ordered), "roots": torch.tensor([remap[v] for v in roots or []])}


def negative_pairs(pair, num_nodes, known, count, rng):
    """Unique endpoint corruptions, excluding every known positive and the query."""
    u, v = pair
    selected, seen = [], set()
    for _ in range(max(100, count * 100)):
        w = int(rng.integers(num_nodes))
        candidate = (u, w) if rng.integers(2) else (w, v)
        if candidate[0] != candidate[1] and candidate not in known and candidate not in seen:
            selected.append(candidate)
            seen.add(candidate)
            if len(selected) == count:
                return selected
    # Dense or very small graphs need an exhaustive fallback.
    candidates = {(u, w) for w in range(num_nodes)} | {(w, v) for w in range(num_nodes)}
    candidates = sorted((a, b) for a, b in candidates
                        if a != b and (a, b) not in known and (a, b) not in seen)
    remaining = count - len(selected)
    if len(candidates) < remaining:
        raise ValueError("Not enough distinct valid endpoint corruptions for this query")
    return selected + [candidates[i] for i in rng.choice(len(candidates), remaining, replace=False)]


def build_dataset(bundle, output, task, seed=42, max_edges=2048, rw_steps=8,
                  negative_count=50, subgraph_cap=500, official_train_only=False):
    """Write cached raw subgraphs, never frozen GAT/edge embeddings.

    bundle: {graphs: [{x, edge_index, y}], name, optional splits}. Node/link
    bundles contain one graph. Explicit splits index raw nodes, unique positive
    edge pairs, or molecules respectively. Link existence has two outcomes.
    """
    output = Path(output)
    if max_edges < 1 or rw_steps < 1 or subgraph_cap < 1 or negative_count < 1:
        raise ValueError("Edge budget, RW steps, subgraph cap, and negative count must be positive")
    if (output / "manifest.json").exists():
        raise FileExistsError("Use a new output directory rather than overwrite a prepared dataset")
    output.mkdir(parents=True, exist_ok=True)
    graphs = bundle["graphs"]
    if task not in ("node", "link", "graph") or not graphs:
        raise ValueError("Expected graphs and task node/link/graph")
    rng = np.random.default_rng(seed)
    entries, partitions, pretrain = [], {k: [] for k in ("train", "val", "test")}, []

    def save(graph, partition=None, y=None, group=None, candidate=None, pretrain_only=False):
        record = dict(graph)
        if y is not None:
            record["y"] = torch.as_tensor(y)
        if group is not None:
            record.update(group=int(group), candidate=int(candidate))
        idx = len(entries)
        name = f"{idx:08d}.pt"
        torch.save(record, output / name)
        entries.append(name)
        if partition is not None:
            partitions[partition].append(idx)
        if pretrain_only and record["edge_index"].shape[1]:
            pretrain.append(idx)
        return idx

    if task == "graph":
        splits = bundle.get("splits") or split_ids(len(graphs), seed)
        validate_splits(splits, len(graphs))
        for part, ids in splits.items():
            for i in ids:
                raw = graphs[i]
                sampler = GraphSampler(raw["x"], raw["edge_index"], seed+i, max_edges, rw_steps)
                record = sampler.sample(full_graph=True)
                idx = save(record, part, raw["y"])
                if record["edge_index"].shape[1] and (not official_train_only or part == "train"):
                    pretrain.append(idx)
        width = torch.as_tensor(graphs[0]["y"]).numel()
        classes, assays = 2, width
        labels = torch.cat([torch.as_tensor(g["y"]).view(-1).float() for g in graphs])
        if not torch.all((labels[torch.isfinite(labels)] == 0) | (labels[torch.isfinite(labels)] == 1)):
            raise ValueError("Molecular outcomes must be binary with NaN for missing assays")
    else:
        if len(graphs) != 1:
            raise ValueError("Node and link datasets must contain one raw graph")
        raw = graphs[0]
        sampler = GraphSampler(raw["x"], raw["edge_index"], seed, max_edges, rw_steps)
        cap = 25 if "arxiv" in bundle.get("name", "").lower() else 0
        if task == "node":
            y = torch.as_tensor(raw["y"]).view(-1).long()
            vocabulary = sorted(set(y.tolist()))
            if min(vocabulary) < 0 or len(y) != len(raw["x"]):
                raise ValueError("Every node must have one nonnegative class label")
            label_map = {value: index for index, value in enumerate(vocabulary)}
            splits = bundle.get("splits") or split_ids(len(y), seed)
            validate_splits(splits, len(y))
            selected = set(rng.choice(len(y), min(subgraph_cap, len(y)), replace=False).tolist())
            for part, ids in splits.items():
                for i in ids:
                    graph = sampler.sample([i], neighbor_cap=cap)
                    idx = save(graph, part, label_map[int(y[i])])
                    if i in selected and graph["edge_index"].shape[1]:
                        pretrain.append(idx)
            classes, assays = len(vocabulary), 1
        else:
            positives = sampler.edges.t().tolist()
            splits = bundle.get("splits") or split_ids(len(positives), seed)
            validate_splits(splits, len(positives))
            # Remove all held-out pairs (and reverse pairs) before GAT, RWPE,
            # centrality, neighborhood extraction, or pretraining is performed.
            heldout = {tuple(positives[i]) for part in ("val", "test") for i in splits[part]}
            blocked = heldout | {(v, u) for u, v in heldout}
            message_edges = torch.tensor([p for p in positives if tuple(p) not in blocked], dtype=torch.long).t().reshape(2, -1)
            sampler = GraphSampler(raw["x"], message_edges, seed, max_edges, rw_steps)
            known = {tuple(p) for p in positives}
            selected = set(rng.choice(splits["train"], min(subgraph_cap, len(splits["train"])), replace=False).tolist())
            for part, ids in splits.items():
                for i in ids:
                    pair = tuple(positives[i])
                    graph = sampler.sample(list(pair), query=pair)
                    idx = save(graph, part, 1, i, 0)
                    if part == "train" and i in selected and graph["edge_index"].shape[1]:
                        pretrain.append(idx)
                    nnegative = 1 if part == "train" else negative_count
                    negatives = negative_pairs(pair, len(raw["x"]), known, nnegative, rng)
                    for j, negative in enumerate(negatives, 1):
                        save(sampler.sample(list(negative), query=negative), part, 0, i, j)
            classes, assays = 2, 1
    manifest = {"format": "raw_topological_subgraphs_v1", "name": bundle.get("name", task),
                "task": task, "num_classes": classes, "num_assays": assays,
                "input_dim": int(graphs[0]["x"].shape[1]), "max_edges": max_edges, "rw_steps": rw_steps,
                "seed": seed, "negative_count": negative_count if task == "link" else None,
                "splits": partitions, "pretrain": pretrain, "files": entries,
                "pretrain_train_graphs_only": official_train_only}
    if task == "node":
        manifest["label_map"] = label_map
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def validate_splits(splits, size):
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Require exactly train, val, and test partitions")
    seen = set()
    for values in splits.values():
        if not values or len(values) != len(set(values)) or any(i < 0 or i >= size for i in values):
            raise ValueError("Empty partition or invalid/repeated indices")
        if seen.intersection(values):
            raise ValueError("Data partitions overlap")
        seen.update(values)


class SubgraphDataset(Dataset):
    def __init__(self, root, partition):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format") != "raw_topological_subgraphs_v1":
            raise ValueError("Expected raw node embeddings and topology, not edge feature caches")
        validate_splits(self.manifest["splits"], len(self.manifest["files"]))
        self.ids = (self.manifest["pretrain"] if partition == "pretrain"
                    else self.manifest["splits"][partition])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return torch.load(self.root / self.manifest["files"][self.ids[index]], map_location="cpu")


def collate_graphs(graphs):
    return graphs


def move_graphs(graphs, device):
    return [{k: v.to(device) if torch.is_tensor(v) else v for k, v in graph.items()} for graph in graphs]
