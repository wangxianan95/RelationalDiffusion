"""Prepare raw topological subgraphs from a tensor bundle or an official dataset.

Examples:
python -m relational_diffusion.prepare --bundle raw.pt --task node --output data_v3/cora
python -m relational_diffusion.prepare --dataset cora --node-texts cora_text.json --output data_v3/cora
python -m relational_diffusion.prepare --dataset molhiv --official-split --output data_v3/molhiv_scaffold

Text JSON must be an ordered list matching the official dataset's node indices.
For citations use title + abstract, Wiki-CS title + opening paragraph, WordNet
synset gloss, and Freebase entity name + description (Appendix B.2).
"""
import argparse
import json
from pathlib import Path

import torch

from .data import build_dataset
from .text import FrozenTextEncoder, atom_descriptions


def load_official(name, root, node_texts, encoder_factory, official_split=False):
    """Original splits are used only when explicitly requested for molecules."""
    if name in ("molhiv", "molpcba"):
        from ogb.graphproppred import PygGraphPropPredDataset
        dataset = PygGraphPropPredDataset(name="ogbg-" + name, root=root)
        encoder = encoder_factory()
        graphs = []
        # Encode repeated chemical atom descriptions once across molecules.
        descriptions = sorted({text for graph in dataset for text in atom_descriptions(graph.x)})
        features = encoder(descriptions)
        vocabulary = {text: feature for text, feature in zip(descriptions, features)}
        for graph in dataset:
            x = torch.stack([vocabulary[text] for text in atom_descriptions(graph.x)])
            graphs.append({"x": x, "edge_index": graph.edge_index, "y": graph.y.float().view(-1)})
        bundle = {"graphs": graphs, "name": "ogbg-" + name}
        if official_split:
            raw = dataset.get_idx_split()
            bundle["splits"] = {"train": raw["train"].tolist(), "val": raw["valid"].tolist(), "test": raw["test"].tolist()}
        return bundle, "graph"
    if official_split:
        raise ValueError("Official-split reproduction is supported for molecular graphs")
    from torch_geometric.datasets import Planetoid, WikiCS, WordNet18RR, RelLinkPredDataset
    if name in ("cora", "pubmed"):
        graph = Planetoid(root, name="Cora" if name == "cora" else "PubMed")[0]
        task, edges = "node", graph.edge_index
    elif name == "wikics":
        graph = WikiCS(root)[0]
        task, edges = "node", graph.edge_index
    elif name == "arxiv":
        from ogb.nodeproppred import PygNodePropPredDataset
        graph = PygNodePropPredDataset(name="ogbn-arxiv", root=root)[0]
        task, edges = "node", graph.edge_index
    elif name == "wn18rr":
        graph = WordNet18RR(root)[0]
        task, edges = "link", graph.edge_index
    elif name == "fb15k237":
        graph = RelLinkPredDataset(root, name="FB15k-237")[0]
        task = "link"
        edges = torch.cat([graph.train_edge_index, graph.valid_edge_index, graph.test_edge_index], dim=1)
    else:
        raise ValueError("Unsupported dataset")
    if not node_texts:
        raise ValueError("Provide ordered --node-texts from the dataset's actual descriptions")
    texts = json.loads(Path(node_texts).read_text())
    if not isinstance(texts, list) or len(texts) != graph.num_nodes:
        raise ValueError("Text list must match original dataset node indices exactly")
    x = encoder_factory()(texts)
    raw = {"x": x, "edge_index": edges}
    if task == "node":
        raw["y"] = graph.y.view(-1)
    return {"name": name, "graphs": [raw]}, task


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", help="torch file: {graphs: [{x, edge_index, y}], name, optional splits}")
    source.add_argument("--dataset", choices=["cora", "pubmed", "wikics", "arxiv", "wn18rr", "fb15k237", "molhiv", "molpcba"])
    parser.add_argument("--task", choices=["node", "link", "graph"])
    parser.add_argument("--root", default="./datasets")
    parser.add_argument("--node-texts", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--text-model", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--text-device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-edges", type=int, default=2048)
    parser.add_argument("--rw-steps", type=int, default=8)
    parser.add_argument("--subgraph-cap", type=int, default=500)
    parser.add_argument("--negatives", type=int, default=50)
    parser.add_argument("--official-split", action="store_true")
    cfg = parser.parse_args(argv)
    if cfg.bundle:
        if cfg.task is None:
            parser.error("--bundle requires --task")
        bundle = torch.load(cfg.bundle, map_location="cpu")
        task = cfg.task
        if cfg.official_split and "splits" not in bundle:
            raise ValueError("An official-split bundle must supply the original benchmark partitions")
    else:
        bundle, task = load_official(cfg.dataset, cfg.root, cfg.node_texts,
            lambda: FrozenTextEncoder(cfg.text_model, cfg.text_device), cfg.official_split)
    for graph in bundle["graphs"]:
        if graph["x"].shape[1] != 4096:
            raise ValueError("Raw bundle node embeddings must have width 4096 (Llama-3.1-8B)")
    manifest = build_dataset(bundle, cfg.output, task, cfg.seed, cfg.max_edges, cfg.rw_steps,
                             cfg.negatives, cfg.subgraph_cap, cfg.official_split)
    print(json.dumps({"output": cfg.output, "task": task, "samples": len(manifest["files"])}))


if __name__ == "__main__":
    main()
