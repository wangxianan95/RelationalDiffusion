"""Shared configuration and training utilities."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from data_provider.relation_graph_loader import independent_split_indices, seq_collate_fn
from models.RelationalDiffusion import Model, ARCHITECTURE_VERSION


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def add_model_arguments(parser):
    for name, value in {"d_model":224, "enc_in":224, "edge_input_dim":0,
                        "gpe_dim":224, "n_heads":8, "e_layers":4,
                        "d_ff":448, "time_steps":1000}.items():
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--scheduler", choices=["cosine", "linear"], default="cosine")


def finetune_parser(description, data_path):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_path", default=data_path)
    parser.add_argument("--pretrained_ckpt", default="")
    parser.add_argument("--split_path", default="", help="JSON with train/val/test manifest indices")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output_dir", default="./outputs/finetune_checkpoints")
    parser.add_argument("--save_name", default="")
    for name, value in {"epochs":100, "batch_size":32, "num_workers":0,
                        "eval_every":10, "seed":42, "inference_seed":0,
                        "task_batch_size":8}.items():
        parser.add_argument("--" + name, type=int, default=value)
    for name, value in {"learning_rate":5e-5, "train_ratio":0.6, "val_ratio":0.2}.items():
        parser.add_argument("--" + name, type=float, default=value)
    add_model_arguments(parser)
    return parser


def build_model_args(cfg, data, device):
    args = dict(vars(cfg))
    width = data["edge_seq"].size(-1)
    args.update(task_name="finetune", device=device, patch_len=1, stride=1,
                input_len=data["edge_seq"].size(0), pred_len=0, use_norm=True,
                node_hidden_dim=112, gnn_layers=2, rw_steps=8,
                edge_input_dim=cfg.edge_input_dim or width,
                node_in_dim=data["x"].size(-1) if data.get("x") is not None else width,
                edge_attr_dim=data["edge_attr"].size(-1) if data.get("edge_attr") is not None else 0)
    return SimpleNamespace(**args)


def make_loaders(dataset, cfg):
    explicit = None
    if cfg.split_path:
        with open(cfg.split_path) as handle:
            explicit = json.load(handle)
        base = getattr(dataset, "base_dataset", dataset)
        independent_split_indices(len(base), explicit=explicit)
        if hasattr(dataset, "indices"):
            remap = {old:new for new,old in enumerate(dataset.indices)}
            explicit = {key:[remap[i] for i in ids if i in remap] for key,ids in explicit.items()}
    splits = independent_split_indices(len(dataset), cfg.seed, cfg.train_ratio, cfg.val_ratio, explicit)
    loaders = {key:DataLoader(Subset(dataset, ids), batch_size=cfg.batch_size,
                shuffle=key=="train", num_workers=cfg.num_workers, collate_fn=seq_collate_fn)
               for key,ids in splits.items()}
    return loaders, splits


def fit(model, loaders, forward, metric, metric_name, cfg, metadata=None):
    if cfg.epochs < 1 or cfg.eval_every < 1:
        raise ValueError("epochs and eval_every must be positive")
    device = resolve_device(cfg.device)
    model.to(device)
    if cfg.pretrained_ckpt:
        model.load_pretrained(cfg.pretrained_ckpt)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    checkpoint = Path(cfg.output_dir) / (cfg.save_name or f"{Path(cfg.data_path).name}_{model.task_type}_best.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    def move(batch):
        return {key:value.to(device) if torch.is_tensor(value) else value for key,value in batch.items()}

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        predictions, targets = [], []
        for batch in loader:
            scores, y, _ = forward(model, move(batch), False)
            predictions.append(scores.cpu())
            targets.append(y.cpu())
        return metric(torch.cat(targets), torch.cat(predictions))

    best = -float("inf")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loaders["train"]:
            optimizer.zero_grad()
            _, target, loss = forward(model, move(batch), True)
            if loss is None:
                continue
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * target.size(0)
            count += target.size(0)
        if not count:
            raise ValueError("No labeled training examples")
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            value = evaluate(loaders["val"])
            if value > best:
                best = value
                torch.save({"model_state_dict":model.state_dict(), "config":vars(cfg),
                            "architecture_version":ARCHITECTURE_VERSION, **(metadata or {})}, checkpoint)
            print(f"epoch={epoch} train_loss={total/count:.6f} val_{metric_name}={value:.6f}", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model_state_dict"])
    test = evaluate(loaders["test"])
    print(f"best_val_{metric_name}={best:.6f} final_test_{metric_name}={test:.6f} checkpoint={checkpoint}", flush=True)
    return {"metric":metric_name, "best_val":best, "test":test, "checkpoint":str(checkpoint)}


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.device = resolve_device(args.device)
        args.device = self.device
        self.model = Model(args).to(self.device)
        if args.load_checkpoints:
            checkpoint = torch.load(args.load_checkpoints, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
