"""Train and evaluate topological relational diffusion.

python -m relational_diffusion.train pretrain --sources data_v3/cora data_v3/pubmed --output outputs_v3/pretrain
torchrun --nproc_per_node=8 -m relational_diffusion.train pretrain --sources data_v3/cora --output outputs_v3/pretrain
python -m relational_diffusion.train finetune --data data_v3/cora --pretrained outputs_v3/pretrain/best.pt --output outputs_v3/cora
python -m relational_diffusion.train finetune --data data_v3/wn18rr --pretrained outputs_v3/pretrain/best.pt --output outputs_v3/wn18rr
python -m relational_diffusion.train finetune --data data_v3/molpcba --pretrained outputs_v3/pretrain/best.pt --output outputs_v3/molpcba

Fine-tuning accepts --seeds followed by five experiment seeds. The cached data
partition remains fixed at seed 42; initialization and sampling vary by run.
"""
import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, ConcatDataset, DistributedSampler, Subset

from .data import SubgraphDataset, collate_graphs, move_graphs
from .model import ModelConfig, RelationalDiffusion


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def link_mrr(rows, negative_count=50):
    """Rank the positive edge against corrupted endpoint pairs, not relations."""
    groups = {}
    for group, candidate, score, label in rows:
        candidates = groups.setdefault(int(group), {})
        if int(candidate) in candidates:
            raise ValueError("Repeated candidate in an evaluation group")
        candidates[int(candidate)] = (float(score), int(label))
    reciprocal = []
    for candidates in groups.values():
        if len(candidates) != negative_count + 1 or set(candidates) != set(range(negative_count + 1)):
            raise ValueError("Every MRR group needs one positive and the configured number of negatives")
        if candidates[0][1] != 1 or any(label != 0 for i, (_, label) in candidates.items() if i):
            raise ValueError("Candidate zero must be the sole positive edge")
        positive = candidates[0][0]
        negatives = [value[0] for i, value in candidates.items() if i]
        # Average rank is deterministic for tied candidate scores.
        rank = 1 + sum(score > positive for score in negatives) + 0.5 * sum(score == positive for score in negatives)
        reciprocal.append(1 / rank)
    if not reciprocal:
        raise ValueError("No candidate groups to evaluate")
    return float(np.mean(reciprocal))


def molecular_metric(labels, scores, name):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.shape != scores.shape:
        raise ValueError("Prediction and molecular label shapes differ")
    values = []
    for assay in range(labels.shape[1]):
        observed = np.isfinite(labels[:, assay])
        y, s = labels[observed, assay], scores[observed, assay]
        if not np.isfinite(s).all():
            raise ValueError("Non-finite molecular scores")
        if not ((y == 1).any() and (y == 0).any()):
            continue
        values.append(roc_auc_score(y, s) if name == "roc_auc" else average_precision_score(y, s))
    if not values:
        raise ValueError("Metric undefined: no assay has both positive and negative labels")
    return float(np.mean(values))


def make_loader(dataset, batch_size, workers=0, training=False, distributed=False, seed=42):
    sampler = DistributedSampler(dataset, shuffle=training, seed=seed) if distributed else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=training and sampler is None,
                      sampler=sampler, num_workers=workers, collate_fn=collate_graphs,
                      generator=torch.Generator().manual_seed(seed))


def labels_for(graphs, device):
    return torch.stack([g["y"].reshape(-1).float() for g in graphs]).to(device)


@torch.no_grad()
def evaluate(model, loader, manifest, device, seed=0):
    model.eval()
    # One shared Gaussian draw per assay is broadcast across examples. This is
    # a valid N(0,I) initialization and makes scores independent of batching.
    generator = torch.Generator(device=device).manual_seed(seed)
    noises = torch.randn(model.num_assays, 1, 1, model.config.edge_dim, generator=generator, device=device)
    predictions, targets, ranking = [], [], []
    for graphs in loader:
        moved = move_graphs(graphs, device)
        context, valid = model.pack(moved)
        scores = []
        for assay in range(model.num_assays):
            ids = torch.full((len(graphs),), assay, dtype=torch.long, device=device)
            scores.append(model._prompted(context, valid, ids,
                result_noise=noises[assay].expand(len(graphs), -1, -1)))
        scores = torch.stack(scores, 1).cpu()
        y = labels_for(graphs, torch.device("cpu"))
        if manifest["task"] == "link":
            value = scores[:, 0, 1] - scores[:, 0, 0]
            ranking.extend((g["group"], g["candidate"], float(s), int(label))
                           for g, s, label in zip(graphs, value, y[:, 0]))
        predictions.append(scores)
        targets.append(y)
    if not predictions:
        raise ValueError("Cannot evaluate an empty partition")
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    if manifest["task"] == "node":
        return "accuracy", float((predictions[:, 0].argmax(-1) == targets[:, 0]).float().mean())
    if manifest["task"] == "link":
        return "mrr", link_mrr(ranking, manifest["negative_count"])
    name = "ap" if model.num_assays > 1 else "roc_auc"
    value = molecular_metric(targets.numpy(), (predictions[:, :, 1] - predictions[:, :, 0]).numpy(), name)
    return name, value


def checkpoint(model, config, path, **metadata):
    torch.save({"model_state_dict": model.state_dict(), "model_config": asdict(config),
                "format": "topological_relational_diffusion_v1", **metadata}, path)


def compatible_config(manifests, cfg):
    for field in ("input_dim", "max_edges", "rw_steps"):
        if len({m[field] for m in manifests}) != 1:
            raise ValueError("All sources must share node feature width, RW steps, and edge budget")
    m = manifests[0]
    return ModelConfig(input_dim=m["input_dim"], rw_steps=m["rw_steps"], max_edges=m["max_edges"],
        node_dim=cfg.node_dim, edge_dim=cfg.edge_dim, heads=cfg.heads, layers=cfg.layers,
        feedforward=cfg.feedforward, dropout=cfg.dropout, diffusion_steps=cfg.diffusion_steps)


def train_pretraining(cfg, device, rank, world):
    sources = [SubgraphDataset(root, "pretrain") for root in cfg.sources]
    files = [str((dataset.root / dataset.manifest["files"][i]).resolve()) for dataset in sources for i in dataset.ids]
    if len(files) != len(set(files)):
        raise ValueError("Pretraining sources duplicate raw subgraphs")
    training, validation = [], []
    for dataset in sources:
        if len(dataset) < 2:
            raise ValueError("Each source needs at least two nonempty pretraining graphs")
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(cfg.split_seed)).tolist()
        nval = max(1, int(len(dataset) * 0.2))
        validation.append(Subset(dataset, order[:nval]))
        training.append(Subset(dataset, order[nval:]))
    config = compatible_config([d.manifest for d in sources], cfg)
    model = RelationalDiffusion(config).to(device)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    train = make_loader(ConcatDataset(training), cfg.batch_size, cfg.workers, True, world > 1, cfg.seed)
    val = make_loader(ConcatDataset(validation), cfg.batch_size, cfg.workers)
    optimizer = torch.optim.AdamW(wrapped.parameters(), lr=cfg.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(cfg.epochs):
        if isinstance(train.sampler, DistributedSampler):
            train.sampler.set_epoch(epoch)
        wrapped.train()
        for graphs in train:
            optimizer.zero_grad()
            loss = wrapped(move_graphs(graphs, device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite pretraining loss")
            loss.backward()
            optimizer.step()
        scheduler.step()
        if rank == 0:
            model.eval()
            total, count = 0., 0
            generator = torch.Generator(device=device).manual_seed(cfg.eval_seed)
            with torch.no_grad():
                for graphs in val:
                    value = model.pretrain_loss(move_graphs(graphs, device), generator)
                    total += float(value) * len(graphs)
                    count += len(graphs)
            value = total / count
            if value < best:
                best = value
                checkpoint(model, config, output / "best.pt", seed=cfg.seed, epoch=epoch+1,
                           sources=cfg.sources, val_loss=value, split_seed=cfg.split_seed)
            print(json.dumps({"epoch": epoch+1, "val_loss": value}), flush=True)
        if world > 1:
            dist.barrier()
    return {"checkpoint": str(output / "best.pt"), "best_val_loss": best}


def train_finetuning(cfg, device, rank, world):
    datasets = {part: SubgraphDataset(cfg.data, part) for part in ("train", "val", "test")}
    manifest = datasets["train"].manifest
    config = compatible_config([manifest], cfg)
    if cfg.pretrained:
        pretrained = torch.load(cfg.pretrained, map_location="cpu")
        if pretrained.get("format") != "topological_relational_diffusion_v1":
            raise ValueError("Use a checkpoint from this end-to-end architecture")
        saved = ModelConfig(**pretrained["model_config"])
        if any(getattr(saved, f) != manifest[f] for f in ("input_dim", "max_edges", "rw_steps")):
            raise ValueError("Cached graph configuration differs from the pretrained tokenizer")
        config = saved
    model = RelationalDiffusion(config, manifest["num_classes"], manifest["task"], manifest["num_assays"]).to(device)
    if cfg.pretrained:
        model.load_backbone(pretrained)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                     find_unused_parameters=True) if world > 1 else model
    train = make_loader(datasets["train"], cfg.batch_size, cfg.workers, True, world > 1, cfg.seed)
    loaders = {part: make_loader(datasets[part], cfg.batch_size, cfg.workers) for part in ("val", "test")}
    head = [model.prompts, model.results]
    backbone = [p for name, p in model.named_parameters() if name not in ("prompts", "results")]
    optimizer = torch.optim.Adam([{"params": backbone, "lr": cfg.learning_rate},
                                  {"params": head, "lr": cfg.head_learning_rate}])
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    best, result = -float("inf"), None
    for epoch in range(cfg.epochs):
        if isinstance(train.sampler, DistributedSampler):
            train.sampler.set_epoch(epoch)
        for p in model.denoiser.encoder.parameters():
            p.requires_grad_(epoch >= cfg.warmup_epochs)
        wrapped.train()
        for graphs in train:
            optimizer.zero_grad()
            loss = wrapped(move_graphs(graphs, device), labels_for(graphs, device))
            if loss is None:
                # Keep DDP ranks synchronized when an entire assay batch has no labels.
                loss = sum(p.sum() * 0 for p in wrapped.parameters())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fine-tuning loss")
            loss.backward()
            optimizer.step()
        if rank == 0:
            metric, value = evaluate(model, loaders["val"], manifest, device, cfg.eval_seed)
            if value > best:
                best = value
                checkpoint(model, config, output / "best.pt", seed=cfg.seed, epoch=epoch+1,
                           manifest=manifest, metric=metric, validation=value)
            print(json.dumps({"seed": cfg.seed, "epoch": epoch+1, "metric": metric, "validation": value}), flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        model.load_state_dict(torch.load(output / "best.pt", map_location=device)["model_state_dict"], strict=True)
        metric, value = evaluate(model, loaders["test"], manifest, device, cfg.eval_seed)
        result = {"seed": cfg.seed, "metric": metric, "best_validation": best, "test": value,
                  "checkpoint": str(output / "best.pt")}
        (output / "metrics.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    if world > 1:
        dist.barrier()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["pretrain", "finetune"])
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--data")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    for name, default in [("node-dim",112), ("edge-dim",224), ("heads",8), ("layers",4),
                          ("feedforward",448), ("diffusion-steps",1000)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--dropout", type=float, default=0.1)
    cfg = parser.parse_args(argv)
    if cfg.stage == "pretrain" and not cfg.sources:
        parser.error("pretrain requires --sources")
    if cfg.stage == "finetune" and not cfg.data:
        parser.error("finetune requires --data")
    cfg.epochs = cfg.epochs if cfg.epochs is not None else (200 if cfg.stage == "pretrain" else 100)
    cfg.batch_size = cfg.batch_size if cfg.batch_size is not None else (8 if cfg.stage == "pretrain" else 32)
    cfg.learning_rate = cfg.learning_rate if cfg.learning_rate is not None else (1e-4 if cfg.stage == "pretrain" else 5e-5)
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name if cfg.device == "auto" else cfg.device)
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        results = []
        base_output = cfg.output
        for seed in cfg.seeds or [cfg.seed]:
            cfg.seed = seed
            cfg.output = str(Path(base_output) / f"seed_{seed}") if cfg.seeds else base_output
            set_seed(seed)
            results.append(train_pretraining(cfg, device, rank, world) if cfg.stage == "pretrain"
                           else train_finetuning(cfg, device, rank, world))
        if rank == 0 and cfg.stage == "finetune" and cfg.seeds:
            values = [r["test"] for r in results]
            summary = {"runs": results, "mean": float(np.mean(values)),
                       "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.}
            Path(base_output).mkdir(parents=True, exist_ok=True)
            (Path(base_output) / "summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
