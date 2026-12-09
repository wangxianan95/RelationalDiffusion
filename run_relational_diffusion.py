"""Pretrain a relational diffusion backbone on prepared edge-token caches."""
import argparse
from data_provider.relation_graph_loader import RelationSeqDataset
from exp.exp_basic import add_model_arguments, build_model_args, resolve_device, set_seed
from exp.exp_relational_diffusion import Exp_RelationalDiffusion


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_sources", required=True, help="Comma-separated manifest directories")
    parser.add_argument("--pretrain_checkpoints", default="./outputs/pretrain_checkpoints")
    parser.add_argument("--load_checkpoints", default="")
    parser.add_argument("--device", default="auto")
    for name, value in {"train_epochs":200, "batch_size":8, "num_workers":0,
                        "seed":2024, "split_seed":42, "max_subgraphs":-1}.items():
        parser.add_argument("--" + name, type=int, default=value)
    for name, value in {"learning_rate":1e-4, "weight_decay":0.01,
                        "lr_decay":0.95, "pretrain_val_ratio":0.2}.items():
        parser.add_argument("--" + name, type=float, default=value)
    add_model_arguments(parser)
    return parser.parse_args()


def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    first = RelationSeqDataset(cfg.dataset_sources.split(",")[0])[0]
    args = build_model_args(cfg, first, resolve_device(cfg.device))
    args.task_name = "pretrain"
    Exp_RelationalDiffusion(args).pretrain()


if __name__ == "__main__":
    main()
