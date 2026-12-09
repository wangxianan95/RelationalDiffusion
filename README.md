# Beyond Node Sequences: Relational Diffusion for Unified Graph Learning

[Paper](https://openreview.net/forum?id=zFlCybOmEO). Edge-token diffusion with a shared Transformer and relational prompt/result-token completion.

## Structure

```text
models/                       # Diffusion backbone and prompt completion
layers/                       # Self-attention, Gaussian diffusion, GAT and RWPE
exp/                          # Shared training loops
data_provider/               # Cached edge tokens and split validation
utils/                        # Masked reconstruction loss
run_relational_diffusion.py    # Pretraining
finetune_node.py               # Node classification
finetune_link.py               # Relation-type ranking
finetune_graph.py              # Graph classification
```

## Setup

Python 3.9, PyTorch 2.1.2 and PyG 2.3.1:

```bash
python -m pip install -r requirements.txt
```

Install a platform-appropriate PyTorch build first if using CUDA.

## Data

Each cache directory contains `manifest.pt` with `{"graph_files": ["0.pt", "1.pt", ...]}`. Each sample is a dictionary:

| Field | Meaning |
| --- | --- |
| `edge_seq` | Float tensor `[M, F]` |
| `padding_mask` | Boolean `[M]`; **True = valid edge** |
| `sorted_edge_index` | Local endpoints `[2, M]`, aligned with tokens |
| `num_nodes` | Number of local nodes |
| `edge_gpe` | Optional topology encoding `[M, gpe_dim]` |

Samples in one batch use the same padded shape. Additional fields:

- **Node:** scalar `label` and queried `root_local_idx`; alternatively, node labels in `y`.
- **Relation:** scalar relation `label`, ordered `root_u_local` and `root_v_local`. Remove query/held-out edges before generating cached features. Include the full candidate vocabulary (11 for WN18RR, 237 for FB15K-237).
- **MolHIV / MolPCBA:** binary `y` of shape `[1]` / `[128]`; missing assay labels are `NaN`.

## Training

```bash
# Pretrain on one or more compatible cache directories.
python run_relational_diffusion.py \
  --dataset_sources ./data/node/Cora,./data/node/Pubmed --train_epochs 200

# Use a matching pretrained backbone; omit this flag to train from scratch.
python finetune_node.py --data_path ./data/node/Cora --epochs 100 \
  --pretrained_ckpt ./outputs/pretrain_checkpoints/graph/RelationalDiffusion/ckpt_best.pth

python finetune_link.py --data_path ./data/link/FB15K237 --epochs 100
python finetune_graph.py --data_path ./data/graph/molhiv --dataset molhiv --epochs 100
python finetune_graph.py --data_path ./data/graph/molpcba --dataset molpcba --epochs 100
```

All entries support `--device cpu` and `--help`. Model defaults: four layers, width 224, eight heads and 1,000 diffusion steps. Pretraining uses AdamW; fine-tuning uses Adam. Fine-tuning jointly denoises edge, prompt and result tokens. Inference uses one denoiser pass with a Gaussian result slot and cosine label scores. Label prototypes are normalized and reconstruction targets detached.

Metrics: node accuracy, relation-type MRR, MolHIV ROC-AUC and MolPCBA mean AP over eligible assays. Molecular metrics use continuous scores and exclude missing labels. Relation ranking uses average ranks for ties. Validation selects the checkpoint; the best checkpoint is restored for final test evaluation. Metrics are logged in `[0, 1]`.

Pretraining uses manifest `pretrain_splits` (or `splits`) with separate `train` and `val` indices; `test` is excluded. Otherwise, each source receives a seeded 80/20 split. Duplicate cache files and overlapping explicit partitions are rejected.

Downstream tasks default to a seeded 60/20/20 split. Supply `--split_path split.json` to use explicit `{"train": [...], "val": [...], "test": [...]}` indices into the original manifest. Official splits require a verified mapping from the original dataset to cache positions. For inductive molecular experiments, pretrain only on allowed training graphs.

## Scope

This is a revision of an experimental snapshot. Model definitions and training entries are provided; datasets, text features, cache-generation scripts and benchmark weights are not included. GAT/RWPE components are available, while the listed entries train on prepared edge tokens rather than an end-to-end GNN pipeline. The paper's scores have not been rerun with this revision. Historical patch/MLP checkpoints are incompatible; matching revised model weights load strictly.
