# Relational Diffusion

[Paper](https://openreview.net/forum?id=zFlCybOmEO): Beyond Node Sequences: Relational Diffusion for Unified Graph Learning.

Edge-token diffusion for node classification, link prediction and graph classification.

## Setup

Python 3.9, PyTorch 2.1.2 and PyG 2.3.1.

```bash
pip install -r requirements-topological.txt
```

## Usage

```bash
python -m relational_diffusion.prepare --dataset cora --node-texts cora_text.json --output data/cora
python -m relational_diffusion.train pretrain --sources data/cora --output outputs/pretrain
python -m relational_diffusion.train finetune --data data/cora --pretrained outputs/pretrain/best.pt --output outputs/cora
```

Node descriptions must follow dataset node order. Text encoding uses frozen Llama-3.1-8B. Run each entry with `--help` for options.

## Tests

```bash
python -m unittest discover -s tests -v
```
