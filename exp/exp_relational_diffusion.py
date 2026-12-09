"""Edge-only diffusion pretraining with disjoint validation samples."""
from pathlib import Path
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from data_provider.relation_graph_loader import RelationSeqDataset, seq_collate_fn
from exp.exp_basic import Exp_Basic
from models.RelationalDiffusion import ARCHITECTURE_VERSION
from utils.masking import masked_mse


class Exp_RelationalDiffusion(Exp_Basic):
    def _get_data(self, flag):
        if flag not in ("train", "val"):
            raise ValueError("Pretraining exposes only train and validation partitions")
        if not hasattr(self, "_data_partitions"):
            self._data_partitions = {"train": [], "val": []}
            self.split_info = []
            paths = [x.strip() for x in self.args.dataset_sources.split(",") if x.strip()]
            seen_files = set()
            ratio = float(getattr(self.args, "pretrain_val_ratio", 0.2))
            if not 0 < ratio < 1:
                raise ValueError("pretrain_val_ratio must lie between zero and one")
            for path in paths:
                dataset = RelationSeqDataset(path)
                files = [str((dataset.base_dir / f).resolve()) for f in dataset.graph_files]
                # Reject repeated cache files, including aliases across sources.
                if len(files) != len(set(files)) or seen_files.intersection(files):
                    raise ValueError("Pretraining sources repeat the same sample files")
                seen_files.update(files)
                explicit = dataset.manifest.get("pretrain_splits", dataset.manifest.get("splits"))
                cap = int(getattr(self.args, "max_subgraphs", -1))
                if explicit is not None:
                    if cap > 0:
                        raise ValueError("Do not truncate a manifest with explicit splits")
                    parts = {name: [int(i) for i in explicit.get(name, [])] for name in ("train", "val")}
                    seen_ids = set()
                    for name, values in explicit.items():
                        if name not in ("train", "val", "test"):continue
                        ids = [int(i) for i in values]
                        if len(ids)!=len(set(ids)) or any(i<0 or i>=len(dataset) for i in ids) or seen_ids.intersection(ids):
                            raise ValueError("Manifest splits repeat, overlap, or contain out-of-range indices")
                        seen_ids.update(ids)
                else:
                    total = min(len(dataset), cap) if cap > 0 else len(dataset)
                    if total < 2:raise ValueError("Each pretraining source needs at least two distinct samples")
                    order = torch.randperm(total, generator=torch.Generator().manual_seed(self.args.split_seed)).tolist()
                    nval = min(total-1, max(1, int(total*ratio)))
                    parts = {"val": order[:nval], "train": order[nval:]}
                if not parts["train"] or not parts["val"]:
                    raise ValueError("Train and validation partitions must both be nonempty")
                for name in parts:self._data_partitions[name].append(Subset(dataset, parts[name]))
                self.split_info.append({"source": str(dataset.base_dir.resolve()), **parts})
            if not paths:raise ValueError("No pretraining sources provided")
            for name, parts in self._data_partitions.items():
                self._data_partitions[name] = parts[0] if len(parts)==1 else ConcatDataset(parts)
        dataset = self._data_partitions[flag]
        workers = int(self.args.num_workers)
        return dataset, DataLoader(dataset, batch_size=self.args.batch_size,
            shuffle=flag=="train", num_workers=workers, drop_last=False,
            collate_fn=seq_collate_fn, pin_memory=self.device.type=="cuda",
            persistent_workers=workers>0)

    def _epoch(self, loader, optimizer=None):
        self.model.train(optimizer is not None)
        total, count = 0.0, 0
        with torch.set_grad_enabled(optimizer is not None):
            for batch in loader:
                x = batch["edge_seq"].to(self.device)
                valid = batch["padding_mask"].to(self.device)
                gpe = batch.get("edge_gpe")
                gpe = gpe.to(self.device) if gpe is not None else None
                target = self.model.reconstruction_target(x)
                if gpe is not None:
                    target = target + self.model.gpe_encoding(gpe)
                prediction = self.model(x, gpe, valid)
                loss = masked_mse(prediction, target, valid)
                if optimizer is not None:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach()) * x.size(0)
                count += x.size(0)
        if not count:
            raise ValueError("Empty pretraining partition")
        return total/count

    def pretrain(self):
        if self.args.train_epochs < 1:
            raise ValueError("train_epochs must be positive")
        _, train = self._get_data("train")
        _, val = self._get_data("val")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.learning_rate,
                                     weight_decay=self.args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.args.lr_decay)
        checkpoint = Path(self.args.pretrain_checkpoints) / "graph" / "RelationalDiffusion" / "ckpt_best.pth"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        best = float("inf")
        for epoch in range(1, self.args.train_epochs + 1):
            train_loss = self._epoch(train, optimizer)
            val_loss = self._epoch(val)
            scheduler.step()
            if val_loss < best:
                best = val_loss
                torch.save({"model_state_dict":self.model.state_dict(),
                            "architecture_version":ARCHITECTURE_VERSION,
                            "pretrain_splits":self.split_info,
                            "config":{key:str(value) if isinstance(value, torch.device) else value
                                      for key,value in vars(self.args).items()}}, checkpoint)
            print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}", flush=True)
        return str(checkpoint)
