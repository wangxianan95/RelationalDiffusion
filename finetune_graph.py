"""Graph prompt completion: MolHIV ROC-AUC and MolPCBA mean AP."""
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset
from data_provider.relation_graph_loader import RelationSeqDataset
from exp.exp_basic import (finetune_parser, build_model_args, make_loaders,
                           fit, resolve_device, set_seed)
from models.RelationalDiffusion import RelationalPromptCompletion


def parse_args():
    parser = finetune_parser(__doc__, "./data/graph/molhiv")
    parser.add_argument("--dataset", choices=["auto", "molhiv", "molpcba", "generic"], default="auto")
    return parser.parse_args()


def _extract_y(sample):
    y = sample.get("y")
    return None if y is None else torch.as_tensor(y).detach().view(-1).float()


def infer_task_spec(base_dataset, max_probe=None, dataset="auto"):
    labels = [_extract_y(base_dataset[i]) for i in range(len(base_dataset) if max_probe is None else min(len(base_dataset),max_probe))]
    labels = [y for y in labels if y is not None and y.numel()]
    if not labels:raise ValueError("No graph labels found")
    widths = {y.numel() for y in labels}
    if len(widths)!=1:raise ValueError("Inconsistent number of graph labels/assays")
    width = widths.pop()
    if dataset=="molpcba" and width!=128:raise ValueError("MolPCBA requires 128 assay labels per graph")
    if dataset=="molhiv" and width!=1:raise ValueError("MolHIV requires one binary label per graph")
    if dataset in ("molhiv", "molpcba") or width>1:
        if any(not torch.all((y[torch.isfinite(y)]==0) | (y[torch.isfinite(y)]==1)) for y in labels):
            raise ValueError("Binary molecular labels must be 0, 1, or NaN")
    if width>1:return {"task_type":"multilabel","out_dim":width,"label_map":None}
    values = sorted({int(y[0]) for y in labels if torch.isfinite(y[0])})
    if len(values)>2 or any(v not in (0,1) for v in values):
        return {"task_type":"multiclass","out_dim":len(values),"label_map":{v:i for i,v in enumerate(values)}}
    return {"task_type":"binary","out_dim":1,"label_map":None}


class GraphSeqLabelDataset(Dataset):
    def __init__(self, base_dataset, task_spec):
        self.base_dataset, self.task_spec = base_dataset,task_spec
        self.indices = []
        for i in range(len(base_dataset)):
            y=_extract_y(base_dataset[i])
            if y is not None and torch.isfinite(y).any():self.indices.append(i)
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        item=dict(self.base_dataset[self.indices[index]])
        y=_extract_y(item)
        if self.task_spec["task_type"]=="multiclass":
            item["target"]=torch.tensor(self.task_spec["label_map"][int(y[0])],dtype=torch.long)
        else:
            observed=torch.isfinite(y)
            item["target"]=torch.where(observed,y,torch.zeros_like(y)).float()
            item["target_mask"]=observed
        return item


class RelationalDiffusionGraphCls(RelationalPromptCompletion):
    def __init__(self,args,out_dim,task_type="binary"):
        classes=out_dim if task_type=="multiclass" else 2
        tasks=out_dim if task_type=="multilabel" else 1
        super().__init__(args,classes,task_type="graph",num_tasks=tasks)
        self.graph_task_type=task_type
    def forward(self,edge_seq,padding_mask,targets=None,target_mask=None,return_loss=False,gpe=None):
        if targets is not None:targets=targets.view(edge_seq.size(0),self.num_tasks)
        if target_mask is not None:target_mask=target_mask.view(edge_seq.size(0),self.num_tasks)
        scores,loss=self.graph(edge_seq,padding_mask,targets,target_mask,gpe=gpe)
        logits=scores[:,0] if self.graph_task_type=="multiclass" else scores[...,1]-scores[...,0]
        return (logits,loss) if return_loss else logits


def molecular_metric(y_true,y_score,metric,mask=None):
    """OGB-compatible macro evaluation; undefined assays are excluded explicitly."""
    y=np.asarray(y_true,dtype=float);s=np.asarray(y_score,dtype=float)
    if y.ndim==1:y=y[:,None]
    if s.ndim==1:s=s[:,None]
    if y.shape!=s.shape:raise ValueError("Target and prediction score shapes differ")
    observed=np.isfinite(y) if mask is None else np.asarray(mask,dtype=bool)&np.isfinite(y)
    if not np.isfinite(s[observed]).all():raise ValueError("Non-finite molecular prediction scores")
    results=[]
    for a in range(y.shape[1]):
        yy,ss=y[observed[:,a],a],s[observed[:,a],a]
        if not ((yy==1).any() and (yy==0).any()):continue
        if metric=="roc_auc":results.append(roc_auc_score(yy,ss))
        elif metric=="ap":results.append(average_precision_score(yy,ss))
        else:raise ValueError("Molecular metric must be roc_auc or ap")
    if not results:raise ValueError("No assay has both positive and negative observed labels; metric is undefined")
    return float(np.mean(results))


def run_finetune_graph(cfg):
    set_seed(cfg.seed)
    base = RelationSeqDataset(cfg.data_path)
    name = cfg.dataset
    if name == "auto":
        stem = Path(cfg.data_path).name.lower()
        name = "molpcba" if "pcba" in stem else "molhiv" if "hiv" in stem else "generic"
    spec = infer_task_spec(base, dataset=name)
    data = GraphSeqLabelDataset(base, spec)
    loaders, splits = make_loaders(data, cfg)
    args = build_model_args(cfg, data[0], resolve_device(cfg.device))
    model = RelationalDiffusionGraphCls(args, spec["out_dim"], spec["task_type"])
    kind = spec["task_type"]
    metric_name = "ap" if kind == "multilabel" else "roc_auc" if kind == "binary" else "accuracy"

    def forward(model, batch, training):
        target = batch["target"]
        mask = batch.get("target_mask")
        kwargs = {"gpe":batch.get("edge_gpe")}
        if training:
            if mask is not None and not mask.any():
                return None, target, None
            prediction, loss = model(batch["edge_seq"], batch["padding_mask"], targets=target,
                                     target_mask=mask, return_loss=True, **kwargs)
        else:
            prediction = model(batch["edge_seq"], batch["padding_mask"], **kwargs)
            loss = None
        observed_target = target.masked_fill(~mask, float("nan")) if mask is not None else target
        return prediction, observed_target, loss

    def metric(target, scores):
        if metric_name == "accuracy":
            return float((target.view(-1) == scores.argmax(-1)).float().mean())
        return molecular_metric(target.numpy(), scores.numpy(), metric_name)

    return fit(model, loaders, forward, metric, metric_name, cfg,
               {"task_spec":spec, "splits":splits})


if __name__ == "__main__":
    run_finetune_graph(parse_args())
