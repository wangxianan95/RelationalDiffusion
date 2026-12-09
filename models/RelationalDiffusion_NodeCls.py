"""Node labels are predicted by relational prompt/result-token completion."""
from models.RelationalDiffusion import RelationalPromptCompletion


class RelationalDiffusionNodeCls(RelationalPromptCompletion):
    def __init__(self, args, num_classes):
        super().__init__(args, num_classes=num_classes, task_type="node")

    def forward(self, x, seq_edge_index, padding_mask, root_local_idx, targets=None, gpe=None):
        return self.query(x, padding_mask, edge_index=seq_edge_index,
                          roots=root_local_idx, targets=targets, gpe=gpe)
