"""Random-walk topology encodings attached to edge tokens."""
import torch
import torch.nn as nn


def compute_rwpe(edge_index, num_nodes, rw_steps, dtype=torch.float32, device=None):

    if device is None:
        device = edge_index.device
    adj = torch.zeros(num_nodes, num_nodes, dtype=dtype, device=device)
    src = edge_index[0].long()
    dst = edge_index[1].long()
    if src.numel() > 0:
        adj[src, dst] = 1.0
    deg = adj.sum(dim=1, keepdim=True).clamp_min(1.0)

    transition = adj / deg

    walk = torch.eye(num_nodes, dtype=dtype, device=device)

    outputs = []
    for _ in range(rw_steps):
        walk = torch.matmul(walk, transition)

        outputs.append(torch.diagonal(walk, 0))

    return torch.stack(outputs, dim=-1)


class RelationGPE(nn.Module):
    def __init__(self, rw_steps, d_model, dropout=0.0):
        super(RelationGPE, self).__init__()
        self.rw_steps = rw_steps
        self.proj = nn.Linear(rw_steps, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_index, num_nodes, edge_order=None):
        node_pe = compute_rwpe(
            edge_index=edge_index,
            num_nodes=num_nodes,
            rw_steps=self.rw_steps,
            dtype=torch.float32,
            device=edge_index.device,
        )

        src = edge_index[0].long()
        dst = edge_index[1].long()

        edge_pe = 0.5 * (node_pe[src] + node_pe[dst])
        if edge_order is not None:
            edge_pe = edge_pe[edge_order]
        return self.dropout(self.proj(edge_pe))
