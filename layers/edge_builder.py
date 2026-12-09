import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv

class GNNNodeEncoder(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        num_layers=2,
        dropout=0.0,
        gnn_type="GAT",
        gat_heads=4,
    ):
        super(GNNNodeEncoder, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.gnn_type = str(gnn_type).upper()
        self.gat_heads = int(gat_heads)
        dims = [in_dim] + [hidden_dim] * max(0, num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.layers.append(self._build_layer(dims[i], dims[i + 1], dropout))

    def _build_layer(self, in_dim, out_dim, dropout):
        if self.gnn_type != "GAT":
            raise ValueError("The supplied tokenizer uses GAT")
        return GATConv(in_dim, out_dim, heads=self.gat_heads, concat=False, dropout=dropout)

    def forward(self, x, edge_index):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, edge_index)
            if i != len(self.layers) - 1:


                h = F.gelu(h)

                h = self.dropout(h)

        return h


class EdgeBuilder(nn.Module):


    def __init__(
        self,
        node_in_dim,
        node_hidden_dim,
        edge_feat_dim,
        edge_attr_dim=0,
        gnn_layers=2,
        dropout=0.0,
        gnn_type="GAT",
        gat_heads=4,
    ):
        super(EdgeBuilder, self).__init__()
        self.node_encoder = GNNNodeEncoder(
            in_dim=node_in_dim,
            hidden_dim=node_hidden_dim,
            out_dim=edge_feat_dim,
            num_layers=gnn_layers,
            dropout=dropout,
            gnn_type=gnn_type,
            gat_heads=gat_heads,
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_feat_dim * 2, edge_feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(edge_feat_dim, edge_feat_dim),
        )
        self.edge_attr_proj = (
            nn.Linear(edge_attr_dim, edge_feat_dim) if edge_attr_dim > 0 else None
        )

    def forward(self, x, edge_index, edge_attr=None):
        node_h = self.node_encoder(x, edge_index)
        src = edge_index[0].long()
        dst = edge_index[1].long()
        pair_h = torch.cat([node_h[src], node_h[dst]], dim=-1)
        edge_h = self.edge_mlp(pair_h)
        if self.edge_attr_proj is not None and edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            edge_h = edge_h + self.edge_attr_proj(edge_attr)
        return edge_h, node_h
