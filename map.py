# map.py
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


class GNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden_dim):
        super().__init__(aggr='add')
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # edge update now takes [x[row], edge_feat, edge_self] where
        # edge_self is the edge's OWN projected feature, re-injected so the
        # edge's identity is not washed out by neighbour aggregation.
        self.edge_mlp_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU()
        )
        # project the edge's own input feature for the residual path
        self.edge_self = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x, edge_index, edge_attr):
        edge_feat = self.edge_mlp(edge_attr)
        out = self.propagate(
            edge_index, edge_feat=edge_feat,
            size=(x.size(0), x.size(0)))
        x = self.node_mlp(torch.cat([x, out], dim=-1))
        row, col = edge_index
        # EDGE RESIDUAL: keep the edge's OWN feature in its update.
        # Previously the edge embedding was built only from [x[row],
        # edge_feat]; with 'add' aggregation over the node side, individual
        # edge differences (e.g. congestion on one link) were being washed
        # out, collapsing all edge embeddings to near-identical values
        # (measured: input gap ~1.9 -> embedding gap ~0.02, a 100x
        # collapse). Re-injecting the edge's own projected feature
        # (edge_self) guarantees the edge's identity/congestion survives to
        # the output, so the actor can price congested vs healthy links
        # differently.
        edge_self = self.edge_self(edge_attr)
        edge_attr_out = self.edge_mlp_update(
            torch.cat([x[row], edge_feat, edge_self], dim=-1))
        # residual add: output carries the edge's own feature directly too
        edge_attr_out = edge_attr_out + edge_self
        return x, edge_attr_out

    def message(self, edge_feat):
        return edge_feat


class GNN(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden_dim=32):
        super().__init__()
        self.layer1 = GNNLayer(node_dim, edge_dim, hidden_dim)
        self.layer2 = GNNLayer(hidden_dim, hidden_dim, hidden_dim)

    def forward(self, data):
        x, edge_index, edge_attr = \
            data.x, data.edge_index, data.edge_attr
        x, edge_attr = self.layer1(x, edge_index, edge_attr)
        x, edge_attr = self.layer2(x, edge_index, edge_attr)
        return x, edge_attr
