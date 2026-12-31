"""MeshGraphNet-lite: encode-process-decode message passing on the FV cell graph.

Hand-rolled with index_add_ (no torch_geometric). Topology is fixed per
resolution, so edge_index/edge_attr are passed once as dense tensors shared
across the batch dimension.
"""
import torch
import torch.nn as nn

from .registry import register_model


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                         nn.Linear(h, o))


class MPStep(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.edge_fn = mlp(3 * hidden, hidden, hidden)
        self.node_fn = mlp(2 * hidden, hidden, hidden)
        self.norm_e = nn.LayerNorm(hidden)
        self.norm_n = nn.LayerNorm(hidden)

    def forward(self, h_node, h_edge, edge_index):
        send, recv = edge_index[0], edge_index[1]
        e = self.edge_fn(torch.cat([h_edge, h_node[:, send], h_node[:, recv]], dim=-1))
        h_edge = self.norm_e(h_edge + e)
        agg = torch.zeros_like(h_node)
        agg.index_add_(1, recv, h_edge)
        n = self.node_fn(torch.cat([h_node, agg], dim=-1))
        h_node = self.norm_n(h_node + n)
        return h_node, h_edge


@register_model("mgn")
class MeshGraphNetLite(nn.Module):
    def __init__(self, in_dim=7, edge_dim=4, out_dim=3, hidden=64, mp_steps=6, **_):
        super().__init__()
        self.node_enc = mlp(in_dim, hidden, hidden)
        self.edge_enc = mlp(edge_dim, hidden, hidden)
        self.steps = nn.ModuleList(MPStep(hidden) for _ in range(mp_steps))
        self.dec = mlp(hidden, out_dim, hidden)

    def forward(self, x, edge_index, edge_attr):
        # x: (B, N, in_dim); edge_index: (2, E); edge_attr: (E, edge_dim)
        b = x.shape[0]
        h_node = self.node_enc(x)
        h_edge = self.edge_enc(edge_attr).unsqueeze(0).expand(b, -1, -1).contiguous()
        for step in self.steps:
            h_node, h_edge = step(h_node, h_edge, edge_index)
        return self.dec(h_node)
