from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    from torch_geometric.nn import (
        GINConv, PNAConv, GPSConv, global_mean_pool, global_add_pool,
    )
    PYG_AVAILABLE = True
except Exception:
    PYG_AVAILABLE = False

# PyTorch's MultiheadAttention inference fast path (eval + no_grad) materialises the full
# [batch, heads, N, N] attention matrix; on large-graph datasets (REDDIT, DD) this needs
# >45 GB for a 64-graph batch and OOMs.  Disabling it routes evaluation through
# scaled_dot_product_attention (memory-efficient kernel), which training already uses.
# Numerically equivalent; only the kernel changes.
try:
    torch.backends.mha.set_fastpath_enabled(False)
except Exception:
    pass


class _MLP(nn.Sequential):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )


class GINBaseline(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=4, dropout=0.2):
        if not PYG_AVAILABLE:
            raise ImportError("torch-geometric is required for GINBaseline")
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GINConv(_MLP(hidden_dim, hidden_dim, hidden_dim), train_eps=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, data):
        x = self.input(data.x.float())
        for conv, norm in zip(self.convs, self.norms):
            x = norm(conv(x, data.edge_index))
            x = F.relu(x)
            x = F.dropout(x, self.dropout, training=self.training)
        g = global_mean_pool(x, data.batch)
        return self.head(g)


class PNABaseline(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, deg_hist, num_layers=4, dropout=0.2):
        if not PYG_AVAILABLE:
            raise ImportError("torch-geometric is required for PNABaseline")
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        aggregators = ["mean", "min", "max", "std"]
        scalers = ["identity", "amplification", "attenuation"]
        self.convs = nn.ModuleList([
            PNAConv(hidden_dim, hidden_dim, aggregators, scalers, deg=deg_hist)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))

    def forward(self, data):
        x = self.input(data.x.float())
        for conv, norm in zip(self.convs, self.norms):
            x = norm(conv(x, data.edge_index))
            x = F.relu(x)
            x = F.dropout(x, self.dropout, training=self.training)
        return self.head(global_mean_pool(x, data.batch))


class GPSBaseline(nn.Module):
    """GraphGPS-style baseline using local GIN + global multi-head attention via PyG GPSConv.

    Laplacian PE, when enabled by the data loader, is concatenated to x before this model.
    """
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=4, heads=4, dropout=0.2):
        if not PYG_AVAILABLE:
            raise ImportError("torch-geometric is required for GPSBaseline")
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            local = GINConv(_MLP(hidden_dim, hidden_dim, hidden_dim), train_eps=True)
            self.layers.append(GPSConv(hidden_dim, conv=local, heads=heads, dropout=dropout, attn_type="multihead"))
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))

    def forward(self, data):
        x = self.input(data.x.float())
        for layer in self.layers:
            x = layer(x, data.edge_index, batch=data.batch)
            x = F.dropout(x, self.dropout, training=self.training)
        return self.head(global_mean_pool(x, data.batch))
