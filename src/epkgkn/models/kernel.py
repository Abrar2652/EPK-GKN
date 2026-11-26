from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn


class HierarchicalTemplateNet(nn.Module):
    """Length-wise hidden-template network used for HSP-style and EPK features.

    Each retained path length has its own bias-free linear template bank, followed by an MLP.
    Optionally, a globally pooled enrichment vector is appended after template matching to create
    the explicit post-pooling control.
    """

    def __init__(
        self,
        block_dims: Dict[int, int],
        template_channels: Dict[int, int],
        output_dim: int,
        hidden_dims=(256, 128),
        dropout: float = 0.2,
        norm: str = "batch_norm",
        pooled_dim: int = 0,
        pooled_projection: int = 0,
    ):
        super().__init__()
        self.lengths = sorted(k for k in block_dims if k in template_channels)
        self.templates = nn.ModuleDict({
            str(r): nn.Linear(block_dims[r], template_channels[r], bias=False)
            for r in self.lengths
        })
        template_dim = sum(template_channels[r] for r in self.lengths)
        self.pooled_dim = int(pooled_dim)
        self.pooled_projection = int(pooled_projection)
        if self.pooled_dim > 0 and self.pooled_projection > 0:
            self.pool_proj = nn.Sequential(
                nn.Linear(self.pooled_dim, self.pooled_projection),
                nn.PReLU(),
            )
            head_in = template_dim + self.pooled_projection
        else:
            self.pool_proj = None
            head_in = template_dim + self.pooled_dim

        def norm_layer(d):
            if norm == "layer":
                return nn.LayerNorm(d)
            if norm == "batch_norm":
                return nn.BatchNorm1d(d)
            if norm in ("none", None):
                return nn.Identity()
            raise ValueError(f"Unknown norm {norm}")

        h1, h2 = hidden_dims
        self.head = nn.Sequential(
            nn.Linear(head_in, h1),
            norm_layer(h1),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            norm_layer(h2),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, output_dim),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.templates.values():
            nn.init.xavier_uniform_(layer.weight)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in self.templates.values():
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def embed(self, blocks: Dict[int, torch.Tensor], pooled: Optional[torch.Tensor] = None) -> torch.Tensor:
        responses = [self.templates[str(r)](blocks[r]) for r in self.lengths]
        h = torch.cat(responses, dim=-1)
        if self.pooled_dim > 0:
            if pooled is None:
                raise ValueError("pooled features required for post-pool variant")
            p = self.pool_proj(pooled) if self.pool_proj is not None else pooled
            h = torch.cat([h, p], dim=-1)
        return h

    def forward(self, blocks: Dict[int, torch.Tensor], pooled: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.head(self.embed(blocks, pooled))
