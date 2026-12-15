from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dims: Sequence[int], dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(int(dims[i]), int(dims[i + 1])))
            if i < len(dims) - 2:
                layers.append(nn.SiLU())
                layers.append(nn.LayerNorm(int(dims[i + 1])))
                if dropout > 0:
                    layers.append(nn.Dropout(float(dropout)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EdgeMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.message_mlp = MLP(
            [2 * hidden_dim + edge_dim, hidden_dim, hidden_dim], dropout=dropout
        )
        self.update_mlp = MLP([2 * hidden_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src = edge_index[0]
        dst = edge_index[1]
        msg_input = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        msg = self.message_mlp(msg_input)

        agg = h.new_zeros((h.shape[0], msg.shape[1]))
        agg.index_add_(0, dst, msg)
        deg = h.new_zeros((h.shape[0], 1))
        deg.index_add_(
            0, dst, torch.ones((dst.shape[0], 1), device=h.device, dtype=h.dtype)
        )
        agg = agg / deg.clamp_min(1.0)

        update = self.update_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h + update)


class EdgeGNNRegressor(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_encoder = MLP([node_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.blocks = nn.ModuleList(
            [
                EdgeMessageBlock(
                    hidden_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout
                )
                for _ in range(int(num_layers))
            ]
        )
        self.head = MLP(
            [hidden_dim, hidden_dim, max(32, hidden_dim // 2), 1], dropout=dropout
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.node_encoder(batch["x"])
        for block in self.blocks:
            h = block(h, batch["edge_index"], batch["edge_attr"])
        return self.head(h)


class MLPRegressor(nn.Module):
    def __init__(
        self,
        node_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        dims = [node_dim] + [hidden_dim] * int(num_layers) + [1]
        self.net = MLP(dims, dropout=dropout)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["x"])


def build_model(
    model_type: str,
    node_dim: int,
    edge_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
) -> nn.Module:
    model_type = str(model_type).lower()
    if model_type == "edge_gnn":
        return EdgeGNNRegressor(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    if model_type == "mlp":
        return MLPRegressor(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model_type: {model_type}")
