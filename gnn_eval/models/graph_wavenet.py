from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..data import row_normalize


class NodeConv(nn.Module):
    def forward(self, inputs: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if adjacency.ndim == 2:
            return torch.einsum("bcnt,nm->bcmt", inputs, adjacency).contiguous()
        if adjacency.ndim == 3:
            return torch.einsum("bcnt,bnm->bcmt", inputs, adjacency).contiguous()
        raise ValueError(
            f"Graph support must have 2 or 3 dimensions, got {adjacency.ndim}"
        )


class DiffusionGraphConv(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        support_count: int,
        order: int,
        dropout: float,
    ):
        super().__init__()
        self.node_conv = NodeConv()
        self.order = order
        self.dropout = dropout
        channels = (order * support_count + 1) * input_channels
        self.projection = nn.Conv2d(channels, output_channels, kernel_size=1)

    def forward(
        self, inputs: torch.Tensor, supports: list[torch.Tensor]
    ) -> torch.Tensor:
        outputs = [inputs]
        for adjacency in supports:
            propagated = self.node_conv(inputs, adjacency)
            outputs.append(propagated)
            for _ in range(2, self.order + 1):
                propagated = self.node_conv(propagated, adjacency)
                outputs.append(propagated)
        result = self.projection(torch.cat(outputs, dim=1))
        return F.dropout(result, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """Graph WaveNet with physical and adaptive graph supports."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        input_dim: int = 1,
        hidden_dim: int = 32,
        dropout: float = 0.3,
        blocks: int = 4,
        layers: int = 2,
        graph_order: int = 2,
        adaptive_adjacency: bool = True,
        **_: Any,
    ):
        super().__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.adaptive_adjacency = adaptive_adjacency
        self.register_buffer("forward_adjacency", row_normalize(adjacency))
        self.register_buffer("reverse_adjacency", row_normalize(adjacency.T))
        support_count = 2 + int(adaptive_adjacency)
        if adaptive_adjacency:
            self.node_source = nn.Parameter(torch.randn(num_nodes, 10))
            self.node_target = nn.Parameter(torch.randn(10, num_nodes))

        self.start = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.filters = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.skips = nn.ModuleList()
        self.residuals = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        receptive_field = 1
        for _ in range(blocks):
            dilation = 1
            for _ in range(layers):
                self.filters.append(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=(1, 2),
                        dilation=(1, dilation),
                    )
                )
                self.gates.append(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=(1, 2),
                        dilation=(1, dilation),
                    )
                )
                self.residuals.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
                self.skips.append(nn.Conv2d(hidden_dim, hidden_dim * 8, kernel_size=1))
                self.norms.append(nn.BatchNorm2d(hidden_dim))
                self.graph_convs.append(
                    DiffusionGraphConv(
                        hidden_dim,
                        hidden_dim,
                        support_count,
                        graph_order,
                        dropout,
                    )
                )
                receptive_field += dilation
                dilation *= 2
        self.receptive_field = receptive_field
        self.end_1 = nn.Conv2d(hidden_dim * 8, hidden_dim * 16, kernel_size=1)
        self.end_2 = nn.Conv2d(hidden_dim * 16, horizon, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs.permute(0, 3, 2, 1)
        if values.shape[-1] < self.receptive_field:
            values = F.pad(values, (self.receptive_field - values.shape[-1], 0))
        values = self.start(values)
        supports = [self.forward_adjacency, self.reverse_adjacency]
        if self.adaptive_adjacency:
            supports.append(F.softmax(F.relu(self.node_source @ self.node_target), dim=1))
        skip: torch.Tensor | None = None
        for index in range(self.blocks * self.layers):
            residual = values
            values = torch.tanh(self.filters[index](values)) * torch.sigmoid(
                self.gates[index](values)
            )
            current_skip = self.skips[index](values)
            if skip is not None:
                skip = skip[..., -current_skip.shape[-1] :]
            skip = current_skip if skip is None else skip + current_skip
            values = self.graph_convs[index](values, supports)
            values = self.norms[index](
                values + residual[..., -values.shape[-1] :]
            )
        assert skip is not None
        output = self.end_2(F.relu(self.end_1(F.relu(skip))))
        return output[..., -1:].permute(0, 1, 2, 3)
