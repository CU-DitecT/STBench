from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _fusion_adjacency(adjacency: torch.Tensor, steps: int = 4) -> torch.Tensor:
    nodes = adjacency.shape[0]
    fused = adjacency.new_zeros(nodes * steps, nodes * steps)
    for step in range(steps):
        start = step * nodes
        fused[start : start + nodes, start : start + nodes] = adjacency
    for node in range(nodes):
        for step in range(steps - 1):
            left, right = step * nodes + node, (step + 1) * nodes + node
            fused[left, right] = fused[right, left] = 1
    fused[3 * nodes : 4 * nodes, :nodes] = adjacency
    fused[:nodes, 3 * nodes : 4 * nodes] = adjacency
    bridge = fused[:nodes, nodes : 2 * nodes]
    fused[2 * nodes : 3 * nodes, :nodes] = bridge
    fused[:nodes, 2 * nodes : 3 * nodes] = bridge
    fused[nodes : 2 * nodes, 3 * nodes : 4 * nodes] = bridge
    fused[3 * nodes : 4 * nodes, nodes : 2 * nodes] = bridge
    fused.fill_diagonal_(1)
    degree = (fused.sum(1) + 1e-6).pow(-0.5)
    return degree[:, None] * fused * degree[None, :]


class PositionEmbedding(nn.Module):
    def __init__(self, timesteps: int, nodes: int, channels: int):
        super().__init__()
        self.temporal = nn.Parameter(torch.randn(1, timesteps, 1, channels))
        self.spatial = nn.Parameter(torch.randn(1, 1, nodes, channels))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.temporal + self.spatial


class GraphConv(nn.Module):
    def __init__(
        self,
        adjacency: torch.Tensor,
        input_channels: int,
        output_channels: int,
        activation: str,
    ):
        super().__init__()
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.output_channels, self.activation = output_channels, activation
        multiplier = 2 if activation == "GLU" else 1
        self.projection = nn.Linear(input_channels, multiplier * output_channels)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        values = (self.adjacency * mask) @ values.permute(1, 0, 2)
        values = self.projection(values.permute(1, 0, 2))
        if self.activation == "GLU":
            left, right = values.split(self.output_channels, dim=-1)
            return left * torch.sigmoid(right)
        return F.relu(values)


class STSGCM(nn.Module):
    def __init__(
        self,
        adjacency: torch.Tensor,
        filters: list[int],
        input_channels: int,
        nodes: int,
        activation: str,
    ):
        super().__init__()
        self.nodes = nodes
        self.convs = nn.ModuleList(
            GraphConv(
                adjacency,
                input_channels if index == 0 else filters[index - 1],
                output_channels,
                activation,
            )
            for index, output_channels in enumerate(filters)
        )

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        candidates = []
        for conv in self.convs:
            values = conv(values, mask)
            candidates.append(values[self.nodes : 2 * self.nodes].unsqueeze(0))
        return torch.cat(candidates, dim=0).max(dim=0).values


class STFGNNLayer(nn.Module):
    def __init__(
        self,
        adjacency: torch.Tensor,
        timesteps: int,
        nodes: int,
        channels: int,
        filters: list[int],
        activation: str,
    ):
        super().__init__()
        self.nodes, self.channels = nodes, channels
        self.position = PositionEmbedding(timesteps, nodes, channels)
        self.temporal_left = nn.Conv2d(
            channels, channels, kernel_size=(1, 2), dilation=(1, 3)
        )
        self.temporal_right = nn.Conv2d(
            channels, channels, kernel_size=(1, 2), dilation=(1, 3)
        )
        self.modules_by_time = nn.ModuleList(
            STSGCM(adjacency, filters, channels, nodes, activation)
            for _ in range(timesteps - 3)
        )

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        values = self.position(values)
        temporal = values.permute(0, 3, 2, 1)
        residual = torch.sigmoid(self.temporal_left(temporal)) * torch.tanh(
            self.temporal_right(temporal)
        )
        outputs = []
        for index, module in enumerate(self.modules_by_time):
            window = values[:, index : index + 4].reshape(
                -1, 4 * self.nodes, self.channels
            )
            outputs.append(
                module(window.permute(1, 0, 2), mask)
                .permute(1, 0, 2)
                .unsqueeze(1)
            )
        return torch.cat(outputs, dim=1) + residual.permute(0, 3, 2, 1)


class OutputLayer(nn.Module):
    def __init__(self, timesteps: int, channels: int):
        super().__init__()
        self.timesteps, self.channels = timesteps, channels
        self.hidden = nn.Linear(timesteps * channels, 128)
        self.output = nn.Linear(128, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, nodes, _ = values.shape
        values = values.permute(0, 2, 1, 3).reshape(
            batch, nodes, self.timesteps * self.channels
        )
        return self.output(F.relu(self.hidden(values))).permute(0, 2, 1)


class STFGNN(nn.Module):
    """The three-layer, four-frame STFGNN architecture of the reference implementation."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        history: int = 5,
        input_dim: int = 1,
        hidden_dim: int = 64,
        filters: list[list[int]] | None = None,
        layers: int | None = None,
        activation: str = "GLU",
        use_mask: bool = True,
        **_: Any,
    ):
        super().__init__()
        filters = filters or [[hidden_dim, hidden_dim, hidden_dim]] * (
            layers or 3
        )
        fused = _fusion_adjacency(adjacency)
        if use_mask:
            self.mask = nn.Parameter((fused != 0).float())
        else:
            self.register_buffer("mask", torch.ones_like(fused), persistent=False)
        self.input = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList()
        timesteps, channels = history, hidden_dim
        for layer_filters in filters:
            self.layers.append(
                STFGNNLayer(
                    fused,
                    timesteps,
                    num_nodes,
                    channels,
                    layer_filters,
                    activation,
                )
            )
            timesteps -= 3
            channels = layer_filters[-1]
        self.outputs = nn.ModuleList(
            OutputLayer(timesteps, channels) for _ in range(horizon)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.input(inputs)
        for layer in self.layers:
            values = layer(values, self.mask)
        prediction = torch.cat([layer(values) for layer in self.outputs], dim=1)
        return prediction.unsqueeze(-1)
