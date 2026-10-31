from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class DataEmbedding(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int, dropout: float):
        super().__init__()
        self.token = nn.Linear(input_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(100).float().unsqueeze(1)
        divisor = (
            torch.arange(0, embed_dim, 2).float()
            * -(math.log(10000.0) / embed_dim)
        ).exp()
        encoding = torch.zeros(100, embed_dim)
        offsets = [2016, 288, 12]
        for index, offset in enumerate(offsets):
            part = slice(index * 12, (index + 1) * 12)
            encoding[part, 0::2] = torch.sin(
                (position[part] + offset) * divisor
            )
            encoding[part, 1::2] = torch.cos(
                (position[part] + offset) * divisor
            )
        self.register_buffer("position", encoding.unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Source layout B,N,F,T -> B,N,T,E.
        values = self.norm(self.token(inputs.permute(0, 1, 3, 2)))
        temporal = self.position[:, : values.shape[2]].unsqueeze(2)
        values = values.permute(0, 2, 1, 3) + temporal.expand_as(
            values.permute(0, 2, 1, 3)
        )
        return self.dropout(values).permute(0, 2, 1, 3)


class TemporalAttentionLayer(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.norm_1 = nn.LayerNorm(embed_dim)
        self.norm_2 = nn.LayerNorm(embed_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        query, key, value = (
            self.query(values),
            self.key(values),
            self.value(values),
        )
        attention = F.softmax(
            query @ key.transpose(-1, -2) / math.sqrt(values.shape[-1]),
            dim=-1,
        )
        attended = self.attention_dropout(attention) @ value
        values = self.norm_1(attended + values)
        return self.norm_2(self.feed_forward(values) + values)


class TemporalAttention(nn.Module):
    def __init__(
        self, embed_dim: int, hidden_dim: int, dropout: float, layers: int
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            TemporalAttentionLayer(embed_dim, hidden_dim, dropout)
            for _ in range(layers)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            values = layer(values)
        return values


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, embed_dim: int, kernels: list[int]):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(
                embed_dim,
                embed_dim,
                kernel_size=(kernel, 1),
                padding=(kernel // 2, 0),
            )
            for kernel in kernels
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # The source overwrites conv_out in the loop; only the last kernel is
        # used in the result, while every convolution remains trainable.
        convolved = None
        for conv in self.convs:
            convolved = conv(values.permute(0, 3, 2, 1))
        assert convolved is not None
        return self.norm(convolved.permute(0, 3, 2, 1) + values)


class GatedFusion(nn.Module):
    def __init__(self, dimension: int, hidden_dim: int = 128):
        super().__init__()
        self.attention = nn.Linear(dimension, dimension)
        self.convolution = nn.Linear(dimension, dimension, bias=False)
        self.output = nn.Sequential(
            nn.Linear(dimension, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dimension),
        )

    def forward(
        self, attention: torch.Tensor, convolution: torch.Tensor
    ) -> torch.Tensor:
        attention = self.attention(attention)
        convolution = self.convolution(convolution)
        gate = torch.sigmoid(attention + convolution)
        return self.output(gate * attention + (1.0 - gate) * convolution)


class DynamicAdjacency(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.embedding = nn.Conv2d(1, channels, 1)

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        batch, nodes, _ = flow.shape
        embedded = self.embedding(flow.permute(0, 2, 1).unsqueeze(1))
        embedded = embedded.reshape(batch, -1, nodes)
        return F.softmax(F.relu(embedded.transpose(1, 2) @ embedded), dim=-1)


class FusionAdjacency(nn.Module):
    def __init__(
        self, cost: torch.Tensor, similarity: torch.Tensor
    ):
        super().__init__()
        self.register_buffer("cost", cost.unsqueeze(0))
        self.register_buffer("similarity", similarity.unsqueeze(0))
        self.cost_weight = nn.Parameter(torch.tensor(1.0))
        self.dynamic_weight = nn.Parameter(torch.tensor(1.0))
        self.similarity_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, dynamic: torch.Tensor) -> torch.Tensor:
        return (
            self.cost_weight * self.cost
            + self.dynamic_weight * dynamic
            + self.similarity_weight * self.similarity
        )


class DenseChebConv(nn.Module):
    """Dense equivalent of PyG ChebConv(K), with unit sparse edge weights."""

    def __init__(self, input_dim: int, output_dim: int, order: int):
        super().__init__()
        self.linears = nn.ModuleList(
            nn.Linear(input_dim, output_dim, bias=False) for _ in range(order)
        )
        self.bias = nn.Parameter(torch.empty(output_dim))
        bound = 1 / math.sqrt(input_dim)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self, values: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        nodes = adjacency.shape[-1]
        # dense_to_sparse passes no edge weights to ChebConv. Thus every
        # non-zero fused edge has unit weight; self-loops are removed by
        # get_laplacian before the scaled normalized Laplacian is formed.
        graph = (adjacency != 0).to(values.dtype)
        identity = torch.eye(nodes, device=values.device, dtype=values.dtype)
        graph = graph * (1.0 - identity)
        degree = graph.sum(-1).clamp_min(1).pow(-0.5)
        normalized = degree.unsqueeze(-1) * graph * degree.unsqueeze(-2)
        first = values
        output = self.linears[0](first)
        if len(self.linears) > 1:
            second = -(normalized @ values)
            output = output + self.linears[1](second)
        for linear in self.linears[2:]:
            third = -2.0 * (normalized @ second) - first
            output = output + linear(third)
            first, second = second, third
        return output + self.bias


class DynamicChebNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        layers: int,
        dropout: float,
        order: int,
    ):
        super().__init__()
        dimensions = [input_dim] + [hidden_dim] * (layers - 1) + [output_dim]
        self.convs = nn.ModuleList(
            DenseChebConv(dimensions[index], dimensions[index + 1], order)
            for index in range(layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, values: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        batch, nodes, steps, embed = values.shape
        values = values.reshape(batch, nodes, steps * embed)
        for index, conv in enumerate(self.convs):
            values = conv(values, adjacency)
            if index < len(self.convs) - 1:
                values = self.dropout(F.relu(values))
        return values


class OutputLayer(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dims: list[int], output_dim: int
    ):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend((nn.ReLU(), nn.Linear(previous, hidden)))
            previous = hidden
        layers.append(nn.Linear(previous, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(self.norm(values))


class TMDCN(nn.Module):
    """Wrapper around the reference implementation's eleven jointly trained modules."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        history: int = 4,
        input_dim: int = 1,
        embed_dim: int = 32,
        attention_layers: int = 4,
        attention_hidden_dim: int = 128,
        temporal_kernels: list[int] | None = None,
        dynamic_channels: int = 32,
        graph_layers: int = 2,
        graph_order: int = 3,
        graph_hidden_dim: int = 512,
        graph_output_dim: int = 256,
        output_hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        **_: Any,
    ):
        super().__init__()
        temporal_kernels = temporal_kernels or [5, 9, 13]
        output_hidden_dims = output_hidden_dims or [128, 64, 16]
        self.history, self.horizon = history, horizon
        self.embedding = DataEmbedding(input_dim, embed_dim, dropout)
        # Week/day branches are constructed and optimized in the reference implementation even
        # though the configured num_weeks=num_days=0 forward path never uses them.
        self.attention_week = TemporalAttention(
            embed_dim, attention_hidden_dim, dropout, attention_layers
        )
        self.attention_day = TemporalAttention(
            embed_dim, attention_hidden_dim, dropout, attention_layers
        )
        self.attention_hour = TemporalAttention(
            embed_dim, attention_hidden_dim, dropout, attention_layers
        )
        self.convolution_week = MultiScaleTemporalConv(
            embed_dim, temporal_kernels
        )
        self.convolution_day = MultiScaleTemporalConv(
            embed_dim, temporal_kernels
        )
        self.convolution_hour = MultiScaleTemporalConv(
            embed_dim, temporal_kernels
        )
        self.fusion = GatedFusion(embed_dim)
        self.dynamic_adjacency = DynamicAdjacency(dynamic_channels)
        # The reference implementation thresholds a DTW graph. Dynamic softmax is dense, so
        # PyG subsequently sees a complete graph regardless of this buffer.
        similarity = (adjacency > 0).float()
        self.adjacency_fusion = FusionAdjacency(adjacency, similarity)
        self.graph = DynamicChebNet(
            history * embed_dim,
            graph_hidden_dim,
            graph_output_dim,
            graph_layers,
            dropout,
            graph_order,
        )
        self.output = OutputLayer(
            graph_output_dim, output_hidden_dims, horizon
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs[:, -self.history :]
        # DataEmbedding source contract is B,N,F,T.
        source = inputs.permute(0, 2, 3, 1)
        embedded = self.embedding(source)
        hour = embedded
        attended = self.attention_hour(hour)
        convolved = self.convolution_hour(hour)
        fused = self.fusion(attended, convolved) + embedded
        dynamic = self.dynamic_adjacency(source[:, :, 0, :])
        adjacency = self.adjacency_fusion(dynamic)
        prediction = self.output(self.graph(fused, adjacency))
        return prediction.permute(0, 2, 1).unsqueeze(-1)
