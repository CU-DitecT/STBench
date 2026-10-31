from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class Conv2dSame(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation,
        batch_norm_decay: float,
        bias: bool = True,
    ):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(input_dim, output_dim, 1, bias=bias)
        self.batch_norm = nn.BatchNorm2d(output_dim, momentum=batch_norm_decay)
        nn.init.xavier_uniform_(self.conv.weight)
        if bias:
            nn.init.zeros_(self.conv.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.conv(values.permute(0, 3, 2, 1))
        values = self.batch_norm(values)
        if self.activation is not None:
            values = F.relu_(values)
        return values.permute(0, 3, 2, 1)


class FullyConnected(nn.Module):
    def __init__(
        self,
        input_dims: int | list[int],
        units: int | list[int],
        activations,
        batch_norm_decay: float,
        bias: bool = True,
    ):
        super().__init__()
        if isinstance(units, int):
            input_dims, units, activations = [input_dims], [units], [activations]
        self.layers = nn.ModuleList(
            Conv2dSame(source, target, activation, batch_norm_decay, bias)
            for source, target, activation in zip(input_dims, units, activations)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            values = layer(values)
        return values


class SpatioTemporalEmbedding(nn.Module):
    def __init__(self, dimension: int, batch_norm_decay: float):
        super().__init__()
        self.spatial = FullyConnected(
            [dimension, dimension],
            [dimension, dimension],
            [F.relu, None],
            batch_norm_decay,
        )
        self.temporal = FullyConnected(
            [295, dimension],
            [dimension, dimension],
            [F.relu, None],
            batch_norm_decay,
        )

    def forward(
        self, spatial_embedding: torch.Tensor, temporal_embedding: torch.Tensor
    ) -> torch.Tensor:
        spatial = self.spatial(spatial_embedding.unsqueeze(0).unsqueeze(0))
        day = F.one_hot(temporal_embedding[..., 0].long() % 7, 7)
        time = F.one_hot(temporal_embedding[..., 1].long() % 288, 288)
        temporal = self.temporal(
            torch.cat((day, time), dim=-1).float().unsqueeze(2)
        )
        return spatial + temporal


def _split_heads(values: torch.Tensor, heads: int) -> torch.Tensor:
    # The reference implementation uses heads as the split *size*. It equals head_dim
    # in its K=8,d=8 configuration, so preserve that implementation.
    return torch.cat(torch.split(values, heads, dim=-1), dim=0)


def _merge_heads(values: torch.Tensor, batch: int) -> torch.Tensor:
    return torch.cat(torch.split(values, batch, dim=0), dim=-1)


class SpatialAttention(nn.Module):
    def __init__(self, heads: int, head_dim: int, decay: float):
        super().__init__()
        dimension = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.query = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.key = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.value = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.output = FullyConnected(dimension, dimension, F.relu, decay)

    def forward(self, values: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        batch = values.shape[0]
        joined = torch.cat((values, embedding), dim=-1)
        query = _split_heads(self.query(joined), self.heads)
        key = _split_heads(self.key(joined), self.heads)
        value = _split_heads(self.value(joined), self.heads)
        attention = F.softmax(
            query.matmul(key.transpose(2, 3)) / math.sqrt(self.head_dim), dim=-1
        )
        return self.output(_merge_heads(attention.matmul(value), batch))


class TemporalAttention(nn.Module):
    def __init__(
        self, heads: int, head_dim: int, decay: float, mask: bool = False
    ):
        super().__init__()
        dimension = heads * head_dim
        self.heads, self.head_dim, self.mask = heads, head_dim, mask
        self.query = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.key = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.value = FullyConnected(2 * dimension, dimension, F.relu, decay)
        self.output = FullyConnected(dimension, dimension, F.relu, decay)

    def forward(self, values: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        batch = values.shape[0]
        joined = torch.cat((values, embedding), dim=-1)
        query = _split_heads(self.query(joined), self.heads).permute(0, 2, 1, 3)
        key = _split_heads(self.key(joined), self.heads).permute(0, 2, 3, 1)
        value = _split_heads(self.value(joined), self.heads).permute(0, 2, 1, 3)
        scores = query.matmul(key) / math.sqrt(self.head_dim)
        if self.mask:
            mask = torch.tril(
                torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device)
            )
            scores = torch.where(mask, scores, scores.new_tensor(-(2**15) + 1))
        attended = F.softmax(scores, dim=-1).matmul(value).permute(0, 2, 1, 3)
        return self.output(_merge_heads(attended, batch))


class GatedFusion(nn.Module):
    def __init__(self, dimension: int, decay: float):
        super().__init__()
        self.spatial = FullyConnected(
            dimension, dimension, None, decay, bias=False
        )
        self.temporal = FullyConnected(dimension, dimension, None, decay)
        self.output = FullyConnected(
            [dimension, dimension],
            [dimension, dimension],
            [F.relu, None],
            decay,
        )

    def forward(
        self, spatial: torch.Tensor, temporal: torch.Tensor
    ) -> torch.Tensor:
        gate = torch.sigmoid(self.spatial(spatial) + self.temporal(temporal))
        return self.output(gate * spatial + (1.0 - gate) * temporal)


class AttentionBlock(nn.Module):
    def __init__(self, heads: int, head_dim: int, decay: float):
        super().__init__()
        self.spatial = SpatialAttention(heads, head_dim, decay)
        self.temporal = TemporalAttention(heads, head_dim, decay)
        self.fusion = GatedFusion(heads * head_dim, decay)

    def forward(self, values: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        return values + self.fusion(
            self.spatial(values, embedding),
            self.temporal(values, embedding),
        )


class TransformAttention(nn.Module):
    def __init__(self, heads: int, head_dim: int, decay: float):
        super().__init__()
        dimension = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.query = FullyConnected(dimension, dimension, F.relu, decay)
        self.key = FullyConnected(dimension, dimension, F.relu, decay)
        self.value = FullyConnected(dimension, dimension, F.relu, decay)
        self.output = FullyConnected(dimension, dimension, F.relu, decay)

    def forward(
        self,
        values: torch.Tensor,
        history_embedding: torch.Tensor,
        future_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch = values.shape[0]
        query = _split_heads(self.query(future_embedding), self.heads)
        key = _split_heads(self.key(history_embedding), self.heads)
        value = _split_heads(self.value(values), self.heads)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 3, 1)
        value = value.permute(0, 2, 1, 3)
        attention = F.softmax(
            query.matmul(key) / math.sqrt(self.head_dim), dim=-1
        )
        attended = attention.matmul(value).permute(0, 2, 1, 3)
        return self.output(_merge_heads(attended, batch))


def _read_spatial_embedding(
    source: str | Path | torch.Tensor | None,
    nodes: int,
    dimension: int,
) -> torch.Tensor:
    if isinstance(source, torch.Tensor):
        return source.float()
    embedding = torch.zeros(nodes, dimension)
    if source is None:
        return embedding
    lines = Path(source).read_text(encoding="utf-8").splitlines()
    file_nodes, file_dimension = (int(value) for value in lines[0].split())
    if (file_nodes, file_dimension) != (nodes, dimension):
        raise ValueError(
            f"GMAN embedding is {(file_nodes, file_dimension)}, "
            f"expected {(nodes, dimension)}"
        )
    for line in lines[1:]:
        fields = line.split()
        embedding[int(fields[0])] = torch.tensor(
            [float(value) for value in fields[1:]]
        )
    return embedding


class GMAN(nn.Module):
    """GMAN with a precomputed node2vec spatial embedding (scripts/prepare_inputs.py)."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        history: int = 5,
        spatial_embedding: str | Path | torch.Tensor | None = None,
        attention_heads: int = 8,
        head_dim: int = 8,
        layers: int = 5,
        batch_norm_decay: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        dimension = attention_heads * head_dim
        self.history, self.horizon = history, horizon
        self.register_buffer(
            "spatial_embedding",
            _read_spatial_embedding(spatial_embedding, num_nodes, dimension),
        )
        self.embedding = SpatioTemporalEmbedding(dimension, batch_norm_decay)
        self.encoder = nn.ModuleList(
            AttentionBlock(attention_heads, head_dim, batch_norm_decay)
            for _ in range(layers)
        )
        self.decoder = nn.ModuleList(
            AttentionBlock(attention_heads, head_dim, batch_norm_decay)
            for _ in range(layers)
        )
        self.transform = TransformAttention(
            attention_heads, head_dim, batch_norm_decay
        )
        self.input = FullyConnected(
            [1, dimension],
            [dimension, dimension],
            [F.relu, None],
            batch_norm_decay,
        )
        self.output = FullyConnected(
            [dimension, dimension],
            [dimension, 1],
            [F.relu, None],
            batch_norm_decay,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.input(inputs)
        positions = torch.arange(
            self.history + self.horizon, device=inputs.device
        )
        temporal = positions.view(1, -1, 1).expand(inputs.shape[0], -1, 2)
        embedding = self.embedding(self.spatial_embedding, temporal)
        history_embedding = embedding[:, : self.history]
        future_embedding = embedding[:, self.history :]
        for block in self.encoder:
            values = block(values, history_embedding)
        values = self.transform(values, history_embedding, future_embedding)
        for block in self.decoder:
            values = block(values, future_embedding)
        return self.output(values)
