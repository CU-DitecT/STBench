from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _random_matrix(rows: int, dimension: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    blocks = []
    for _ in range(math.ceil(rows / dimension)):
        matrix = torch.randn(dimension, dimension, generator=generator)
        orthogonal, _ = torch.linalg.qr(matrix)
        blocks.append(orthogonal.T)
    orthogonal = torch.vstack(blocks)[:rows]
    multiplier = torch.norm(
        torch.randn(rows, dimension, generator=generator), dim=1
    )
    return torch.diag(multiplier) @ orthogonal


def _random_features(
    values: torch.Tensor,
    projection: torch.Tensor,
    query: bool,
    stabilizer: float = 1e-6,
) -> torch.Tensor:
    values = values / torch.sqrt(
        torch.sqrt(values.new_tensor(values.shape[-1], dtype=torch.float32))
    )
    ratio = 1.0 / torch.sqrt(
        values.new_tensor(projection.shape[0], dtype=torch.float32)
    )
    projected = torch.einsum("bnhd,md->bnhm", values, projection)
    diagonal = torch.square(values).sum(dim=-1, keepdim=True) / 2.0
    if query:
        maximum = projected.max(dim=-1, keepdim=True).values
    else:
        maximum = projected.max(dim=-1, keepdim=True).values
        maximum = maximum.max(dim=-3, keepdim=True).values
    return ratio * (torch.exp(projected - diagonal - maximum) + stabilizer)


def _linear_kernel(
    values: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    first = first.permute(1, 0, 2, 3)
    second = second.permute(1, 0, 2, 3)
    values = values.permute(1, 0, 2, 3)
    product = torch.einsum("nbhm,nbhd->bhmd", second, values)
    numerator = torch.einsum("nbhm,bhmd->nbhd", first, product)
    total = torch.einsum(
        "nbhm,n->bhm",
        second,
        torch.ones(second.shape[0], device=second.device),
    )
    denominator = torch.einsum("nbhm,bhm->nbh", first, total).unsqueeze(-1)
    return numerator.permute(1, 0, 2, 3) / denominator.permute(1, 0, 2, 3)


class ApproximateGraphConv(nn.Module):
    def __init__(
        self, channels: int, dropout: float, temperature: float, features: int
    ):
        super().__init__()
        self.temperature, self.features = temperature, features
        self.input = nn.Conv2d(channels, channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        values: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = torch.sigmoid(self.input(values)) * self.output(values)
        values = self.dropout(values).permute(0, 2, 3, 1)
        dimension = first.shape[-1]
        seed = int(
            torch.ceil(torch.abs(first.detach().sum()) * 1e8)
            .to(torch.int64)
            .cpu()
        )
        projection = _random_matrix(
            self.features, dimension, seed
        ).to(device=first.device, dtype=first.dtype)
        first = _random_features(
            first / math.sqrt(self.temperature), projection, True
        )
        second = _random_features(
            second / math.sqrt(self.temperature), projection, False
        )
        values = _linear_kernel(values, first, second)
        return values.permute(0, 3, 1, 2), first, second


class BigST(nn.Module):
    """Faithful BigST linearized spatial-attention architecture."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        history: int = 5,
        input_dim: int = 1,
        hidden_dim: int = 32,
        num_layers: int = 3,
        temperature: float = 0.25,
        random_feature_dim: int = 64,
        node_dim: int | None = None,
        time_dim: int | None = None,
        time_of_day_size: int = 28800,
        day_of_week_size: int = 7,
        residual: bool = True,
        layer_norm: bool = True,
        spatial_loss: bool = False,
        dropout: float = 0.3,
        **_: Any,
    ):
        super().__init__()
        node_dim = node_dim or hidden_dim
        time_dim = time_dim or hidden_dim
        self.history, self.input_dim = history, input_dim
        self.residual, self.layer_norm = residual, layer_norm
        self.use_spatial_loss = spatial_loss
        self.time_of_day_size, self.day_of_week_size = (
            time_of_day_size,
            day_of_week_size,
        )
        self.node_embedding = nn.Parameter(torch.empty(num_nodes, node_dim))
        self.time_embedding = nn.Parameter(
            torch.empty(time_of_day_size, time_dim)
        )
        self.week_embedding = nn.Parameter(
            torch.empty(day_of_week_size, time_dim)
        )
        nn.init.xavier_uniform_(self.node_embedding)
        nn.init.xavier_uniform_(self.time_embedding)
        nn.init.xavier_uniform_(self.week_embedding)
        self.input_embedding = nn.Conv2d(
            history * input_dim, hidden_dim, 1
        )
        graph_channels = node_dim + 2 * time_dim
        self.first_node_projection = nn.Conv2d(
            graph_channels, hidden_dim, 1
        )
        self.second_node_projection = nn.Conv2d(
            graph_channels, hidden_dim, 1
        )
        channels = hidden_dim * 4
        self.convs = nn.ModuleList(
            ApproximateGraphConv(
                channels,
                dropout,
                temperature,
                random_feature_dim,
            )
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(channels) for _ in range(num_layers)
        )
        self.regression = nn.Conv2d(channels * 2, horizon, 1)

    def _embeddings(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, nodes = inputs.shape[:2]
        node = self.node_embedding.unsqueeze(0).expand(batch, -1, -1)
        if inputs.shape[-1] >= 3:
            time_index = (
                inputs[:, :, -1, 1] * self.time_of_day_size
            ).long().clamp(0, self.time_of_day_size - 1)
            week_index = inputs[:, :, -1, 2].long().clamp(
                0, self.day_of_week_size - 1
            )
            time, week = (
                self.time_embedding[time_index],
                self.week_embedding[week_index],
            )
        else:
            time = inputs.new_zeros(batch, nodes, self.time_embedding.shape[1])
            week = inputs.new_zeros(batch, nodes, self.week_embedding.shape[1])
        return node, time, week

    def _forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Shared B,T,N,F -> source B,N,T,F.
        inputs = inputs.permute(0, 2, 1, 3)
        batch, nodes = inputs.shape[:2]
        node, time, week = self._embeddings(inputs)
        flattened = inputs[..., : self.input_dim].contiguous().view(
            batch, nodes, -1
        )
        values = self.input_embedding(
            flattened.transpose(1, 2).unsqueeze(-1)
        )
        node = node.transpose(1, 2).unsqueeze(-1)
        time = time.transpose(1, 2).unsqueeze(-1)
        week = week.transpose(1, 2).unsqueeze(-1)
        graph_embedding = torch.cat((node, time, week), dim=1)
        values = torch.cat((values, node, time, week), dim=1)
        pooled = [values]
        first = self.first_node_projection(graph_embedding).permute(0, 2, 3, 1)
        second = self.second_node_projection(graph_embedding).permute(0, 2, 3, 1)
        first_prime = second_prime = None
        for conv, norm in zip(self.convs, self.norms):
            skip = values
            values, first_prime, second_prime = conv(values, first, second)
            if self.residual:
                values = values + skip
            if self.layer_norm:
                values = norm(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        pooled.append(values)
        prediction = self.regression(F.relu(torch.cat(pooled, dim=1)))
        prediction = prediction.squeeze(-1).unsqueeze(-1)
        return prediction, None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._forward(inputs)[0]
