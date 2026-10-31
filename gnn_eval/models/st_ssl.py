from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init


def global_similarity(values: torch.Tensor) -> torch.Tensor:
    if values.ndim == 3:
        norm = torch.norm(values, p=2, dim=(0, 2)).reciprocal()
        similarity = torch.einsum("bnc,bmc->nm", values, values)
    else:
        norm = torch.norm(values, p=2, dim=(0, 1, 3)).reciprocal()
        similarity = torch.einsum("btnc,btmc->nm", values, values)
    return similarity * torch.einsum("i,j->ij", norm, norm)


class Align(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.input_channels, self.output_channels = input_channels, output_channels
        if input_channels > output_channels:
            self.projection = nn.Conv2d(input_channels, output_channels, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.input_channels > self.output_channels:
            return self.projection(values)
        if self.input_channels < self.output_channels:
            return F.pad(
                values,
                (0, 0, 0, 0, 0, self.output_channels - self.input_channels),
            )
        return values


class TemporalConv(nn.Module):
    def __init__(
        self, kernel: int, input_channels: int, output_channels: int, act="relu"
    ):
        super().__init__()
        self.kernel, self.output_channels, self.act = kernel, output_channels, act
        self.align = Align(input_channels, output_channels)
        multiplier = 2 if act == "GLU" else 1
        self.conv = nn.Conv2d(
            input_channels, multiplier * output_channels, (kernel, 1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.align(values)[:, :, self.kernel - 1 :, :]
        convolved = self.conv(values)
        if self.act == "GLU":
            return (
                convolved[:, : self.output_channels] + residual
            ) * torch.sigmoid(convolved[:, self.output_channels :])
        if self.act == "sigmoid":
            return torch.sigmoid(convolved + residual)
        return F.relu(convolved + residual)


class SpatialConv(nn.Module):
    def __init__(self, order: int, input_channels: int, output_channels: int):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(input_channels, output_channels, order)
        )
        self.bias = nn.Parameter(torch.empty(1, output_channels, 1, 1))
        self.align = Align(input_channels, output_channels)
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        init.uniform_(self.bias, -bound, bound)

    def forward(
        self, values: torch.Tensor, supports: torch.Tensor
    ) -> torch.Tensor:
        graph = torch.einsum("knm,bitm->bitkn", supports, values)
        graph = torch.einsum("iok,bitkn->botn", self.weight, graph) + self.bias
        return F.relu(graph + self.align(values))


class FullyConnected(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.linear = nn.Conv2d(input_channels, output_channels, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.linear(values)


class Pooler(nn.Module):
    def __init__(self, queries: int, dimension: int):
        super().__init__()
        self.queries = queries
        self.attention = FullyConnected(dimension, queries)
        self.align = Align(dimension, dimension)
        self.aggregate = nn.AvgPool2d((queries, 1), stride=1)

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = self.align(values)[:, :, -self.queries :, :]
        attention = F.softmax(self.attention(values), dim=2)
        values = torch.einsum("nclv,nqlv->ncqv", values, attention)
        aggregate = self.aggregate(values).squeeze(2).permute(0, 2, 1)
        temporal = self.aggregate(attention.permute(2, 0, 1, 3)).squeeze(2)
        temporal = F.softmax(temporal, dim=2)
        return F.relu(values + residual), aggregate.detach(), temporal.detach()


class STEncoder(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, input_length: int, nodes: int, dropout: float
    ):
        super().__init__()
        self.order = 3
        # The reference implementation has two fixed blocks: [in,D/2,D], [D,D/2,D].
        self.temporal_11 = TemporalConv(3, input_dim, hidden_dim // 2, "GLU")
        self.pooler = Pooler(input_length - 2, hidden_dim // 2)
        self.spatial_12 = SpatialConv(3, hidden_dim // 2, hidden_dim // 2)
        self.temporal_13 = TemporalConv(3, hidden_dim // 2, hidden_dim)
        self.norm_1 = nn.LayerNorm([nodes, hidden_dim])
        self.dropout_1 = nn.Dropout(dropout)
        self.temporal_21 = TemporalConv(3, hidden_dim, hidden_dim // 2, "GLU")
        self.spatial_22 = SpatialConv(3, hidden_dim // 2, hidden_dim // 2)
        self.temporal_23 = TemporalConv(3, hidden_dim // 2, hidden_dim)
        self.norm_2 = nn.LayerNorm([nodes, hidden_dim])
        self.dropout_2 = nn.Dropout(dropout)
        self.output = TemporalConv(input_length - 8, hidden_dim, hidden_dim, "GLU")
        self.norm_3 = nn.LayerNorm([nodes, hidden_dim])
        self.dropout_3 = nn.Dropout(dropout)
        self.receptive_field = input_length + 2
        self.spatial_similarity: torch.Tensor | None = None
        self.temporal_similarity: torch.Tensor | None = None

    def _supports(self, adjacency: torch.Tensor) -> torch.Tensor:
        identity = torch.eye(
            adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device
        )
        graph = adjacency + identity
        degree = torch.diag(graph.sum(-1).pow(-0.5))
        laplacian = identity - degree @ graph @ degree
        return torch.stack(
            (
                identity,
                laplacian,
                2 * laplacian @ laplacian - identity,
            )
        )

    def forward(
        self, inputs: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        supports = self._supports(adjacency)
        if inputs.shape[1] < self.receptive_field:
            inputs = F.pad(
                inputs, (0, 0, 0, 0, self.receptive_field - inputs.shape[1], 0)
            )
        values = inputs.permute(0, 3, 1, 2)
        values = self.temporal_11(values)
        values, aggregate, temporal = self.pooler(values)
        self.spatial_similarity = global_similarity(aggregate)
        self.temporal_similarity = temporal
        values = self.temporal_13(self.spatial_12(values, supports))
        values = self.dropout_1(
            self.norm_1(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        )
        values = self.temporal_21(values)
        values = self.temporal_23(self.spatial_22(values, supports))
        values = self.dropout_2(
            self.norm_2(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        )
        values = self.output(values)
        return self.dropout_3(self.norm_3(values.permute(0, 2, 3, 1)))


class Predictor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.first = FullyConnected(input_dim, input_dim // 2)
        self.second = FullyConnected(input_dim // 2, output_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = torch.tanh(self.first(values.permute(0, 3, 1, 2)))
        return self.second(values).permute(0, 2, 3, 1)


@torch.no_grad()
def sinkhorn(values: torch.Tensor, epsilon=0.05, iterations=3) -> torch.Tensor:
    assignments = torch.exp(values / epsilon).T
    batch, prototypes = assignments.shape[1], assignments.shape[0]
    assignments /= assignments.sum()
    for _ in range(iterations):
        assignments /= assignments.sum(dim=1, keepdim=True)
        assignments /= prototypes
        assignments /= assignments.sum(dim=0, keepdim=True)
        assignments /= batch
    return (assignments * batch).T


class SpatialHeterogeneity(nn.Module):
    def __init__(self, dimension: int, prototypes: int, temperature: float):
        super().__init__()
        self.dimension, self.temperature = dimension, temperature
        self.prototypes = nn.Linear(dimension, prototypes, bias=False)
        nn.init.xavier_uniform_(self.prototypes.weight)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.prototypes.weight.copy_(
                F.normalize(self.prototypes.weight.data, dim=1)
            )
        first = self.prototypes(
            F.normalize(first.reshape(-1, self.dimension), dim=1)
        )
        second = self.prototypes(
            F.normalize(second.reshape(-1, self.dimension), dim=1)
        )
        q1, q2 = sinkhorn(first.detach()), sinkhorn(second.detach())
        loss1 = -(q1 * F.log_softmax(second / self.temperature, dim=1)).sum(1)
        loss2 = -(q2 * F.log_softmax(first / self.temperature, dim=1)).sum(1)
        return loss1.mean() + loss2.mean()


class TemporalHeterogeneity(nn.Module):
    def __init__(self, dimension: int, nodes: int):
        super().__init__()
        self.first = nn.Parameter(torch.empty(nodes, dimension))
        self.second = nn.Parameter(torch.empty(nodes, dimension))
        self.discriminator = nn.Bilinear(dimension, dimension, 1)
        nn.init.kaiming_uniform_(self.first, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.second, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.discriminator.weight)
        nn.init.zeros_(self.discriminator.bias)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        hidden = (first * self.first + second * self.second).squeeze(1)
        summary = torch.sigmoid(hidden.mean(dim=1)).unsqueeze(1).expand_as(hidden)
        shuffled = hidden[torch.randperm(hidden.shape[0], device=hidden.device)]
        real = self.discriminator(hidden, summary).squeeze(-1)
        fake = self.discriminator(shuffled, summary).squeeze(-1)
        logits = torch.cat((real, fake), dim=1)
        labels = torch.cat((torch.ones_like(real), torch.zeros_like(fake)), dim=1)
        return F.binary_cross_entropy_with_logits(logits, labels)


class STSSL(nn.Module):
    """Faithful ST-SSL encoder and both self-supervised objectives."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        history: int = 5,
        input_dim: int = 1,
        hidden_dim: int = 64,
        output_dim: int = 1,
        dropout: float = 0.1,
        prototypes: int = 4,
        temperature: float = 0.5,
        augmentation_percent: float = 0.1,
        temporal_weight: float = 1.0,
        spatial_weight: float = 1.0,
        **_: Any,
    ):
        super().__init__()
        # Two Kt=3 blocks require at least nine configured positions.
        encoder_length = max(9, history)
        self.horizon, self.augmentation_percent = horizon, augmentation_percent
        self.temporal_weight, self.spatial_weight = temporal_weight, spatial_weight
        self.register_buffer("adjacency", adjacency)
        self.encoder = STEncoder(
            input_dim, hidden_dim, encoder_length, num_nodes, dropout
        )
        self.predictor = Predictor(hidden_dim, output_dim)
        self.temporal = TemporalHeterogeneity(hidden_dim, num_nodes)
        self.spatial = SpatialHeterogeneity(
            hidden_dim, prototypes, temperature
        )

    def _represent(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs, self.adjacency)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        one_step = self.predictor(self._represent(inputs))
        return one_step.expand(-1, self.horizon, -1, -1)

    def training_forward(
        self, inputs: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first = self._represent(inputs)
        # The reference implementation masks low-temporal-attention traffic entries. Sampling with
        # its detached probabilities keeps augmentation out of autograd.
        second_view = inputs.clone()
        count = int(second_view.shape[0] * second_view.shape[1] * second_view.shape[2] * self.augmentation_percent)
        if count > 0:
            flat = second_view[..., 0].reshape(-1)
            indices = torch.randperm(flat.numel(), device=flat.device)[:count]
            flat[indices] = 0
        second = self._represent(second_view)
        auxiliary = self.temporal_weight * self.temporal(first, second)
        auxiliary = auxiliary + self.spatial_weight * self.spatial(first, second)
        prediction = self.predictor(first).expand(-1, self.horizon, -1, -1)
        return prediction, auxiliary
