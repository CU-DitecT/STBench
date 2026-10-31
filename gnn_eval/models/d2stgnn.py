from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..data import row_normalize


class EstimationGate(nn.Module):
    def __init__(self, node_dim: int, time_dim: int):
        super().__init__()
        self.first = nn.Linear(2 * node_dim + 2 * time_dim, 64)
        self.second = nn.Linear(64, 1)

    def forward(
        self,
        node_up: torch.Tensor,
        node_down: torch.Tensor,
        time: torch.Tensor,
        week: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        batch, steps = time.shape[:2]
        features = torch.cat(
            (
                time,
                week,
                node_up.view(1, 1, *node_up.shape).expand(batch, steps, -1, -1),
                node_down.view(1, 1, *node_down.shape).expand(
                    batch, steps, -1, -1
                ),
            ),
            dim=-1,
        )
        gate = torch.sigmoid(self.second(F.relu(self.first(features))))
        return history * gate[:, -history.shape[1] :]


class ResidualDecomposition(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, values: torch.Tensor, explained: torch.Tensor) -> torch.Tensor:
        return self.norm(values - F.relu(explained))


def _ordered_static_graphs(
    graphs: list[torch.Tensor], spatial_order: int, temporal_kernel: int
) -> list[torch.Tensor]:
    outputs = []
    mask = 1.0 - torch.eye(
        graphs[0].shape[0], device=graphs[0].device, dtype=graphs[0].dtype
    )
    for graph in graphs:
        order = graph
        for _ in range(spatial_order):
            localized = (order * mask).unsqueeze(-2).expand(
                -1, temporal_kernel, -1
            )
            outputs.append(localized.reshape(graph.shape[0], -1))
            order = graph @ order
    return outputs


class LocalizedGraphConv(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        predefined: list[torch.Tensor],
        spatial_order: int,
        temporal_kernel: int,
        dropout: float,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.spatial_order, self.temporal_kernel = spatial_order, temporal_kernel
        self.register_buffer("predefined", torch.stack(predefined))
        # The reference configuration disables predefined graphs but enables two dynamic modalities
        # and one static adaptive graph.
        matrix_count = (len(predefined) * 1 + 1) * spatial_order + 1
        self.temporal = nn.Linear(
            temporal_kernel * hidden_dim,
            temporal_kernel * hidden_dim,
            bias=False,
        )
        self.graph = nn.Linear(hidden_dim * matrix_count, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        # Kept for state/parameter fidelity; the source block does not call it.
        self.batch_norm = nn.BatchNorm2d(hidden_dim)

    def forward(
        self,
        values: torch.Tensor,
        dynamic: list[torch.Tensor],
        static: list[torch.Tensor],
    ) -> torch.Tensor:
        windows = values.unfold(1, self.temporal_kernel, 1).permute(
            0, 1, 2, 4, 3
        )
        batch, steps, nodes, kernel, features = windows.shape
        windows = windows.reshape(batch, steps, nodes, kernel * features)
        windows = F.relu(self.temporal(windows)).view(
            batch, steps, nodes, kernel, features
        )
        self_values = windows.mean(dim=-2)
        neighbor_values = windows.transpose(-3, -2).reshape(
            batch, steps, kernel * nodes, features
        )
        supports = dynamic + _ordered_static_graphs(
            static, self.spatial_order, self.temporal_kernel
        )
        graph_values = [self_values]
        for support in supports:
            if support.ndim == 3:
                support = support.unsqueeze(1)
            graph_values.append(support @ neighbor_values)
        return self.dropout(self.graph(torch.cat(graph_values, dim=-1)))


class DiffusionForecast(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        forecast_dim: int,
        sequence_length: int,
        gap: int,
        temporal_kernel: int,
    ):
        super().__init__()
        self.steps = sequence_length // gap
        self.temporal_kernel = temporal_kernel
        self.projection = nn.Linear(hidden_dim, forecast_dim)

    def forward(
        self,
        history: torch.Tensor,
        hidden: torch.Tensor,
        conv: LocalizedGraphConv,
        dynamic: list[torch.Tensor],
        static: list[torch.Tensor],
    ) -> torch.Tensor:
        predictions = [hidden[:, -1:].contiguous()]
        for _ in range(self.steps - 1):
            recent = predictions[-self.temporal_kernel :]
            if len(recent) < self.temporal_kernel:
                prefix = history[:, -(self.temporal_kernel - len(recent)) :]
                window = torch.cat([prefix] + recent, dim=1)
            else:
                window = torch.cat(recent, dim=1)
            predictions.append(conv(window, dynamic, static))
        return self.projection(torch.cat(predictions, dim=1))


class DiffusionBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        predefined: list[torch.Tensor],
        spatial_order: int,
        temporal_kernel: int,
        sequence_length: int,
        gap: int,
        dropout: float,
    ):
        super().__init__()
        self.localized = LocalizedGraphConv(
            hidden_dim,
            predefined,
            spatial_order,
            temporal_kernel,
            dropout,
        )
        self.forecast = DiffusionForecast(
            hidden_dim, 256, sequence_length, gap, temporal_kernel
        )
        self.backcast = nn.Linear(hidden_dim, hidden_dim)
        self.residual = ResidualDecomposition(hidden_dim)

    def forward(
        self,
        history: torch.Tensor,
        gated: torch.Tensor,
        dynamic: list[torch.Tensor],
        static: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.localized(gated, dynamic, static)
        forecast = self.forecast(
            gated, hidden, self.localized, dynamic, static
        )
        explained = self.backcast(hidden)
        history = history[:, -explained.shape[1] :]
        return self.residual(history, explained), forecast


class InherentBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        sequence_length: int,
        gap: int,
        dropout: float,
    ):
        super().__init__()
        self.steps = sequence_length // gap
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.rnn_dropout = nn.Dropout(dropout)
        self.attention = nn.MultiheadAttention(
            hidden_dim, 4, dropout=dropout
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.forecast = nn.Linear(hidden_dim, 256)
        self.backcast = nn.Linear(hidden_dim, hidden_dim)
        self.residual = ResidualDecomposition(hidden_dim)
        position = torch.arange(5000).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, hidden_dim, 2)
            * (-math.log(10000.0) / hidden_dim)
        )
        encoding = torch.zeros(5000, 1, hidden_dim)
        encoding[:, 0, 0::2] = torch.sin(position * divisor)
        encoding[:, 0, 1::2] = torch.cos(position * divisor)
        self.register_buffer("position", encoding)
        self.position_dropout = nn.Dropout(dropout)

    def _encode(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, nodes, hidden = values.shape
        sequence = values.transpose(1, 2).reshape(batch * nodes, steps, hidden)
        state = torch.zeros_like(sequence[:, 0])
        outputs = []
        for timestep in range(steps):
            state = self.gru(sequence[:, timestep], state)
            outputs.append(state)
        recurrent = self.rnn_dropout(torch.stack(outputs))
        recurrent = self.position_dropout(
            recurrent + self.position[: recurrent.shape[0]]
        )
        attended = self.attention_dropout(
            self.attention(recurrent, recurrent, recurrent)[0]
        )
        return recurrent, attended

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, nodes, hidden = values.shape
        recurrent, attended = self._encode(values)
        predictions = [attended[-1:].contiguous()]
        history = recurrent
        for _ in range(self.steps - 1):
            new_state = self.gru(predictions[-1][0], history[-1]).unsqueeze(0)
            history = torch.cat((history, new_state), dim=0)
            positioned = self.position_dropout(
                history + self.position[: history.shape[0]]
            )
            predictions.append(
                self.attention_dropout(
                    self.attention(new_state, positioned, positioned)[0]
                )
            )
        forecast = torch.cat(predictions).reshape(
            self.steps, batch, nodes, hidden
        ).transpose(0, 1)
        forecast = self.forecast(forecast)
        explained = self.backcast(
            attended.reshape(steps, batch, nodes, hidden).transpose(0, 1)
        )
        return self.residual(values, explained), forecast


class DynamicGraph(nn.Module):
    def __init__(
        self,
        nodes: int,
        sequence_length: int,
        hidden_dim: int,
        node_dim: int,
        time_dim: int,
        spatial_order: int,
        temporal_kernel: int,
        predefined: list[torch.Tensor],
        dropout: float,
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dim, self.spatial_order = hidden_dim, spatial_order
        self.temporal_kernel = temporal_kernel
        self.register_buffer("predefined", torch.stack(predefined))
        self.time_projection = nn.Linear(time_dim, hidden_dim)
        self.series_1 = nn.Linear(sequence_length, hidden_dim * 2)
        self.series_2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.batch_norm = nn.BatchNorm1d(hidden_dim * 2)
        total_dim = hidden_dim + node_dim + 2 * time_dim
        self.query = nn.Linear(total_dim, hidden_dim, bias=False)
        self.key = nn.Linear(total_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        history: torch.Tensor,
        node_down: torch.Tensor,
        node_up: torch.Tensor,
        time: torch.Tensor,
        week: torch.Tensor,
    ) -> list[torch.Tensor]:
        batch, _, nodes, _ = history.shape
        series = history[..., 0].transpose(1, 2).reshape(
            batch * nodes, self.sequence_length
        )
        series = self.series_2(
            self.dropout(self.batch_norm(F.relu(self.series_1(series))))
        ).view(batch, nodes, -1)
        time, week = time[:, -1], week[:, -1]
        embeddings = (
            node_down.unsqueeze(0).expand(batch, -1, -1),
            node_up.unsqueeze(0).expand(batch, -1, -1),
        )
        graphs = []
        for embedding in embeddings:
            features = torch.cat((series, time, week, embedding), dim=-1)
            query, key = self.query(features), self.key(features)
            graphs.append(
                F.softmax(query @ key.transpose(-1, -2) / math.sqrt(self.hidden_dim), dim=-1)
            )
        localized = []
        mask = 1.0 - torch.eye(nodes, device=history.device)
        for index, graph in enumerate(graphs):
            graph = graph * (self.predefined[index] + 1e-7)
            graph = graph / graph.sum(dim=2, keepdim=True)
            order = graph
            for _ in range(self.spatial_order):
                local = (order * mask).unsqueeze(-2).expand(
                    -1, -1, self.temporal_kernel, -1
                )
                localized.append(local.reshape(batch, nodes, -1))
                order = order @ graph
        return localized


class DecoupleLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        node_dim: int,
        time_dim: int,
        predefined: list[torch.Tensor],
        spatial_order: int,
        temporal_kernel: int,
        sequence_length: int,
        gap: int,
        dropout: float,
    ):
        super().__init__()
        self.gate = EstimationGate(node_dim, time_dim)
        self.diffusion = DiffusionBlock(
            hidden_dim,
            predefined,
            spatial_order,
            temporal_kernel,
            sequence_length,
            gap,
            dropout,
        )
        self.inherent = InherentBlock(
            hidden_dim, sequence_length, gap, dropout
        )

    def forward(
        self,
        history: torch.Tensor,
        dynamic: list[torch.Tensor],
        static: list[torch.Tensor],
        node_up: torch.Tensor,
        node_down: torch.Tensor,
        time: torch.Tensor,
        week: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gated = self.gate(node_up, node_down, time, week, history)
        residual, diffusion = self.diffusion(
            history, gated, dynamic, static
        )
        residual, inherent = self.inherent(residual)
        return residual, diffusion, inherent


class D2STGNN(nn.Module):
    """Faithful three-stage decoupled dynamic STGNN."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        input_dim: int = 1,
        hidden_dim: int = 32,
        node_dim: int = 12,
        time_dim: int = 12,
        sequence_length: int = 12,
        temporal_kernel: int = 3,
        spatial_order: int = 2,
        gap: int = 3,
        layers: int = 3,
        time_of_day_size: int = 17280,
        dropout: float = 0.1,
        **_: Any,
    ):
        super().__init__()
        self.horizon, self.sequence_length = horizon, sequence_length
        self.time_of_day_size = time_of_day_size
        forward = row_normalize(adjacency)
        reverse = row_normalize(adjacency.T)
        predefined = [forward, reverse]
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.time_embedding = nn.Parameter(
            torch.empty(time_of_day_size, time_dim)
        )
        self.week_embedding = nn.Parameter(torch.empty(7, time_dim))
        self.node_up = nn.Parameter(torch.empty(num_nodes, node_dim))
        self.node_down = nn.Parameter(torch.empty(num_nodes, node_dim))
        nn.init.xavier_uniform_(self.time_embedding)
        nn.init.xavier_uniform_(self.week_embedding)
        nn.init.xavier_uniform_(self.node_up)
        nn.init.xavier_uniform_(self.node_down)
        self.dynamic_graph = DynamicGraph(
            num_nodes,
            sequence_length,
            hidden_dim,
            node_dim,
            time_dim,
            spatial_order,
            temporal_kernel,
            predefined,
            dropout,
        )
        self.layers = nn.ModuleList(
            DecoupleLayer(
                hidden_dim,
                node_dim,
                time_dim,
                predefined,
                spatial_order,
                temporal_kernel,
                sequence_length,
                gap,
                dropout,
            )
            for _ in range(layers)
        )
        self.output_1 = nn.Linear(256, 512)
        self.output_2 = nn.Linear(512, gap)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[1] < self.sequence_length:
            inputs = F.pad(
                inputs,
                (0, 0, 0, 0, self.sequence_length - inputs.shape[1], 0),
            )
        elif inputs.shape[1] > self.sequence_length:
            inputs = inputs[:, -self.sequence_length :]
        if inputs.shape[-1] >= 3:
            time_index = (
                inputs[..., 1] * self.time_of_day_size
            ).long().clamp(0, self.time_of_day_size - 1)
            week_index = inputs[..., 2].long().clamp(0, 6)
            time = self.time_embedding[time_index]
            week = self.week_embedding[week_index]
            traffic = inputs[..., :1]
        else:
            positions = torch.arange(
                self.sequence_length, device=inputs.device
            )
            time_index = positions % self.time_of_day_size
            week_index = (positions // self.time_of_day_size) % 7
            time = self.time_embedding[time_index].view(
                1, self.sequence_length, 1, -1
            ).expand(inputs.shape[0], -1, inputs.shape[2], -1)
            week = self.week_embedding[week_index].view(
                1, self.sequence_length, 1, -1
            ).expand_as(time)
            traffic = inputs
        dynamic = self.dynamic_graph(
            traffic, self.node_down, self.node_up, time, week
        )
        static = [
            F.softmax(F.relu(self.node_up @ self.node_down.T), dim=1)
        ]
        residual = self.embedding(traffic)
        diffusions, inherents = [], []
        for layer in self.layers:
            residual, diffusion, inherent = layer(
                residual,
                dynamic,
                static,
                self.node_up,
                self.node_down,
                time,
                week,
            )
            diffusions.append(diffusion)
            inherents.append(inherent)
        forecast = sum(diffusions) + sum(inherents)
        forecast = self.output_2(F.relu(self.output_1(F.relu(forecast))))
        forecast = forecast.transpose(1, 2).contiguous().view(
            inputs.shape[0], inputs.shape[2], -1
        )
        return forecast[:, :, : self.horizon].permute(0, 2, 1).unsqueeze(-1)
