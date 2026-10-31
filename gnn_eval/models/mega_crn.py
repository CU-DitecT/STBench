from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveGraphConv(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, order: int):
        super().__init__()
        self.order = order
        self.weight = nn.Parameter(torch.empty(2 * order * input_dim, output_dim))
        self.bias = nn.Parameter(torch.empty(output_dim))
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(
        self, values: torch.Tensor, supports: list[torch.Tensor]
    ) -> torch.Tensor:
        graph_values = []
        for support in supports:
            polynomials = [
                torch.eye(
                    support.shape[0], dtype=support.dtype, device=support.device
                ),
                support,
            ]
            for _ in range(2, self.order):
                polynomials.append(
                    2.0 * support @ polynomials[-1] - polynomials[-2]
                )
            graph_values.extend(
                torch.einsum("nm,bmc->bnc", polynomial, values)
                for polynomial in polynomials[: self.order]
            )
        return torch.cat(graph_values, dim=-1) @ self.weight + self.bias


class MegaCRNCell(nn.Module):
    def __init__(self, nodes: int, input_dim: int, hidden_dim: int, order: int):
        super().__init__()
        self.nodes, self.hidden_dim = nodes, hidden_dim
        self.gate = AdaptiveGraphConv(
            input_dim + hidden_dim, 2 * hidden_dim, order
        )
        self.update = AdaptiveGraphConv(
            input_dim + hidden_dim, hidden_dim, order
        )

    def forward(
        self,
        values: torch.Tensor,
        state: torch.Tensor,
        supports: list[torch.Tensor],
    ) -> torch.Tensor:
        gates = torch.sigmoid(
            self.gate(torch.cat((values, state), dim=-1), supports)
        )
        update, reset = gates.split(self.hidden_dim, dim=-1)
        candidate = torch.tanh(
            self.update(
                torch.cat((values, update * state), dim=-1), supports
            )
        )
        return reset * state + (1.0 - reset) * candidate

    def initial_state(self, batch: int, reference: torch.Tensor) -> torch.Tensor:
        return reference.new_zeros(batch, self.nodes, self.hidden_dim)


class RecurrentEncoder(nn.Module):
    def __init__(
        self, nodes: int, input_dim: int, hidden_dim: int, order: int, layers: int
    ):
        super().__init__()
        self.cells = nn.ModuleList(
            MegaCRNCell(
                nodes,
                input_dim if index == 0 else hidden_dim,
                hidden_dim,
                order,
            )
            for index in range(layers)
        )

    def forward(
        self, values: torch.Tensor, supports: list[torch.Tensor]
    ) -> torch.Tensor:
        current = values
        for cell in self.cells:
            state = cell.initial_state(values.shape[0], values)
            outputs = []
            for timestep in range(values.shape[1]):
                state = cell(current[:, timestep], state, supports)
                outputs.append(state)
            current = torch.stack(outputs, dim=1)
        return current


class RecurrentDecoder(nn.Module):
    def __init__(
        self, nodes: int, input_dim: int, hidden_dim: int, order: int, layers: int
    ):
        super().__init__()
        self.cells = nn.ModuleList(
            MegaCRNCell(
                nodes,
                input_dim if index == 0 else hidden_dim,
                hidden_dim,
                order,
            )
            for index in range(layers)
        )

    def forward(
        self,
        values: torch.Tensor,
        states: list[torch.Tensor],
        supports: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        output_states = []
        current = values
        for cell, state in zip(self.cells, states):
            current = cell(current, state, supports)
            output_states.append(current)
        return current, output_states


class MegaCRN(nn.Module):
    """Faithful memory-augmented graph recurrent network."""

    uses_teacher_forcing = True

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        input_dim: int = 1,
        output_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 1,
        cheb_order: int = 3,
        memory_size: int = 20,
        memory_dim: int = 64,
        cl_decay_steps: int = 2000,
        use_curriculum_learning: bool = True,
        triplet_weight: float = 0.01,
        compact_weight: float = 0.01,
        **_: Any,
    ):
        super().__init__()
        self.nodes, self.horizon = num_nodes, horizon
        self.output_dim, self.num_layers = output_dim, num_layers
        self.cl_decay_steps = cl_decay_steps
        self.use_curriculum_learning = use_curriculum_learning
        self.triplet_weight, self.compact_weight = triplet_weight, compact_weight
        self.memory = nn.ParameterDict(
            {
                "Memory": nn.Parameter(torch.empty(memory_size, memory_dim)),
                "Wq": nn.Parameter(torch.empty(hidden_dim, memory_dim)),
                "We1": nn.Parameter(torch.empty(num_nodes, memory_size)),
                "We2": nn.Parameter(torch.empty(num_nodes, memory_size)),
            }
        )
        for parameter in self.memory.values():
            nn.init.xavier_normal_(parameter)
        self.encoder = RecurrentEncoder(
            num_nodes, input_dim, hidden_dim, cheb_order, num_layers
        )
        decoder_dim = hidden_dim + memory_dim
        # Present in the source implementation even though its output is unused.
        self.ymerge = nn.Linear(output_dim + 1, 1)
        self.decoder = RecurrentDecoder(
            num_nodes, output_dim, decoder_dim, cheb_order, num_layers
        )
        self.projection = nn.Linear(decoder_dim, output_dim)
        self.register_buffer("batches_seen", torch.tensor(0, dtype=torch.long))

    def _supports(self) -> list[torch.Tensor]:
        first = self.memory["We1"] @ self.memory["Memory"]
        second = self.memory["We2"] @ self.memory["Memory"]
        return [
            F.softmax(F.relu(first @ second.T), dim=-1),
            F.softmax(F.relu(second @ first.T), dim=-1),
        ]

    def _query_memory(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query = state @ self.memory["Wq"]
        attention = F.softmax(query @ self.memory["Memory"].T, dim=-1)
        value = attention @ self.memory["Memory"]
        indices = torch.topk(attention, k=2, dim=-1).indices
        positive = self.memory["Memory"][indices[..., 0]]
        negative = self.memory["Memory"][indices[..., 1]]
        return value, query, positive, negative

    def _sampling_threshold(self) -> float:
        seen = float(self.batches_seen)
        return self.cl_decay_steps / (
            self.cl_decay_steps + math.exp(seen / self.cl_decay_steps)
        )

    def _decode(
        self, inputs: torch.Tensor, labels: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        supports = self._supports()
        encoded = self.encoder(inputs, supports)[:, -1]
        attended, query, positive, negative = self._query_memory(encoded)
        state = torch.cat((encoded, attended), dim=-1)
        states = [state] * self.num_layers
        previous = inputs.new_zeros(
            inputs.shape[0], self.nodes, self.output_dim
        )
        outputs = []
        for timestep in range(self.horizon):
            decoded, states = self.decoder(previous, states, supports)
            previous = self.projection(decoded)
            outputs.append(previous)
            if (
                labels is not None
                and self.training
                and self.use_curriculum_learning
                and torch.rand(()) < self._sampling_threshold()
            ):
                previous = labels[:, timestep]
        return torch.stack(outputs, dim=1), query, positive, negative

    def forward(
        self, inputs: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._decode(inputs, labels)[0]

    def training_forward(
        self, inputs: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prediction, query, positive, negative = self._decode(inputs, labels)
        auxiliary = self.triplet_weight * F.triplet_margin_loss(
            query, positive.detach(), negative.detach(), margin=1.0
        )
        auxiliary = auxiliary + self.compact_weight * F.mse_loss(
            query, positive.detach()
        )
        self.batches_seen.add_(1)
        return prediction, auxiliary
