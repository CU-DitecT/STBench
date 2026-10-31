"""DCRNN implementation for the unified traffic tensor contract."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def _random_walk(adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(adjacency.dtype).eps)
    return adjacency / degree[:, None]


def _scaled_laplacian(adjacency: torch.Tensor) -> torch.Tensor:
    adjacency = torch.maximum(adjacency, adjacency.T)
    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(adjacency.dtype).eps)
    inv_sqrt = degree.rsqrt()
    identity = torch.eye(
        adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device
    )
    laplacian = identity - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    lambda_max = torch.linalg.eigvalsh(laplacian).max().clamp_min(1e-6)
    return (2.0 / lambda_max) * laplacian - identity


def build_supports(adjacency: torch.Tensor, filter_type: str) -> torch.Tensor:
    """Build the graph filters used by the original DCRNN DCGRU cell."""
    adjacency = adjacency.to(dtype=torch.float32)
    if filter_type == "laplacian":
        supports = [_scaled_laplacian(adjacency)]
    elif filter_type == "random_walk":
        supports = [_random_walk(adjacency).T]
    elif filter_type == "dual_random_walk":
        supports = [
            _random_walk(adjacency).T,
            _random_walk(adjacency.T).T,
        ]
    else:
        raise ValueError(
            "filter_type must be 'laplacian', 'random_walk', or "
            f"'dual_random_walk', got {filter_type!r}"
        )
    return torch.stack(supports)


class DiffusionGraphLinear(nn.Module):
    """Chebyshev diffusion followed by a node-shared linear projection."""

    def __init__(
        self,
        input_dim: int,
        state_dim: int,
        output_dim: int,
        support_count: int,
        max_diffusion_step: int,
        bias_start: float,
    ):
        super().__init__()
        self.max_diffusion_step = max_diffusion_step
        feature_count = input_dim + state_dim
        matrix_count = support_count * max_diffusion_step + 1
        self.weight = nn.Parameter(
            torch.empty(feature_count * matrix_count, output_dim)
        )
        self.bias = nn.Parameter(torch.full((output_dim,), bias_start))
        nn.init.xavier_normal_(self.weight)

    def forward(
        self,
        inputs: torch.Tensor,
        state: torch.Tensor,
        supports: torch.Tensor,
    ) -> torch.Tensor:
        combined = torch.cat((inputs, state), dim=-1)
        terms = [combined]
        if self.max_diffusion_step:
            for support in supports:
                x0 = combined
                x1 = torch.einsum("nm,bmc->bnc", support, x0)
                terms.append(x1)
                for _ in range(2, self.max_diffusion_step + 1):
                    x2 = 2.0 * torch.einsum("nm,bmc->bnc", support, x1) - x0
                    terms.append(x2)
                    x0, x1 = x1, x2
        # Reference DCRNN order is [feature, diffusion matrix] at each node.
        diffusion = torch.stack(terms, dim=-1).flatten(start_dim=2)
        return diffusion @ self.weight + self.bias


class DCGRUCell(nn.Module):
    """GRU cell whose gates and candidate use graph diffusion convolution."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        supports: torch.Tensor,
        max_diffusion_step: int = 2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.register_buffer("supports", supports.clone())
        support_count = supports.shape[0]
        self.gates = DiffusionGraphLinear(
            input_dim,
            hidden_dim,
            2 * hidden_dim,
            support_count,
            max_diffusion_step,
            bias_start=1.0,
        )
        self.candidate = DiffusionGraphLinear(
            input_dim,
            hidden_dim,
            hidden_dim,
            support_count,
            max_diffusion_step,
            bias_start=0.0,
        )

    def forward(self, inputs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        reset, update = torch.sigmoid(
            self.gates(inputs, state, self.supports)
        ).chunk(2, dim=-1)
        candidate = torch.tanh(
            self.candidate(inputs, reset * state, self.supports)
        )
        return update * state + (1.0 - update) * candidate


class DCRNN(nn.Module):
    """Diffusion Convolutional Recurrent Neural Network.

    Inputs and outputs use the pipeline contract ``[B, T, N, C]``. During
    training, normalized future labels may be supplied for scheduled sampling.
    """

    uses_teacher_forcing = True

    def __init__(
        self,
        adjacency: torch.Tensor,
        num_nodes: int,
        horizon: int,
        input_dim: int = 1,
        output_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        max_diffusion_step: int = 2,
        filter_type: str = "dual_random_walk",
        cl_decay_steps: int = 2000,
        use_curriculum_learning: bool = True,
        **_: Any,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.num_nodes = num_nodes
        self.horizon = horizon
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cl_decay_steps = cl_decay_steps
        self.use_curriculum_learning = use_curriculum_learning
        self.batches_seen = 0

        supports = build_supports(adjacency, filter_type)
        self.encoder_cells = nn.ModuleList(
            [
                DCGRUCell(
                    input_dim if layer == 0 else hidden_dim,
                    hidden_dim,
                    supports,
                    max_diffusion_step,
                )
                for layer in range(num_layers)
            ]
        )
        self.decoder_cells = nn.ModuleList(
            [
                DCGRUCell(
                    output_dim if layer == 0 else hidden_dim,
                    hidden_dim,
                    supports,
                    max_diffusion_step,
                )
                for layer in range(num_layers)
            ]
        )
        self.projection = nn.Linear(hidden_dim, output_dim)

    def sampling_threshold(self, batches_seen: int) -> float:
        decay = float(self.cl_decay_steps)
        return decay / (decay + math.exp(batches_seen / decay))

    def _step(
        self,
        values: torch.Tensor,
        states: list[torch.Tensor],
        cells: nn.ModuleList,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        next_states = []
        output = values
        for cell, state in zip(cells, states):
            output = cell(output, state)
            next_states.append(output)
        return output, next_states

    def forward(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor | None = None,
        batches_seen: int | None = None,
    ) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"Expected [B,T,N,C] inputs, got {tuple(inputs.shape)}")
        batch, _, nodes, _ = inputs.shape
        if nodes != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {nodes}")
        if labels is not None and labels.shape[:3] != (
            batch,
            self.horizon,
            self.num_nodes,
        ):
            raise ValueError(
                "Labels must have shape [B,H,N,C], got "
                f"{tuple(labels.shape)}"
            )

        states = [
            inputs.new_zeros(batch, self.num_nodes, self.hidden_dim)
            for _ in range(self.num_layers)
        ]
        for step in range(inputs.shape[1]):
            _, states = self._step(inputs[:, step], states, self.encoder_cells)

        decoder_input = inputs.new_zeros(
            batch, self.num_nodes, self.output_dim
        )
        outputs = []
        current_batch = self.batches_seen if batches_seen is None else batches_seen
        for step in range(self.horizon):
            decoder_hidden, states = self._step(
                decoder_input, states, self.decoder_cells
            )
            decoder_output = self.projection(decoder_hidden)
            outputs.append(decoder_output)
            decoder_input = decoder_output
            if (
                self.training
                and labels is not None
                and self.use_curriculum_learning
                and torch.rand((), device=inputs.device)
                < self.sampling_threshold(current_batch)
            ):
                decoder_input = labels[:, step]

        if self.training and batches_seen is None:
            self.batches_seen += 1
        return torch.stack(outputs, dim=1)
