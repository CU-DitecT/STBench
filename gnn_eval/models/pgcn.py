from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from .graph_wavenet import GraphWaveNet


class PGCN(GraphWaveNet):
    """Faithful PGCN: Graph WaveNet with input-conditioned graph support."""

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
        adaptive_window: int = 5,
        **_: Any,
    ):
        super().__init__(
            num_nodes=num_nodes,
            horizon=horizon,
            adjacency=adjacency,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            blocks=blocks,
            layers=layers,
            graph_order=graph_order,
            adaptive_adjacency=True,
        )
        # PGCN replaces Graph WaveNet's two static node-embedding matrices with
        # this temporal projection. For a five-step input it is 5x5.
        del self.node_source
        del self.node_target
        self.adaptive_window = adaptive_window
        self.adpvec = torch.nn.Parameter(
            torch.randn(adaptive_window, adaptive_window)
        )

    def _input_conditioned_support(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs[:, 0, :, -self.adaptive_window :]
        minimum = values.min(dim=-1, keepdim=True).values
        span = values.max(dim=-1, keepdim=True).values - minimum
        values = (values - minimum) / span
        values = torch.nan_to_num(values, nan=0.5)
        values = values / torch.sqrt((values**2).sum(dim=-1, keepdim=True))
        projected = torch.einsum("bnt,tc->bnc", values, self.adpvec)
        adaptive = torch.bmm(projected, values.transpose(1, 2))
        return F.softmax(F.relu(adaptive), dim=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = inputs.permute(0, 3, 2, 1)
        raw_values = values
        if values.shape[-1] < self.receptive_field:
            values = F.pad(values, (self.receptive_field - values.shape[-1], 0))
        values = self.start(values)
        supports = [
            self.forward_adjacency,
            self.reverse_adjacency,
            self._input_conditioned_support(raw_values),
        ]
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
