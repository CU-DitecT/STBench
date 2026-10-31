from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveVertexGraphConv(nn.Module):
    """Node-adaptive Chebyshev graph convolution used by AGCRN."""

    def __init__(self, input_dim: int, output_dim: int, order: int, embed_dim: int):
        super().__init__()
        self.order = order
        self.weights = nn.Parameter(
            torch.empty(embed_dim, order, input_dim, output_dim)
        )
        self.bias = nn.Parameter(torch.empty(embed_dim, output_dim))
        nn.init.xavier_uniform_(self.weights)
        nn.init.zeros_(self.bias)

    def forward(
        self, inputs: torch.Tensor, embeddings: torch.Tensor
    ) -> torch.Tensor:
        node_count = embeddings.shape[0]
        adaptive = F.softmax(F.relu(embeddings @ embeddings.T), dim=1)
        supports = [torch.eye(node_count, device=inputs.device), adaptive]
        for _ in range(2, self.order):
            supports.append(2 * adaptive @ supports[-1] - supports[-2])
        supports_tensor = torch.stack(supports[: self.order])
        weights = torch.einsum("nd,dkio->nkio", embeddings, self.weights)
        bias = embeddings @ self.bias
        graph_inputs = torch.einsum("knm,bmc->bknc", supports_tensor, inputs)
        graph_inputs = graph_inputs.permute(0, 2, 1, 3)
        return torch.einsum("bnki,nkio->bno", graph_inputs, weights) + bias


class AGCRNCell(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, order: int, embed_dim: int
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate = AdaptiveVertexGraphConv(
            input_dim + hidden_dim, 2 * hidden_dim, order, embed_dim
        )
        self.update = AdaptiveVertexGraphConv(
            input_dim + hidden_dim, hidden_dim, order, embed_dim
        )

    def forward(
        self, inputs: torch.Tensor, state: torch.Tensor, embeddings: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat((inputs, state), dim=-1)
        reset, update = torch.sigmoid(self.gate(combined, embeddings)).chunk(2, dim=-1)
        candidate = torch.tanh(
            self.update(torch.cat((inputs, reset * state), dim=-1), embeddings)
        )
        return update * state + (1.0 - update) * candidate


class AGCRN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        input_dim: int = 1,
        output_dim: int = 1,
        hidden_dim: int = 64,
        embed_dim: int = 10,
        num_layers: int = 2,
        cheb_order: int = 2,
        **_: Any,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.embeddings = nn.Parameter(torch.empty(num_nodes, embed_dim))
        nn.init.xavier_uniform_(self.embeddings)
        self.cells = nn.ModuleList(
            [
                AGCRNCell(
                    input_dim if index == 0 else hidden_dim,
                    hidden_dim,
                    cheb_order,
                    embed_dim,
                )
                for index in range(num_layers)
            ]
        )
        self.projection = nn.Linear(hidden_dim, horizon * output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, steps, nodes, _ = inputs.shape
        if nodes != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {nodes}")
        layer_input = inputs
        for cell in self.cells:
            state = inputs.new_zeros(batch, nodes, self.hidden_dim)
            outputs = []
            for step in range(steps):
                state = cell(layer_input[:, step], state, self.embeddings)
                outputs.append(state)
            layer_input = torch.stack(outputs, dim=1)
        prediction = self.projection(layer_input[:, -1])
        return prediction.view(batch, nodes, self.horizon, self.output_dim).permute(
            0, 2, 1, 3
        )
