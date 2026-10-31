from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _chebyshev_supports(adjacency: torch.Tensor, order: int) -> list[torch.Tensor]:
    """Reproduce the ASTGCN reference implementation's scaled-Laplacian construction.

    The original code uses elementwise multiplication in the recurrence.  That
    is unusual for Chebyshev polynomials, but is intentionally retained here
    because this package targets experiment fidelity.
    """
    adjacency = adjacency.float()
    laplacian = torch.diag(adjacency.sum(1)) - adjacency
    eigenvalues = torch.linalg.eigvals(laplacian)
    largest = eigenvalues.real.max().clamp_min(torch.finfo(adjacency.dtype).eps)
    scaled = 2.0 * laplacian / largest - torch.eye(
        adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device
    )
    supports = [
        torch.eye(
            adjacency.shape[0],
            dtype=adjacency.dtype,
            device=adjacency.device,
        )
    ]
    if order > 1:
        supports.append(scaled)
    for index in range(2, order):
        supports.append(2.0 * scaled * supports[index - 1] - supports[index - 2])
    return supports


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, nodes: int, timesteps: int):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(timesteps))
        self.W2 = nn.Parameter(torch.empty(channels, timesteps))
        self.W3 = nn.Parameter(torch.empty(channels))
        self.bs = nn.Parameter(torch.empty(1, nodes, nodes))
        self.Vs = nn.Parameter(torch.empty(nodes, nodes))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        lhs = torch.matmul(torch.matmul(values, self.W1), self.W2)
        rhs = torch.matmul(self.W3, values).transpose(-1, -2)
        scores = torch.matmul(self.Vs, torch.sigmoid(torch.matmul(lhs, rhs) + self.bs))
        return F.softmax(scores, dim=1)


class TemporalAttention(nn.Module):
    def __init__(self, channels: int, nodes: int, timesteps: int):
        super().__init__()
        self.U1 = nn.Parameter(torch.empty(nodes))
        self.U2 = nn.Parameter(torch.empty(channels, nodes))
        self.U3 = nn.Parameter(torch.empty(channels))
        self.be = nn.Parameter(torch.empty(1, timesteps, timesteps))
        self.Ve = nn.Parameter(torch.empty(timesteps, timesteps))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        lhs = torch.matmul(
            torch.matmul(values.permute(0, 3, 2, 1), self.U1), self.U2
        )
        rhs = torch.matmul(self.U3, values)
        scores = torch.matmul(self.Ve, torch.sigmoid(torch.matmul(lhs, rhs) + self.be))
        return F.softmax(scores, dim=1)


class AttentionChebConv(nn.Module):
    def __init__(
        self,
        supports: list[torch.Tensor],
        input_channels: int,
        output_channels: int,
    ):
        super().__init__()
        self.register_buffer("supports", torch.stack(supports))
        self.weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(input_channels, output_channels))
                for _ in supports
            ]
        )
        self.output_channels = output_channels

    def forward(
        self, values: torch.Tensor, spatial_attention: torch.Tensor
    ) -> torch.Tensor:
        outputs = []
        for timestep in range(values.shape[-1]):
            signal = values[..., timestep]
            output = signal.new_zeros(
                signal.shape[0], signal.shape[1], self.output_channels
            )
            for support, weight in zip(self.supports, self.weights):
                attended = support * spatial_attention
                output = output + attended.permute(0, 2, 1).matmul(signal).matmul(
                    weight
                )
            outputs.append(output.unsqueeze(-1))
        return F.relu(torch.cat(outputs, dim=-1))


class ASTGCNBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        cheb_channels: int,
        time_channels: int,
        time_stride: int,
        supports: list[torch.Tensor],
        nodes: int,
        timesteps: int,
    ):
        super().__init__()
        self.temporal_attention = TemporalAttention(input_channels, nodes, timesteps)
        self.spatial_attention = SpatialAttention(input_channels, nodes, timesteps)
        self.cheb_conv = AttentionChebConv(
            supports, input_channels, cheb_channels
        )
        self.time_conv = nn.Conv2d(
            cheb_channels,
            time_channels,
            kernel_size=(1, 3),
            stride=(1, time_stride),
            padding=(0, 1),
        )
        self.residual_conv = nn.Conv2d(
            input_channels,
            time_channels,
            kernel_size=(1, 1),
            stride=(1, time_stride),
        )
        self.norm = nn.LayerNorm(time_channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, nodes, channels, timesteps = values.shape
        temporal = self.temporal_attention(values)
        temporal_values = torch.matmul(
            values.reshape(batch, -1, timesteps), temporal
        ).reshape(batch, nodes, channels, timesteps)
        spatial = self.spatial_attention(temporal_values)
        graph = self.cheb_conv(values, spatial)
        temporal_output = self.time_conv(graph.permute(0, 2, 1, 3))
        residual = self.residual_conv(values.permute(0, 2, 1, 3))
        return self.norm(
            F.relu(residual + temporal_output).permute(0, 3, 2, 1)
        ).permute(0, 2, 3, 1)


class ASTGCN(nn.Module):
    """PyTorch port of the ASTGCN reference implementation."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        history: int = 5,
        input_dim: int = 1,
        blocks: int = 2,
        cheb_order: int = 3,
        cheb_channels: int = 64,
        time_channels: int = 64,
        time_stride: int = 2,
        **_: Any,
    ):
        super().__init__()
        reduced_history = (history + time_stride - 1) // time_stride
        supports = _chebyshev_supports(adjacency, cheb_order)
        self.blocks = nn.ModuleList(
            [
                ASTGCNBlock(
                    input_dim,
                    cheb_channels,
                    time_channels,
                    time_stride,
                    supports,
                    num_nodes,
                    history,
                )
            ]
        )
        self.blocks.extend(
            ASTGCNBlock(
                time_channels,
                cheb_channels,
                time_channels,
                1,
                supports,
                num_nodes,
                reduced_history,
            )
            for _ in range(blocks - 1)
        )
        self.final_conv = nn.Conv2d(
            reduced_history,
            horizon,
            kernel_size=(1, time_channels),
        )
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Shared contract is B,T,N,F; the reference implementation uses B,N,F,T.
        values = inputs.permute(0, 2, 3, 1)
        for block in self.blocks:
            values = block(values)
        prediction = self.final_conv(values.permute(0, 3, 1, 2))
        prediction = prediction[..., -1].permute(0, 2, 1)
        return prediction.permute(0, 2, 1).unsqueeze(-1)
