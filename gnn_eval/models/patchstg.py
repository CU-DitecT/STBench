from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class Attention(nn.Module):
    """Multi-head self-attention as in timm's VisionTransformer, as used by the
    PatchSTG reference implementation."""

    def __init__(self, dimension: int, heads: int = 1, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dimension // heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dimension, 3 * dimension, bias=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(dimension, dimension)
        self.projection_dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, length, dimension = values.shape
        qkv = self.qkv(values).reshape(
            batch, length, 3, self.heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = self.attention_dropout(
            (query @ key.transpose(-2, -1) * self.scale).softmax(dim=-1)
        )
        output = (attention @ value).transpose(1, 2).reshape(
            batch, length, dimension
        )
        return self.projection_dropout(self.projection(output))


class MLP(nn.Module):
    def __init__(self, dimension: int, dropout: float = 0.1):
        super().__init__()
        self.first = nn.Linear(dimension, dimension)
        self.activation = nn.GELU()
        self.first_dropout = nn.Dropout(dropout)
        self.second = nn.Linear(dimension, dimension)
        self.second_dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.first_dropout(self.activation(self.first(values)))
        return self.second_dropout(self.second(values))


class WindowAttentionBlock(nn.Module):
    def __init__(
        self, dimension: int, patch_count: int, patch_size: int
    ):
        super().__init__()
        self.patch_count, self.patch_size = patch_count, patch_size
        self.node_norm_1 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.node_attention = Attention(dimension)
        self.node_norm_2 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.node_mlp = MLP(dimension)
        self.spatial_norm_1 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.spatial_attention = Attention(dimension)
        self.spatial_norm_2 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.spatial_mlp = MLP(dimension)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, timesteps, nodes, dimension = values.shape
        if self.patch_count * self.patch_size != nodes:
            raise ValueError(
                "PatchSTG patch_count * patch_size must equal num_nodes"
            )
        values = values.reshape(
            batch,
            timesteps,
            self.patch_count,
            self.patch_size,
            dimension,
        )
        normalized = self.spatial_norm_1(
            values.reshape(
                batch * timesteps * self.patch_count,
                self.patch_size,
                dimension,
            )
        )
        values = values + self.spatial_attention(normalized).reshape_as(values)
        values = values + self.spatial_mlp(self.spatial_norm_2(values))
        normalized = self.node_norm_1(
            values.transpose(2, 3).reshape(
                batch * timesteps * self.patch_size,
                self.patch_count,
                dimension,
            )
        )
        values = values + self.node_attention(normalized).reshape(
            batch,
            timesteps,
            self.patch_size,
            self.patch_count,
            dimension,
        ).transpose(2, 3)
        values = values + self.node_mlp(self.node_norm_2(values))
        return values.reshape(batch, timesteps, nodes, dimension)


class PatchSTG(nn.Module):
    """PatchSTG with the reference implementation's KD-tree partition and padding."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        history: int = 5,
        temporal_patch_size: int = 5,
        temporal_patch_count: int = 1,
        spatial_patch_size: int | None = None,
        spatial_patch_count: int | None = None,
        layers: int = 5,
        factors: int = 1,
        recur_times: int | None = None,
        input_dim: int = 64,
        node_dim: int = 32,
        time_of_day_dim: int = 32,
        day_of_week_dim: int = 32,
        time_of_day_size: int = 28800,
        day_of_week_size: int = 7,
        dropout: float = 0.1,
        node_coordinates: str | None = None,
        data_path: str | None = None,
        train_ratio: float = 0.6,
        train_traffic: np.ndarray | None = None,
        **_: Any,
    ):
        super().__init__()
        if history != temporal_patch_size * temporal_patch_count:
            raise ValueError(
                "PatchSTG history must equal temporal_patch_size * "
                "temporal_patch_count"
            )
        spatial_patch_size = spatial_patch_size or num_nodes
        spatial_patch_count = spatial_patch_count or 1
        padded_nodes = spatial_patch_size * spatial_patch_count
        if padded_nodes < num_nodes:
            raise ValueError("PatchSTG patches cannot contain fewer than num_nodes")
        self.nodes = num_nodes
        self.padded_nodes = padded_nodes
        self.time_of_day_size, self.day_of_week_size = (
            time_of_day_size,
            day_of_week_size,
        )
        dimension = input_dim + node_dim + time_of_day_dim + day_of_week_dim
        self.input_embedding = nn.Conv2d(
            3,
            input_dim,
            kernel_size=(1, temporal_patch_size),
            stride=(1, temporal_patch_size),
        )
        self.node_embedding = nn.Parameter(torch.empty(num_nodes, node_dim))
        self.time_embedding = nn.Parameter(
            torch.empty(time_of_day_size, time_of_day_dim)
        )
        self.day_embedding = nn.Parameter(
            torch.empty(day_of_week_size, day_of_week_dim)
        )
        ori, reo, all_nodes = self._patch_indices(
            num_nodes,
            padded_nodes,
            spatial_patch_size,
            recur_times,
            node_coordinates,
            data_path,
            train_ratio,
            train_traffic,
        )
        self.register_buffer("original_indices", torch.from_numpy(ori).long())
        self.register_buffer("reordered_indices", torch.from_numpy(reo).long())
        self.register_buffer("all_indices", torch.from_numpy(all_nodes).long())
        nn.init.xavier_uniform_(self.node_embedding)
        nn.init.xavier_uniform_(self.time_embedding)
        nn.init.xavier_uniform_(self.day_embedding)
        self.encoder = nn.ModuleList(
            WindowAttentionBlock(
                dimension,
                spatial_patch_count // factors,
                spatial_patch_size * factors,
            )
            for _ in range(layers)
        )
        self.regression = nn.Conv2d(
            temporal_patch_count * dimension, horizon, kernel_size=1
        )

    def _temporal_features(self, inputs: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(inputs.shape[1], device=inputs.device)
        time = steps % self.time_of_day_size
        day = (steps // self.time_of_day_size) % self.day_of_week_size
        return torch.stack((time, day), dim=-1).view(
            1, inputs.shape[1], 1, 2
        ).expand(inputs.shape[0], -1, self.nodes, -1)

    def _embedding(
        self, inputs: torch.Tensor, temporal: torch.Tensor
    ) -> torch.Tensor:
        signals = torch.cat(
            (
                inputs,
                temporal[..., :1] / self.time_of_day_size,
                temporal[..., 1:2] / self.day_of_week_size,
            ),
            dim=-1,
        ).float()
        values = self.input_embedding(signals.transpose(1, 3)).transpose(1, 3)
        reduced_temporal = temporal[:, -values.shape[1] :]
        values = torch.cat(
            (
                values,
                self.time_embedding[reduced_temporal[..., 0].long()],
                self.day_embedding[reduced_temporal[..., 1].long()],
                self.node_embedding.view(1, 1, self.nodes, -1).expand(
                    values.shape[0], values.shape[1], -1, -1
                ),
            ),
            dim=-1,
        )
        return values

    @staticmethod
    def _kd_tree(
        locations: np.ndarray, times: int, axis: int
    ) -> list[np.ndarray]:
        sorted_indices = np.argsort(locations[axis])
        midpoint = locations.shape[1] // 2
        left = np.sort(sorted_indices[:midpoint])
        right = np.sort(sorted_indices[midpoint:])
        if times == 1:
            return [left, right]
        parts: list[np.ndarray] = []
        for indices in (left, right):
            children = PatchSTG._kd_tree(
                locations[:, indices], times - 1, axis ^ 1
            )
            parts.extend(indices[child] for child in children)
        return parts

    @staticmethod
    def _read_locations(path: str) -> np.ndarray:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        return np.asarray(
            [
                [float(row["lon"]) for row in rows],
                [float(row["lat"]) for row in rows],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _first_traffic(path: str) -> np.ndarray:
        source = Path(path)
        if source.is_dir():
            source = sorted(source.glob("*.csv"))[0]
        return np.loadtxt(source, delimiter=",", skiprows=1, dtype=np.float32)

    @classmethod
    def _patch_indices(
        cls,
        nodes: int,
        padded_nodes: int,
        patch_size: int,
        recur_times: int | None,
        node_coordinates: str | None,
        data_path: str | None,
        train_ratio: float,
        train_traffic: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        identity = np.arange(nodes, dtype=np.int64)
        if padded_nodes == nodes:
            return identity, identity, identity
        if not node_coordinates or (data_path is None and train_traffic is None) \
                or recur_times is None:
            padding = np.resize(identity, padded_nodes - nodes)
            return identity, identity, np.concatenate((identity, padding))

        locations = cls._read_locations(node_coordinates)
        if train_traffic is not None:   # training split given directly (time, node)
            node_series = np.asarray(train_traffic, dtype=np.float32).T
        else:                           # original: leading share of the first clip
            traffic = cls._first_traffic(data_path)
            train_steps = round(train_ratio * len(traffic))
            node_series = traffic[:train_steps].T
        norm = np.linalg.norm(node_series, axis=1, keepdims=True).clip(1e-8)
        normalized = node_series / norm
        similarity = normalized @ normalized.T
        adjacency = np.exp(
            (similarity - similarity.mean()) / (similarity.std() + 1e-8)
        )
        parts = cls._kd_tree(locations, recur_times, 0)
        original, reordered, padded = [], [], []
        for index, part in enumerate(parts):
            distances = adjacency[part].copy()
            distances[:, part] = 0
            augmented = list(part)
            if len(part) < patch_size:
                ranked = np.argsort(-distances.reshape(-1)) % nodes
                for candidate in ranked:
                    if int(candidate) not in augmented:
                        augmented.append(int(candidate))
                    if len(augmented) == patch_size:
                        break
            original.extend(part.tolist())
            reordered.extend(
                (np.arange(len(part)) + patch_size * index).tolist()
            )
            padded.extend(augmented)
        return (
            np.asarray(original, dtype=np.int64),
            np.asarray(reordered, dtype=np.int64),
            np.asarray(padded, dtype=np.int64),
        )

    def forward(
        self, inputs: torch.Tensor, temporal: torch.Tensor | None = None
    ) -> torch.Tensor:
        if temporal is None and inputs.shape[-1] >= 3:
            temporal = torch.stack(
                (
                    inputs[..., 1] * self.time_of_day_size,
                    inputs[..., 2],
                ),
                dim=-1,
            )
        temporal = self._temporal_features(inputs) if temporal is None else temporal
        values = self._embedding(inputs[..., :1], temporal)
        values = values[:, :, self.all_indices]
        for block in self.encoder:
            values = block(values)
        values = values.transpose(2, 3).reshape(
            values.shape[0], -1, self.padded_nodes, 1
        )
        padded_output = self.regression(values)
        output = padded_output.new_zeros(
            padded_output.shape[0],
            padded_output.shape[1],
            self.nodes,
            padded_output.shape[-1],
        )
        output[:, :, self.original_indices] = padded_output[
            :, :, self.reordered_indices
        ]
        return output
