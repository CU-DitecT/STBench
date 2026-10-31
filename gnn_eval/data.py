from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class StandardScaler:
    mean: float
    std: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "StandardScaler":
        mean = float(np.nanmean(values))
        std = float(np.nanstd(values))
        return cls(mean=mean, std=std if std > 1e-8 else 1.0)

    def transform(self, values):
        return (values - self.mean) / self.std

    def inverse_transform(self, values):
        return values * self.std + self.mean

    def as_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}


@dataclass
class TrafficData:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    scaler: StandardScaler
    adjacency: torch.Tensor
    num_nodes: int
    history: int
    horizon: int
    split_sizes: dict[str, int]
    targets_normalized: bool = True
    train_series: np.ndarray | None = None  # raw training traffic (time, node)

    def loaders(
        self,
        batch_size: int,
        num_workers: int = 0,
        seed: int = 0,
        drop_last_train: bool = False,
        drop_last_val: bool = False,
    ) -> dict[str, DataLoader]:
        generator = torch.Generator().manual_seed(seed)
        return {
            "train": DataLoader(
                self.train,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                generator=generator,
                drop_last=drop_last_train,
            ),
            "val": DataLoader(
                self.val,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                drop_last=drop_last_val,
            ),
            "test": DataLoader(
                self.test, batch_size=batch_size, shuffle=False, num_workers=num_workers
            ),
        }


def _read_csv_matrix(path: Path) -> np.ndarray:
    matrix = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(f"{path} is not a non-empty time-by-node CSV matrix")
    return matrix


def load_segments(path: str | Path) -> list[np.ndarray]:
    """Load a CSV, CSV directory, or NPZ traffic matrix as separate clips."""
    source = Path(path)
    if source.is_dir():
        paths = sorted(source.glob("*.csv"))
        if not paths:
            raise ValueError(f"No CSV files found in {source}")
        segments = [_read_csv_matrix(item) for item in paths]
    elif source.suffix.lower() == ".csv":
        segments = [_read_csv_matrix(source)]
    elif source.suffix.lower() == ".npz":
        with np.load(source) as archive:
            key = "vehicle_count" if "vehicle_count" in archive else archive.files[0]
            segments = [np.asarray(archive[key], dtype=np.float32)]
    else:
        raise ValueError(f"Unsupported traffic source: {source}")

    node_counts = {segment.shape[1] for segment in segments}
    if len(node_counts) != 1:
        raise ValueError(f"Traffic clips have inconsistent node counts: {node_counts}")
    return segments


def make_windows(
    segments: Iterable[np.ndarray],
    history: int,
    horizon: int,
    first_target: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Window each clip independently so samples never cross clip boundaries.

    first_target fixes the index of the first forecast step in every clip, so
    models with different history lengths predict exactly the same targets.
    """
    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must both be positive")
    first_target = history if first_target is None else first_target
    if first_target < history:
        raise ValueError(f"first_target={first_target} is shorter than history={history}")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for segment in segments:
        sample_count = len(segment) - first_target - horizon + 1
        if sample_count < 1:
            raise ValueError(
                f"Clip with {len(segment)} rows is too short for "
                f"history={history}, horizon={horizon}, first_target={first_target}"
            )
        for start in range(first_target - history, first_target - history + sample_count):
            middle = start + history
            history_values = segment[start:middle]
            if history_values.ndim == 2:
                history_values = history_values[..., None]
            xs.append(history_values)
            # Forecast only the traffic channel when temporal covariates were
            # appended to the input.
            target_values = segment[middle : middle + horizon]
            if target_values.ndim == 3:
                target_values = target_values[..., :1]
            else:
                target_values = target_values[..., None]
            ys.append(target_values)
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def chronological_split(
    x: np.ndarray, y: np.ndarray, train_ratio: float, val_ratio: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    size = len(x)
    train_size = round(size * train_ratio)
    # Round the ratio first so 0.70 + 0.15 does not become
    # 0.8499999999999999 and change Python's half-to-even sample rounding.
    test_ratio = round(1.0 - train_ratio - val_ratio, 12)
    test_size = round(size * test_ratio)
    val_size = size - train_size - test_size
    train_end = train_size
    val_end = train_size + val_size
    if min(train_size, val_size, test_size) < 1:
        raise ValueError(f"Dataset has only {size} windows; a split would be empty")
    return {
        "train": (x[:train_end], y[:train_end]),
        "val": (x[train_end:val_end], y[train_end:val_end]),
        "test": (x[val_end:], y[val_end:]),
    }


def load_adjacency(
    path: str | Path,
    num_nodes: int,
    weighting: str = "binary",
    self_loops: bool = True,
    normalized_k: float = 0.1,
) -> torch.Tensor:
    """Load an edge list as binary or DCRNN Gaussian-weighted adjacency."""
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"from", "to"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must have 'from' and 'to' columns")
        for line_number, row in enumerate(reader, start=2):
            try:
                source, target = int(row["from"]), int(row["to"])
                distance = float(row.get("distance", 1.0))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid edge at {path}:{line_number}") from error
            rows.append((source, target, distance, line_number))

    all_ids = {item for row in rows for item in row[:2]}
    if all_ids and min(all_ids) >= 0 and max(all_ids) < num_nodes:
        # Node ids are already 0..N-1 rows of the traffic matrix; nodes
        # without any edge (isolated segments) simply keep an empty row.
        sensor_ids = list(range(num_nodes))
    else:
        sensor_ids = sorted({row[0] for row in rows})
    if len(sensor_ids) != num_nodes:
        # Traffic benchmark IDs are normally 0..N-1. Include target-only IDs
        # for a clearer fallback on other directed edge lists.
        sensor_ids = sorted({item for row in rows for item in row[:2]})
    if len(sensor_ids) != num_nodes:
        raise ValueError(
            f"{path} contains {len(sensor_ids)} sensor IDs, expected {num_nodes}"
        )
    sensor_to_index = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}

    if weighting == "binary":
        adjacency = (
            np.eye(num_nodes, dtype=np.float32)
            if self_loops
            else np.zeros((num_nodes, num_nodes), dtype=np.float32)
        )
        for source, target, _, line_number in rows:
            if source not in sensor_to_index or target not in sensor_to_index:
                raise ValueError(
                    f"Edge ({source}, {target}) at {path}:{line_number} exceeds "
                    f"the {num_nodes}-node traffic matrix"
                )
            adjacency[sensor_to_index[source], sensor_to_index[target]] = 1.0
    elif weighting == "gaussian":
        distances = np.full((num_nodes, num_nodes), np.inf, dtype=np.float32)
        for source, target, distance, line_number in rows:
            if source not in sensor_to_index or target not in sensor_to_index:
                raise ValueError(
                    f"Unknown sensor in edge ({source}, {target}) at "
                    f"{path}:{line_number}"
                )
            distances[sensor_to_index[source], sensor_to_index[target]] = distance
        finite = distances[np.isfinite(distances)]
        if finite.size == 0:
            raise ValueError(f"{path} contains no finite distances")
        scale = float(finite.std())
        if scale <= 1e-12:
            scale = 1.0
        adjacency = np.exp(-np.square(distances / scale)).astype(np.float32)
        adjacency[adjacency < normalized_k] = 0.0
        if self_loops:
            np.fill_diagonal(adjacency, 1.0)
    else:
        raise ValueError(
            f"Unknown adjacency weighting {weighting!r}; use 'binary' or 'gaussian'"
        )
    return torch.from_numpy(adjacency)


def row_normalize(adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
    return adjacency / degree


def load_pieces(path: str | Path) -> list[dict]:
    """A processed STBench dataset with metadata.json: one array per
    continuous recording piece, as listed in metadata["recording_boundaries"]."""
    source = Path(path)
    directory = source if source.is_dir() else source.parent
    traffic_file = source if source.suffix == ".npz" else directory / "traffic.npz"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    recordings = metadata.get("recordings", {})
    with np.load(traffic_file) as archive:
        traffic = np.asarray(archive["traffic"], dtype=np.float32)
    return [
        {"recording": b["recording"], "start_s": float(b["t_start_s"]),
         "bin_seconds": float(metadata["bin_seconds"]), "values": traffic[b["start"]:b["end"]],
         "info": recordings.get(b["recording"], {})}
        for b in metadata["recording_boundaries"]
    ]


WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def recording_start(recording: str, info: dict | None = None) -> datetime:
    """Local clock time at t = 0 of a recording, from its metadata entry:
    `time_origin` (I-24, NGSIM), `weekday` + `start_hour` (inD publishes the
    hour only), or else the pNEUMA name YYYYMMDD_<drone>_HHMM_HHMM."""
    info = info or {}
    if "time_origin" in info:
        return datetime.fromisoformat(info["time_origin"]).replace(tzinfo=None)
    if "weekday" in info and "start_hour" in info:
        # 2018-01-01 is a Monday; only the weekday and the hour are meaningful
        return datetime(2018, 1, 1 + WEEKDAYS.index(info["weekday"].lower()),
                        int(info["start_hour"]))
    day, _, window = recording.split("_")[:3]
    return datetime.strptime(day + window, "%Y%m%d%H%M")


def clock_features(recording: str, start_s: float, steps: int, bin_seconds: float,
                   info: dict | None = None):
    """Fraction of the day and day of week (Monday = 0) of every step of a
    piece starting start_s seconds into the recording."""
    start = recording_start(recording, info) + timedelta(seconds=start_s)
    seconds = start.hour * 3600 + start.minute * 60 + start.second + np.arange(steps) * bin_seconds
    time_of_day = (seconds % 86400) / 86400
    day_of_week = (start.weekday() + seconds // 86400) % 7
    return time_of_day.astype(np.float32), day_of_week.astype(np.float32)


def _chronological_parts(lengths: list[int], train_ratio: float, val_ratio: float):
    """Cut the pieces' common time axis at train_ratio and train_ratio +
    val_ratio of all bins: (piece index, start, end, split) per part."""
    total = sum(lengths)
    cuts = (round(train_ratio * total), round((train_ratio + val_ratio) * total))
    parts, offset = [], 0
    for index, length in enumerate(lengths):
        bounds = [offset, *[cut for cut in cuts if offset < cut < offset + length], offset + length]
        for start, end in zip(bounds[:-1], bounds[1:]):
            name = "train" if start < cuts[0] else "val" if start < cuts[1] else "test"
            parts.append((index, start - offset, end - offset, name))
        offset += length
    return parts


def _recording_split(config: dict, history: int, horizon: int):
    """Split a processed dataset on its recording pieces, so windows stay
    inside one piece and every model forecasts the same targets
    (first_target). `split: recordings` holds out whole recordings; every
    other recording trains, or only those in `train_recordings` when it is
    given. `split: chronological` cuts the time axis at train_ratio /
    val_ratio (for datasets with a single recording). The scaler is fit on
    the raw training pieces over all nodes."""
    pieces = load_pieces(config["data"])
    channel = int(config.get("channel", 0))
    series_list = []
    for piece in pieces:
        series = piece["values"][..., channel]
        if config.get("add_time_features", False):
            time_of_day, day_of_week = clock_features(
                piece["recording"], piece["start_s"], len(series), piece["bin_seconds"],
                piece["info"])
            temporal = np.stack((time_of_day, day_of_week), axis=-1)
            temporal = np.repeat(temporal[:, None, :], series.shape[1], axis=1)
            series = np.concatenate((series[..., None], temporal), axis=-1)
        series_list.append(series)
    first_target = int(config.get("first_target", history))
    groups: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    if config.get("split") == "chronological":
        parts = _chronological_parts([len(series) for series in series_list],
                                     float(config.get("train_ratio", 0.7)),
                                     float(config.get("val_ratio", 0.15)))
        for index, start, end, name in parts:
            if end - start >= first_target + horizon:  # shorter parts hold no window
                groups[name].append(series_list[index][start:end])
    else:
        val, test = set(config.get("val_recordings", [])), set(config.get("test_recordings", []))
        train = config.get("train_recordings")
        train = None if train is None else set(train)
        known = {piece["recording"] for piece in pieces}
        if (val | test | (train or set())) - known:
            raise ValueError(f"Unknown recordings in the split: "
                             f"{sorted((val | test | (train or set())) - known)}")
        if val & test:
            raise ValueError(f"Recordings in both val and test: {sorted(val & test)}")
        if train is not None and train & (val | test):
            raise ValueError(f"Recordings in train and val/test: {sorted(train & (val | test))}")
        for piece, series in zip(pieces, series_list):
            name = ("test" if piece["recording"] in test
                    else "val" if piece["recording"] in val else "train")
            if name == "train" and train is not None and piece["recording"] not in train:
                continue
            groups[name].append(series)
    if not all(groups.values()):
        raise ValueError("Every split needs at least one recording piece")
    raw_train = np.concatenate([g if g.ndim == 2 else g[..., 0] for g in groups["train"]])
    scaler = StandardScaler.fit(raw_train)
    split = {name: make_windows(clips, history, horizon, first_target) for name, clips in groups.items()}
    return split, scaler, raw_train, raw_train.shape[1]


def prepare_dataset(config: dict, seed: int = 0) -> TrafficData:
    history = int(config.get("history", 5))
    horizon = int(config.get("horizon", 4))
    train_series = None
    if config.get("split") in ("recordings", "chronological"):
        split, scaler, train_series, num_nodes = _recording_split(config, history, horizon)
    else:
        segments = load_segments(config["data"])
        if config.get("add_time_features", False):
            time_slots = int(config.get("time_of_day_size", 288))
            augmented = []
            for segment in segments:
                positions = np.arange(len(segment), dtype=np.float32)
                time = (positions % time_slots) / time_slots
                week = (positions // time_slots) % 7
                temporal = np.stack((time, week), axis=-1)
                temporal = np.repeat(
                    temporal[:, None, :], segment.shape[1], axis=1
                )
                augmented.append(
                    np.concatenate((segment[..., None], temporal), axis=-1)
                )
            segments = augmented
        train_ratio = float(config.get("train_ratio", 0.7))
        val_ratio = float(config.get("val_ratio", 0.15))
        if config.get("split_per_segment_after_window", False):
            test_ratio = round(1.0 - train_ratio - val_ratio, 12)
            offset = int(config.get("train_size_offset", 0))
            grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
                "train": [],
                "val": [],
                "test": [],
            }
            for segment in segments:
                segment_x, segment_y = make_windows(
                    [segment], history, horizon
                )
                size = len(segment_x)
                train_size = round(size * train_ratio) + offset
                test_size = round(size * test_ratio)
                val_size = size - train_size - test_size
                if min(train_size, val_size, test_size) < 1:
                    raise ValueError(
                        "A per-segment window split would contain an empty set"
                    )
                grouped["train"].append(
                    (segment_x[:train_size], segment_y[:train_size])
                )
                grouped["val"].append(
                    (
                        segment_x[train_size : train_size + val_size],
                        segment_y[train_size : train_size + val_size],
                    )
                )
                grouped["test"].append(
                    (segment_x[-test_size:], segment_y[-test_size:])
                )
            split = {
                name: (
                    np.concatenate([item[0] for item in values]),
                    np.concatenate([item[1] for item in values]),
                )
                for name, values in grouped.items()
            }
            scaler = StandardScaler.fit(split["train"][0][..., 0])
        elif config.get("split_before_window", False):
            # Some experiments split each recording on its raw time axis and only
            # then create windows. Keep that behavior configurable.
            test_ratio = round(1.0 - train_ratio - val_ratio, 12)
            raw_split: dict[str, list[np.ndarray]] = {
                "train": [],
                "val": [],
                "test": [],
            }
            for segment in segments:
                test_size = int(len(segment) * test_ratio)
                held_out_size = int(len(segment) * (test_ratio + val_ratio))
                raw_split["train"].append(segment[:-held_out_size])
                raw_split["val"].append(segment[-held_out_size:-test_size])
                raw_split["test"].append(segment[-test_size:])
            scaler_source = (
                np.concatenate(segments)
                if config.get("scaler_scope", "train") == "all"
                else np.concatenate(raw_split["train"])
            )
            if scaler_source.ndim == 3:  # (time, node, [traffic, time features])
                scaler_source = scaler_source[..., 0]
            scaler = StandardScaler.fit(scaler_source)
            split = {}
            for name, clips in raw_split.items():
                split[name] = make_windows(clips, history, horizon)
        else:
            x, y = make_windows(segments, history, horizon)
            split = chronological_split(x, y, train_ratio, val_ratio)
            scaler = StandardScaler.fit(split["train"][0][..., 0])
        num_nodes = segments[0].shape[1]
    datasets: dict[str, TensorDataset] = {}
    normalize_inputs = bool(config.get("normalize_inputs", True))
    normalize_targets = bool(config.get("normalize_targets", True))
    for name, (features, targets) in split.items():
        if normalize_inputs:
            features = features.copy()
            features[..., 0] = scaler.transform(features[..., 0])
            features = features.astype(np.float32)
        if normalize_targets:
            targets = scaler.transform(targets).astype(np.float32)
        datasets[name] = TensorDataset(
            torch.from_numpy(features), torch.from_numpy(targets)
        )
    adjacency = load_adjacency(
        config["adjacency"],
        num_nodes,
        weighting=str(config.get("adjacency_weighting", "binary")),
        self_loops=bool(config.get("adjacency_self_loops", True)),
        normalized_k=float(config.get("adjacency_normalized_k", 0.1)),
    )
    return TrafficData(
        train=datasets["train"],
        val=datasets["val"],
        test=datasets["test"],
        scaler=scaler,
        adjacency=adjacency,
        num_nodes=num_nodes,
        history=history,
        horizon=horizon,
        split_sizes={name: len(dataset) for name, dataset in datasets.items()},
        targets_normalized=normalize_targets,
        train_series=train_series,
    )
