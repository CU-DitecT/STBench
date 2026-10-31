"""Recording-split datasets (STBench layout), scaler, adjacency and baselines."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gnn_eval.config import load_config
from gnn_eval.data import (_chronological_parts, clock_features, load_adjacency,
                           prepare_dataset, recording_start)
from gnn_eval.models import build_model

RECORDINGS = ["20181024_dX_0900_0930", "20181029_dX_0800_0830", "20181030_dX_0830_0900"]


def write_dataset(root: Path, nodes: int = 3, owners: list[str] | None = None) -> None:
    """Three recordings; the second is split into two pieces. Each value
    encodes its piece (hundreds) and node (thousandths), so a window that mixes
    pieces is detectable. `owners` names the recording of each of the 4 pieces."""
    lengths = [(40, 0.0), (30, 0.0), (30, 200.0), (50, 0.0)]  # (bins, t_start_s)
    owners = owners or [RECORDINGS[0], RECORDINGS[1], RECORDINGS[1], RECORDINGS[2]]
    blocks, boundaries, start = [], [], 0
    for piece, ((length, t_start), recording) in enumerate(zip(lengths, owners)):
        counts = 100.0 * piece + np.arange(length)[:, None] + np.arange(nodes)[None, :] / 1000.0
        block = np.stack([counts, counts * 2, np.full_like(counts, np.nan)], axis=-1)
        blocks.append(block)
        boundaries.append({"recording": recording, "piece": piece, "start": start,
                           "end": start + length, "t_start_s": t_start,
                           "t_end_s": t_start + 5.0 * length})
        start += length
    np.savez_compressed(root / "traffic.npz", traffic=np.concatenate(blocks).astype(np.float32))
    (root / "metadata.json").write_text(json.dumps({"bin_seconds": 5.0,
                                                    "recording_boundaries": boundaries}))
    # node 2 is isolated: it has no edge at all
    (root / "adjacency.csv").write_text("from,to,distance\n0,1,10.0\n1,0,10.0\n")


class RecordingSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_dataset(self.root)
        self.config = {
            "data": str(self.root / "traffic.npz"), "adjacency": str(self.root / "adjacency.csv"),
            "split": "recordings", "channel": 0, "history": 5, "horizon": 4,
            "val_recordings": [RECORDINGS[1]], "test_recordings": [RECORDINGS[2]],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_windows_stay_inside_pieces_and_recordings_split(self):
        data = prepare_dataset({**self.config, "normalize_inputs": False, "normalize_targets": False})
        # train: one piece of 40 bins -> 40 - 5 - 4 + 1 windows; val: two pieces of 30
        self.assertEqual(data.split_sizes, {"train": 32, "val": 44, "test": 42})
        for split in (data.train, data.val, data.test):
            x, y = split.tensors
            pieces = np.floor(np.concatenate([x[..., 0].reshape(len(x), -1),
                                              y[..., 0].reshape(len(y), -1)], axis=1) / 100.0)
            self.assertTrue(np.all(pieces == pieces[:, :1]), "a window crosses pieces")
        self.assertEqual(set(np.floor(data.val.tensors[0][..., 0].numpy().ravel() / 100)), {1.0, 2.0})

    def test_first_target_aligns_models_with_different_history(self):
        short = prepare_dataset({**self.config, "history": 4, "first_target": 12})
        long = prepare_dataset({**self.config, "history": 12, "first_target": 12})
        self.assertEqual(short.split_sizes, long.split_sizes)
        np.testing.assert_array_equal(short.test.tensors[1].numpy(), long.test.tensors[1].numpy())

    def test_scaler_uses_training_recordings_over_all_nodes(self):
        data = prepare_dataset(self.config)
        train = 0.0 + np.arange(40)[:, None] + np.arange(3)[None, :] / 1000.0
        self.assertAlmostEqual(data.scaler.mean, float(train.mean()), places=4)
        self.assertAlmostEqual(data.scaler.std, float(train.std()), places=4)
        np.testing.assert_allclose(data.train_series, train, rtol=1e-6)

    def test_clock_features_use_real_time(self):
        data = prepare_dataset({**self.config, "add_time_features": True})
        x = data.val.tensors[0].numpy()
        time_of_day, day_of_week = clock_features(RECORDINGS[1], 200.0, 3, 5.0)
        np.testing.assert_allclose(time_of_day, (8 * 3600 + 200 + np.arange(3) * 5) / 86400, rtol=1e-6)
        self.assertTrue(np.all(day_of_week == 0))  # 2018-10-29 was a Monday
        self.assertTrue(np.all((x[..., 1] > 0.33) & (x[..., 1] < 0.35)))

    def test_adjacency_allows_isolated_nodes(self):
        adjacency = load_adjacency(self.root / "adjacency.csv", 3).numpy()
        np.testing.assert_array_equal(adjacency, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])

    def test_unknown_recording_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_dataset({**self.config, "test_recordings": ["20990101_dX_0000_0030"]})
        with self.assertRaises(ValueError):
            prepare_dataset({**self.config, "train_recordings": ["20990101_dX_0000_0030"]})
        with self.assertRaises(ValueError):
            prepare_dataset({**self.config, "train_recordings": [RECORDINGS[1]]})

    def test_train_recordings_keeps_only_those_for_training(self):
        extra = "20181101_dX_0800_0830"
        write_dataset(self.root, owners=[RECORDINGS[0], RECORDINGS[1], extra, RECORDINGS[2]])
        data = prepare_dataset({**self.config, "train_recordings": [extra],
                                "normalize_inputs": False, "normalize_targets": False})
        # train: piece 2 only (30 bins); piece 0 is dropped
        self.assertEqual(data.split_sizes, {"train": 22, "val": 22, "test": 42})
        self.assertTrue(np.all(np.floor(data.train.tensors[0].numpy() / 100) == 2))
        train = 200.0 + np.arange(30)[:, None] + np.arange(3)[None, :] / 1000.0
        self.assertAlmostEqual(data.scaler.mean, float(train.mean()), places=4)

    def test_chronological_split_cuts_the_time_axis(self):
        # 150 bins over 4 pieces: cuts at 105 (70%) and 128 (85%)
        parts = _chronological_parts([40, 30, 30, 50], 0.7, 0.15)
        self.assertEqual(parts, [(0, 0, 40, "train"), (1, 0, 30, "train"), (2, 0, 30, "train"),
                                 (3, 0, 5, "train"), (3, 5, 28, "val"), (3, 28, 50, "test")])
        data = prepare_dataset({**self.config, "split": "chronological",
                                "normalize_inputs": False, "normalize_targets": False})
        # the 5-bin train part holds no window; val 23 - 5 - 4 + 1, test 22 - 5 - 4 + 1
        self.assertEqual(data.split_sizes, {"train": 32 + 22 + 22, "val": 15, "test": 14})
        self.assertTrue(np.all(np.floor(data.test.tensors[0].numpy() / 100) == 3))

    def test_recording_start_reads_metadata(self):
        self.assertEqual(recording_start("i24_20221121", {"time_origin": "2022-11-21T05:59:59.900-06:00"}).hour, 5)
        start = recording_start("ind18", {"weekday": "tuesday", "start_hour": 16})
        self.assertEqual((start.weekday(), start.hour), (1, 16))
        self.assertEqual(recording_start(RECORDINGS[0]).hour, 9)


class BaselineTests(unittest.TestCase):
    def test_copy_last_repeats_the_last_value(self):
        model = build_model("copy_last", {}, num_nodes=3, horizon=4, adjacency=torch.eye(3))
        inputs = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3, 1)
        output = model(inputs)
        self.assertEqual(tuple(output.shape), (2, 4, 3, 1))
        torch.testing.assert_close(output, inputs[:, -1:].expand(-1, 4, -1, -1))

    def test_historical_average_predicts_the_training_mean(self):
        from gnn_eval.data import StandardScaler
        train = np.array([[0.0, 2.0, np.nan], [4.0, 2.0, 1.0], [2.0, 8.0, 3.0]])
        scaler = StandardScaler.fit(train)
        model = build_model("historical_average", {}, num_nodes=3, horizon=4, adjacency=torch.eye(3),
                            context={"train_traffic": train, "scaler": scaler})
        self.assertEqual(sum(p.numel() for p in model.parameters()), 0)
        output = model(torch.zeros(2, 5, 3, 1))
        self.assertEqual(tuple(output.shape), (2, 4, 3, 1))
        raw = scaler.inverse_transform(output[0, 0, :, 0].double().numpy())
        np.testing.assert_allclose(raw, [2.0, 4.0, 2.0], rtol=1e-6)


class SegmentNormalizedMAETests(unittest.TestCase):
    def test_worked_example(self):
        from gnn_eval.metrics import segment_normalized_mae
        train = np.array([[10.0, 1.0], [10.0, 1.0]])           # segment means 10 and 1
        test = np.zeros((1, 1, 2))
        for errors, expected in (((1.0, 0.5), 30.0), ((2.0, 0.1), 15.0)):
            pred = test + np.array(errors)[None, None, :]
            result = segment_normalized_mae(train, test, pred, tau=1.0)
            self.assertAlmostEqual(result["snmae_percent"], expected)

    def test_zero_targets_kept_and_floor_applied(self):
        from gnn_eval.metrics import segment_normalized_mae
        train = np.array([[0.0, 4.0], [0.0, 4.0]])             # an all-zero segment uses tau
        test = np.zeros((2, 2, 2))
        pred = np.full((2, 2, 2), 0.5)
        result = segment_normalized_mae(train, test, pred, tau=0.5)
        self.assertEqual(result["fraction_segments_floored"], 0.5)
        self.assertAlmostEqual(result["snmae_percent"], 100 * (0.5 / 0.5 + 0.5 / 4.0) / 2)


class LegacySplitScalerTests(unittest.TestCase):
    def test_split_before_window_scaler_uses_all_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = np.stack([np.zeros(60), np.arange(60.0), 100 + np.arange(60.0)], axis=1)
            np.savetxt(root / "traffic.csv", values, delimiter=",", header="0,1,2", comments="")
            (root / "adjacency.csv").write_text("from,to\n0,1\n1,2\n2,0\n")
            data = prepare_dataset({"data": str(root / "traffic.csv"),
                                    "adjacency": str(root / "adjacency.csv"),
                                    "split_before_window": True, "train_ratio": 0.6, "val_ratio": 0.2})
            train = values[:-int(60 * 0.4)]
            self.assertAlmostEqual(data.scaler.mean, float(train.mean()), places=4)
            self.assertAlmostEqual(data.scaler.std, float(train.std()), places=4)


def stbench_config_with_dummy_data(tmp: Path, drop: str = "") -> Path:
    """configs/stbench.yaml pointed at empty placeholder files under `tmp`
    (load_config checks that every input exists), without the line `drop`."""
    project_root = Path(__file__).resolve().parent.parent
    text = (project_root / "configs" / "stbench.yaml").read_text()
    text = text.replace(drop, "").replace("../data/processed/", f"{tmp}/")
    for line in text.splitlines():
        key, _, value = line.strip().partition(": ")
        if key in ("data", "adjacency", "spatial_embedding", "node_coordinates"):
            Path(value).parent.mkdir(parents=True, exist_ok=True)
            Path(value).touch()
    path = tmp / "config.yaml"
    path.write_text(text)
    return path


class ConfigTests(unittest.TestCase):
    def test_gman_requires_spatial_embedding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = stbench_config_with_dummy_data(
                Path(tmp), drop="    spatial_embedding: ../data/processed/pneuma/spatial_embedding.txt\n")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_only_selected_datasets_need_their_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = stbench_config_with_dummy_data(Path(tmp))
            (Path(tmp) / "i24" / "traffic.npz").unlink()
            with self.assertRaises(ValueError):
                load_config(path)
            config = load_config(path, ["ngsim"])
        self.assertIn("i24", config["datasets"])

    def test_stbench_config_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(stbench_config_with_dummy_data(Path(tmp)))
        self.assertEqual(set(config["datasets"]), {"pneuma", "ind", "ngsim", "i24"})
        self.assertEqual(len(config["models"]), 16)  # 14 models + 2 baselines
        self.assertIsNone(config["metrics"]["null_value"])

    def test_patience_is_a_fraction_of_the_epoch_cap(self):
        from gnn_eval.runner import patience_epochs
        self.assertEqual(patience_epochs({"patience_fraction": 0.15}, 500), 75)
        self.assertEqual(patience_epochs({"patience_fraction": 0.15, "patience": 15}, 2000), 300)
        self.assertEqual(patience_epochs({"patience": 15}, 500), 15)
        self.assertEqual(patience_epochs({}, 500), 15)


if __name__ == "__main__":
    unittest.main()
