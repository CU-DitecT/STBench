from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from gnn_eval.data import (
    chronological_split,
    load_adjacency,
    make_windows,
    prepare_dataset,
)
from gnn_eval.models.dcrnn import DCRNN, build_supports
from gnn_eval.metrics import metric_report
from gnn_eval.models import BASELINE_REGISTRY, MODEL_REGISTRY, build_model, load_trained_model
from gnn_eval.runner import _build_optimizer, _build_scheduler, _training_loss


class PipelineTests(unittest.TestCase):
    def test_config_is_self_contained(self):
        project_root = Path(__file__).resolve().parent.parent
        config_path = project_root / "configs" / "stbench.yaml"
        config = yaml.safe_load(config_path.read_text())
        self.assertEqual(set(MODEL_REGISTRY) | set(BASELINE_REGISTRY), set(config["models"]))
        for dataset_name, dataset in config["datasets"].items():
            for key in ("data", "adjacency", "spatial_embedding", "node_coordinates"):
                path = (config_path.parent / dataset[key]).resolve()
                self.assertTrue(path.is_relative_to(project_root / "data" / "processed"),
                                f"{dataset_name}.{key}: {path}")
        for model in config["models"].values():
            self.assertLessEqual(
                set(model),
                {"parameters", "data", "training", "dataset_overrides"},
            )

    def test_windows_do_not_cross_segments(self):
        first = np.arange(18, dtype=np.float32).reshape(6, 3)
        second = np.arange(100, 118, dtype=np.float32).reshape(6, 3)
        x, y = make_windows([first, second], history=2, horizon=2)
        self.assertEqual(x.shape, (6, 2, 3, 1))
        self.assertTrue(np.all(x[:3] < 100))
        self.assertTrue(np.all(x[3:] >= 100))
        split = chronological_split(x, y, 0.5, 0.25)
        self.assertEqual([len(split[key][0]) for key in ("train", "val", "test")], [3, 1, 2])

    def test_metrics_and_zero_mask(self):
        target = torch.tensor([[[[0.0], [2.0]], [[4.0], [6.0]]]])
        prediction = torch.tensor([[[[99.0], [1.0]], [[5.0], [8.0]]]])
        report = metric_report(prediction, target, null_value=0.0)
        self.assertAlmostEqual(report["overall"]["mae"], 4 / 3)
        self.assertAlmostEqual(report["overall"]["rmse"], np.sqrt(2.0))
        self.assertAlmostEqual(report["overall"]["wmape"], 100.0 / 3.0, places=5)
        self.assertIn("horizon_average", report)

    def test_model_output_contract(self):
        adjacency = torch.eye(4)
        inputs = torch.randn(2, 5, 4, 1)
        common = {
            "hidden_dim": 8,
            "num_layers": 1,
            "layers": 1,
            "blocks": 1,
            "attention_heads": 2,
            "embed_dim": 4,
            "memory_dim": 4,
            "memory_size": 5,
        }
        self.assertEqual(len(MODEL_REGISTRY), 14)
        for name in MODEL_REGISTRY:
            with self.subTest(model=name):
                parameters = dict(common)
                if name == "st_llm":
                    # Keep the architecture test independent of a model download.
                    parameters["pretrained"] = False
                model = build_model(name, parameters, 4, 3, adjacency)
                output = model(inputs)
                self.assertEqual(output.shape, (2, 3, 4, 1))
                output.mean().backward()

    def test_adjacency_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edges.csv"
            path.write_text("from,to,distance\n0,1,1.0\n1,2,2.0\n", encoding="utf-8")
            adjacency = load_adjacency(path, 3)
            self.assertEqual(adjacency.shape, (3, 3))
            self.assertEqual(float(adjacency.sum()), 5.0)

    def test_split_before_window_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "clips"
            data.mkdir()
            for index in range(2):
                matrix = np.arange(60, dtype=np.float32).reshape(20, 3) + index
                np.savetxt(
                    data / f"{index}.csv",
                    matrix,
                    delimiter=",",
                    header="0,1,2",
                    comments="",
                )
            edges = root / "edges.csv"
            edges.write_text("from,to,distance\n0,1,1\n1,2,1\n", encoding="utf-8")
            prepared = prepare_dataset(
                {
                    "data": str(data),
                    "adjacency": str(edges),
                    "history": 2,
                    "horizon": 2,
                    "train_ratio": 0.6,
                    "val_ratio": 0.2,
                    "split_before_window": True,
                    "scaler_scope": "all",
                }
            )
            # Per clip: raw splits 12/4/4, then four steps consumed per window.
            self.assertEqual(prepared.split_sizes, {"train": 18, "val": 2, "test": 2})

    def test_configurable_training_components(self):
        model = torch.nn.Linear(2, 1)
        optimizer = _build_optimizer(
            model,
            {
                "name": "adamw",
                "learning_rate": 0.005,
                "weight_decay": 0.01,
            },
        )
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        scheduler = _build_scheduler(
            optimizer, {"name": "cosine", "t_max": 3}, epochs=3
        )
        self.assertIsInstance(
            scheduler, torch.optim.lr_scheduler.CosineAnnealingLR
        )
        prediction = torch.tensor([0.0, 2.0, 4.0])
        target = torch.tensor([0.0, 1.0, 2.0])
        self.assertAlmostEqual(
            float(_training_loss("masked_mse", prediction, target, 0.0)),
            2.5,
        )

    def test_unified_checkpoint_can_reconstruct_model(self):
        with tempfile.TemporaryDirectory() as directory:
            adjacency = torch.eye(4)
            parameters = {
                "hidden_dim": 8,
                "embed_dim": 4,
                "num_layers": 1,
            }
            model = build_model("agcrn", parameters, 4, 3, adjacency)
            checkpoint = Path(directory) / "best.pt"
            torch.save(
                {
                    "model": "agcrn",
                    "model_config": {"parameters": parameters},
                    "state_dict": model.state_dict(),
                },
                checkpoint,
            )
            loaded, payload = load_trained_model(
                str(checkpoint), 4, 3, adjacency
            )
            self.assertEqual(payload["model"], "agcrn")
            output = loaded(torch.randn(2, 5, 4, 1))
            self.assertEqual(output.shape, (2, 3, 4, 1))

    def test_faithful_pytorch_dcrnn(self):
        adjacency = torch.eye(9)
        model = DCRNN(
            adjacency=adjacency,
            num_nodes=9,
            horizon=4,
            hidden_dim=64,
            num_layers=2,
            max_diffusion_step=2,
            filter_type="dual_random_walk",
        )
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()), 371393
        )
        inputs = torch.randn(2, 5, 9, 1)
        labels = torch.randn(2, 4, 9, 1)
        self.assertEqual(model(inputs, labels=labels).shape, (2, 4, 9, 1))
        model.eval()
        self.assertEqual(model(inputs).shape, (2, 4, 9, 1))
        supports = build_supports(adjacency, "dual_random_walk")
        self.assertEqual(supports.shape, (2, 9, 9))


if __name__ == "__main__":
    unittest.main()
