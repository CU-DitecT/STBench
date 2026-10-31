from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .agcrn import AGCRN
from .astgcn import ASTGCN
from .baselines import CopyLast, HistoricalAverage
from .bigst import BigST
from .d2stgnn import D2STGNN
from .dcrnn import DCRNN
from .gman import GMAN
from .graph_wavenet import GraphWaveNet
from .mega_crn import MegaCRN
from .patchstg import PatchSTG
from .pgcn import PGCN
from .st_llm import STLLM
from .st_ssl import STSSL
from .stfgnn import STFGNN
from .tmdcn import TMDCN


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "agcrn": AGCRN,
    "astgcn": ASTGCN,
    "bigst": BigST,
    "d2stgnn": D2STGNN,
    "dcrnn": DCRNN,
    "gman": GMAN,
    "graph_wavenet": GraphWaveNet,
    "mega_crn": MegaCRN,
    "pgcn": PGCN,
    "patchstg": PatchSTG,
    "st_llm": STLLM,
    "st_ssl": STSSL,
    "stfgnn": STFGNN,
    "tmdcn": TMDCN,
}

# Reference baselines: evaluated like the models, but not trained.
BASELINE_REGISTRY: dict[str, type[nn.Module]] = {
    "copy_last": CopyLast,
    "historical_average": HistoricalAverage,
}


def build_model(
    name: str,
    config: dict[str, Any],
    num_nodes: int,
    horizon: int,
    adjacency: torch.Tensor,
    history: int | None = None,
    context: dict[str, Any] | None = None,
) -> nn.Module:
    """Construct a configured model using the shared tensor contract."""
    try:
        model_type = {**MODEL_REGISTRY, **BASELINE_REGISTRY}[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown model {name!r}; choices: "
            f"{', '.join([*MODEL_REGISTRY, *BASELINE_REGISTRY])}"
        ) from error
    model_context: dict[str, Any] = dict(context or {})
    if history is not None:
        model_context["history"] = history
    return model_type(
        num_nodes=num_nodes,
        horizon=horizon,
        adjacency=adjacency,
        **model_context,
        **config,
    )


def load_trained_model(
    checkpoint: str | Path,
    num_nodes: int,
    horizon: int,
    adjacency: torch.Tensor,
    device: str | torch.device = "cpu",
    context: dict[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct a model from a unified-pipeline checkpoint."""
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    model_config = payload.get("model_config", {})
    parameters = model_config.get("parameters", model_config)
    model = build_model(
        payload["model"],
        parameters,
        num_nodes,
        horizon,
        adjacency,
        payload.get("history_steps"),
        context or payload.get("model_context"),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
