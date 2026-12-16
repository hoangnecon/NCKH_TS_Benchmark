
"""Student adapter for the pinned upstream iTransformer (STU-002)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import torch
import torch.nn as nn


UPSTREAM_URL = "https://github.com/thuml/iTransformer"
EXPECTED_COMMIT = "c2426e68ca13f74aaec08045c5c724d8ad328124"

DEFAULT_MODEL_HYPERPARAMS = {
    "d_model": 512,
    "n_heads": 8,
    "e_layers": 2,
    "d_ff": 2048,
    "factor": 1,
    "dropout": 0.1,
    "embed": "timeF",
    "freq": "h",
    "activation": "gelu",
    "use_norm": True,
    "class_strategy": "projection",
}

_ALLOWED_HYPERPARAMS = set(DEFAULT_MODEL_HYPERPARAMS)


def _load_upstream_model_class():
    baseline = (
        Path(__file__).resolve().parents[2]
        / "baselines"
        / "iTransformer"
    )

    if not baseline.is_dir():
        raise FileNotFoundError(
            f"Upstream iTransformer repository not found: {baseline}"
        )

    commit = subprocess.check_output(
        ["git", "-C", str(baseline), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if commit != EXPECTED_COMMIT:
        raise RuntimeError(
            f"Wrong upstream commit: {commit}; expected {EXPECTED_COMMIT}"
        )

    baseline_str = str(baseline)
    if baseline_str in sys.path:
        sys.path.remove(baseline_str)
    sys.path.insert(0, baseline_str)

    from model.iTransformer import Model

    return Model


class ITransformerAdapter(nn.Module):
    """Map [B, seq_len, c_in] to [B, pred_len, c_in]."""

    def __init__(
        self,
        upstream_model: nn.Module,
        seq_len: int,
        pred_len: int,
        c_in: int,
    ):
        super().__init__()
        self.upstream_model = upstream_model
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, L, C], received shape {tuple(x.shape)}"
            )

        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected seq_len={self.seq_len}, received {x.shape[1]}"
            )

        if x.shape[2] != self.c_in:
            raise ValueError(
                f"Expected c_in={self.c_in}, received {x.shape[2]}"
            )

        x = x.to(dtype=torch.float32)

        # The upstream forecasting path only uses x_enc and x_mark_enc.
        # DataEmbedding_inverted supports x_mark_enc=None.
        output = self.upstream_model(x, None, None, None)

        if isinstance(output, tuple):
            output = output[0]

        expected_shape = (x.shape[0], self.pred_len, self.c_in)
        if tuple(output.shape) != expected_shape:
            raise RuntimeError(
                f"Expected output {expected_shape}, "
                f"received {tuple(output.shape)}"
            )

        return output.to(dtype=torch.float32)


def build_student_model(
    seq_len: int,
    pred_len: int,
    c_in: int,
    hyperparams: Dict[str, Any],
) -> nn.Module:
    """Build pinned upstream iTransformer with the student tensor interface."""

    for name, value in (
        ("seq_len", seq_len),
        ("pred_len", pred_len),
        ("c_in", c_in),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if hyperparams is None:
        hyperparams = {}

    if not isinstance(hyperparams, dict):
        raise TypeError("hyperparams must be a dictionary.")

    unknown = set(hyperparams) - _ALLOWED_HYPERPARAMS
    if unknown:
        raise ValueError(
            f"Unknown model hyperparameters: {sorted(unknown)}"
        )

    params = {**DEFAULT_MODEL_HYPERPARAMS, **hyperparams}

    for key in ("d_model", "n_heads", "e_layers", "d_ff", "factor"):
        value = params[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer.")

    if params["d_model"] % params["n_heads"] != 0:
        raise ValueError("d_model must be divisible by n_heads.")

    if not isinstance(params["dropout"], (int, float)):
        raise TypeError("dropout must be numeric.")
    if not 0.0 <= params["dropout"] < 1.0:
        raise ValueError("dropout must be in [0, 1).")

    if not isinstance(params["use_norm"], bool):
        raise TypeError("use_norm must be boolean.")

    config = SimpleNamespace(
        seq_len=seq_len,
        pred_len=pred_len,
        output_attention=False,
        **params,
    )

    UpstreamModel = _load_upstream_model_class()
    upstream_model = UpstreamModel(config)

    return ITransformerAdapter(
        upstream_model=upstream_model,
        seq_len=seq_len,
        pred_len=pred_len,
        c_in=c_in,
    )
