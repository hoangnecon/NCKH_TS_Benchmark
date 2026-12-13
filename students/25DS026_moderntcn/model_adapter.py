"""
Model adapter wrapping upstream ModernTCN (STU-003, SPEC-010 §4).

Requirements:
  - Clone https://github.com/luodhhh/ModernTCN at commit 56a9a2c018385cd5acef015378cae7f084d1b11c (entry file: ModernTCN-Long-term-forecasting/models/ModernTCN.py).
  - Wrap the model to accept [B, seq_len, c_in] and return [B, pred_len, c_in] (float32).
"""

"""ModernTCN model adapter for STU-003.

Implements the model interface required by SPEC-010.
"""
from __future__ import annotations
from pathlib import Path
from copy import deepcopy



from typing import Any, Dict

import importlib
import subprocess
import sys

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]

BASELINE_REPO_URL = "https://github.com/luodhhh/ModernTCN"

BASELINE_REPO_COMMIT = (
    "56a9a2c018385cd5acef015378cae7f084d1b11c"
)

BASELINE_PATH = REPO_ROOT / "baselines" / "ModernTCN"

SOURCE_PATH = (
    BASELINE_PATH / "ModernTCN-Long-term-forecasting"
)

DEFAULT_MODEL_HYPERPARAMS = {
    "patch_size": 8,
    "patch_stride": 4,
    "stem_ratio": 6,
    "downsample_ratio": 2,
    "ffn_ratio": 1,
    "num_blocks": [1],
    "large_size": [51],
    "small_size": [5],
    "dims": [64, 64, 64, 64],
    "dw_dims": [256, 256, 256, 256],
    "small_kernel_merged": False,
    "backbone_dropout": 0.3,
    "head_dropout": 0.0,
    "use_multi_scale": False,
    "revin": True,
    "affine": False,
    "subtract_last": False,
    "freq": "h",
    "individual": False,
}


def resolve_model_hyperparams(hyperparams=None):

    config = deepcopy(DEFAULT_MODEL_HYPERPARAMS)

    if hyperparams is not None:
        for key in config:
            if key in hyperparams:
                config[key] = deepcopy(hyperparams[key])

    return config

def build_student_model(
    seq_len: int,
    pred_len: int,
    c_in: int,
    hyperparams: Dict[str, Any],
) -> nn.Module:
    """Instantiate and return an nn.Module mapping [B, seq_len, c_in] -> [B, pred_len, c_in]."""
    raise NotImplementedError("Implement build_student_model() using the checked-out upstream repo.")

def load_upstream_model():

    model_file = SOURCE_PATH / "models" / "ModernTCN.py"

    if not model_file.is_file():
        raise FileNotFoundError(
            f"ModernTCN source not found: {model_file}"
        )

    actual_commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(BASELINE_PATH),
            "rev-parse",
            "HEAD"
        ],
        text=True
    ).strip()

    if actual_commit != BASELINE_REPO_COMMIT:
        raise RuntimeError(
            f"Incorrect ModernTCN commit: {actual_commit}"
        )

    # Ensure tracked upstream files have not been modified.
    subprocess.run(
        [
            "git",
            "-C",
            str(BASELINE_PATH),
            "diff",
            "HEAD",
            "--quiet"
        ],
        check=True
    )

    if str(SOURCE_PATH) not in sys.path:
        sys.path.insert(0, str(SOURCE_PATH))

    module = importlib.import_module(
        "models.ModernTCN"
    )

    if Path(module.__file__).resolve() != model_file.resolve():
        raise ImportError(
            "ModernTCN imported from an unexpected path."
        )

    return module.ModernTCN

class ModernTCNAdapter(nn.Module):

    def __init__(
        self,
        seq_len,
        pred_len,
        c_in,
        hyperparams=None
    ):

        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_in = c_in

        self.hyperparams = resolve_model_hyperparams(
            hyperparams
        )

        upstream_model = load_upstream_model()

        self.model = upstream_model(
            seq_len=seq_len,
            target_window=pred_len,
            c_in=c_in,
            nvars=c_in,
            **self.hyperparams
        )

    def forward(self, x):

        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input, got {x.shape}"
            )

        if x.shape[1:] != (self.seq_len, self.c_in):
            raise ValueError(
                f"Unexpected input shape: {x.shape}"
            )

        # Benchmark: [B, L, C]
        # ModernTCN: [B, C, L]

        x = x.transpose(1, 2).contiguous()

        y = self.model(x)

        # ModernTCN: [B, C, H]
        # Benchmark: [B, H, C]

        y = y.transpose(1, 2).contiguous()

        expected_shape = (
            x.shape[0],
            self.pred_len,
            self.c_in
        )

        if y.shape != expected_shape:
            raise RuntimeError(
                f"Expected {expected_shape}, got {y.shape}"
            )

        return y

def build_student_model(
    seq_len: int,
    pred_len: int,
    c_in: int,
    hyperparams: dict
) -> nn.Module:

    return ModernTCNAdapter(
        seq_len=seq_len,
        pred_len=pred_len,
        c_in=c_in,
        hyperparams=hyperparams
    )