"""
Model adapter wrapping upstream PatchTST (STU-001, SPEC-010 §4).

Requirements:
  - Clone https://github.com/yuqinie98/PatchTST at exact commit
    204c21efe0b39603ad6e2ca640ef5896646ab1a9 (entry file: PatchTST_supervised/models/PatchTST.py).
  - Wrap upstream Model to accept [B, seq_len, c_in] and return [B, pred_len, c_in] (float32).
  - Provide deterministic parameter count and MACs profiling helpers.
"""

from __future__ import annotations

import copy
import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]

BASELINE_REPO_URL = "https://github.com/yuqinie98/PatchTST"
BASELINE_REPO_COMMIT = "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
BASELINE_PATH = REPO_ROOT / "baselines" / "PatchTST"
SOURCE_PATH = BASELINE_PATH / "PatchTST_supervised"

# Paper ETTh1 defaults (Nie et al., ICLR 2023; baselines/PatchTST/PatchTST_supervised/scripts/PatchTST/etth1.sh)
DEFAULT_MODEL_HYPERPARAMS: Dict[str, Any] = {
    "patch_len": 16,
    "stride": 8,
    "padding_patch": "end",
    "e_layers": 3,
    "n_heads": 4,
    "d_model": 16,
    "d_ff": 128,
    "dropout": 0.3,
    "fc_dropout": 0.3,
    "head_dropout": 0.0,
    "revin": True,
    "affine": False,
    "subtract_last": False,
    "decomposition": False,
    "kernel_size": 25,
    "individual": False,
}


def resolve_model_hyperparams(hyperparams: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Merge user overrides onto approved PatchTST defaults and validate key invariants."""
    cfg = copy.deepcopy(DEFAULT_MODEL_HYPERPARAMS)
    if hyperparams is not None:
        for key in cfg:
            if key in hyperparams and hyperparams[key] is not None:
                cfg[key] = copy.deepcopy(hyperparams[key])

    if int(cfg["d_model"]) <= 0 or int(cfg["n_heads"]) <= 0:
        raise ValueError(f"d_model ({cfg['d_model']}) and n_heads ({cfg['n_heads']}) must be positive.")
    if int(cfg["d_model"]) % int(cfg["n_heads"]) != 0:
        raise ValueError(
            f"d_model ({cfg['d_model']}) must be divisible by n_heads ({cfg['n_heads']})."
        )
    if int(cfg["patch_len"]) <= 0 or int(cfg["stride"]) <= 0:
        raise ValueError(f"patch_len ({cfg['patch_len']}) and stride ({cfg['stride']}) must be positive.")
    if int(cfg["e_layers"]) <= 0 or int(cfg["d_ff"]) <= 0:
        raise ValueError(f"e_layers ({cfg['e_layers']}) and d_ff ({cfg['d_ff']}) must be positive.")
    if int(cfg["kernel_size"]) <= 0:
        raise ValueError(f"kernel_size ({cfg['kernel_size']}) must be positive.")
    return cfg


def verify_upstream_repo(baseline_path: Path = BASELINE_PATH) -> Path:
    """Verify that baselines/PatchTST exists, matches pinned 40-char commit, and is clean."""
    source_path = baseline_path / "PatchTST_supervised"
    model_file = source_path / "models" / "PatchTST.py"
    if not model_file.is_file():
        raise FileNotFoundError(
            f"Upstream PatchTST entry file not found: {model_file}. "
            f"Clone {BASELINE_REPO_URL} into baselines/PatchTST and checkout {BASELINE_REPO_COMMIT}."
        )

    actual_commit = subprocess.check_output(
        ["git", "-C", str(baseline_path), "rev-parse", "HEAD"],
        text=True,
    ).strip().lower()
    if actual_commit != BASELINE_REPO_COMMIT:
        raise RuntimeError(
            f"Upstream PatchTST commit mismatch: got {actual_commit!r}, "
            f"expected {BASELINE_REPO_COMMIT!r}."
        )

    diff_proc = subprocess.run(
        ["git", "-C", str(baseline_path), "diff", "HEAD", "--quiet"],
        check=False,
    )
    if diff_proc.returncode != 0:
        raise RuntimeError(
            f"Upstream PatchTST repository at {baseline_path} has uncommitted modifications."
        )
    return model_file


_CACHED_UPSTREAM_MODEL = None


def load_upstream_patchtst_class():
    """Import upstream PatchTST Model class directly from the verified pinned checkout with isolated sys.path."""
    global _CACHED_UPSTREAM_MODEL
    model_file = verify_upstream_repo(BASELINE_PATH)
    if _CACHED_UPSTREAM_MODEL is not None:
        return _CACHED_UPSTREAM_MODEL

    src_str = str(SOURCE_PATH)
    saved_sys_path = list(sys.path)
    saved_modules = {
        k: sys.modules.pop(k)
        for k in list(sys.modules.keys())
        if k in ("models", "layers") or k.startswith("models.") or k.startswith("layers.")
    }
    try:
        sys.path.insert(0, src_str)
        module = importlib.import_module("models.PatchTST")
        loaded_file = Path(module.__file__).resolve()
        if loaded_file != model_file.resolve():
            raise ImportError(
                f"PatchTST imported from unexpected path {loaded_file} (expected {model_file.resolve()})."
            )
        upstream_cls = module.Model
    finally:
        sys.path[:] = saved_sys_path
        for k in list(sys.modules.keys()):
            if k in ("models", "layers") or k.startswith("models.") or k.startswith("layers."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)

    _CACHED_UPSTREAM_MODEL = upstream_cls
    return _CACHED_UPSTREAM_MODEL


class PatchTSTAdapter(nn.Module):
    """Benchmark-compliant wrapper around upstream PatchTST ([B, L, C] -> [B, H, C])."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        c_in: int,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.c_in = int(c_in)
        self.hyperparams = resolve_model_hyperparams(hyperparams)

        if self.seq_len < int(self.hyperparams["patch_len"]):
            raise ValueError(
                f"seq_len ({self.seq_len}) must be >= patch_len ({self.hyperparams['patch_len']})."
            )

        configs = SimpleNamespace(
            enc_in=self.c_in,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            e_layers=int(self.hyperparams["e_layers"]),
            n_heads=int(self.hyperparams["n_heads"]),
            d_model=int(self.hyperparams["d_model"]),
            d_ff=int(self.hyperparams["d_ff"]),
            dropout=float(self.hyperparams["dropout"]),
            fc_dropout=float(self.hyperparams["fc_dropout"]),
            head_dropout=float(self.hyperparams["head_dropout"]),
            individual=bool(self.hyperparams["individual"]),
            patch_len=int(self.hyperparams["patch_len"]),
            stride=int(self.hyperparams["stride"]),
            padding_patch=self.hyperparams["padding_patch"],
            revin=bool(self.hyperparams["revin"]),
            affine=bool(self.hyperparams["affine"]),
            subtract_last=bool(self.hyperparams["subtract_last"]),
            decomposition=bool(self.hyperparams["decomposition"]),
            kernel_size=int(self.hyperparams["kernel_size"]),
        )

        upstream_cls = load_upstream_patchtst_class()
        self.model = upstream_cls(configs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input [B, L, C], got shape {tuple(x.shape)}.")
        if x.shape[1] != self.seq_len or x.shape[2] != self.c_in:
            raise ValueError(
                f"Expected input trailing shape ({self.seq_len}, {self.c_in}), "
                f"got {tuple(x.shape[1:])}."
            )

        y = self.model(x)
        expected_shape = (x.shape[0], self.pred_len, self.c_in)
        if tuple(y.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected PatchTST output shape {tuple(y.shape)}, expected {expected_shape}."
            )
        return y


def build_student_model(
    seq_len: int,
    pred_len: int,
    c_in: int,
    hyperparams: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Instantiate and return PatchTSTAdapter mapping [B, seq_len, c_in] -> [B, pred_len, c_in]."""
    return PatchTSTAdapter(
        seq_len=seq_len,
        pred_len=pred_len,
        c_in=c_in,
        hyperparams=hyperparams,
    )


def count_parameters(model: nn.Module) -> int:
    """Count total parameters in the model."""
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def count_model_macs(
    model: nn.Module,
    seq_len: int,
    c_in: int,
    device: torch.device | str,
) -> int:
    """
    Estimate forward-pass MACs for batch_size=1 via forward hooks on Linear, Conv1d,
    and upstream _ScaledDotProductAttention (Q@K and Attn@V matmuls).
    """
    total_macs = 0
    handles = []

    def _hook_linear(module: nn.Linear, _inputs: Any, output: torch.Tensor) -> None:
        nonlocal total_macs
        total_macs += int(output.numel()) * int(module.in_features)

    def _hook_conv1d(module: nn.Conv1d, _inputs: Any, output: torch.Tensor) -> None:
        nonlocal total_macs
        ops = (int(module.in_channels) // int(module.groups)) * int(module.kernel_size[0])
        total_macs += int(output.numel()) * ops

    def _hook_sdp_attn(_module: nn.Module, inputs: Any, _output: Any) -> None:
        nonlocal total_macs
        if len(inputs) >= 3:
            q, k, v = inputs[0], inputs[1], inputs[2]
            # q: [B_eff, H, Q, d_k], k: [B_eff, H, d_k, K], v: [B_eff, H, K, d_v]
            b_eff, n_heads, q_len, d_k = q.shape
            k_len = k.shape[-1]
            d_v = v.shape[-1]
            total_macs += int(b_eff) * int(n_heads) * int(q_len) * int(k_len) * (int(d_k) + int(d_v))

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(_hook_linear))
        elif isinstance(mod, nn.Conv1d):
            handles.append(mod.register_forward_hook(_hook_conv1d))
        elif type(mod).__name__ == "_ScaledDotProductAttention":
            handles.append(mod.register_forward_hook(_hook_sdp_attn))

    was_training = model.training
    try:
        model.eval()
        dummy = torch.zeros(1, int(seq_len), int(c_in), dtype=torch.float32, device=device)
        model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return int(total_macs)
