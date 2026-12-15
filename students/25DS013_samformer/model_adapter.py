"""
Thin adapter around the pinned upstream SAMformer (STU-004).

Upstream: https://github.com/romilbert/samformer @ 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
Entry file: samformer_pytorch/samformer/samformer.py (SAMFormerArchitecture) and
            samformer_pytorch/samformer/utils/sam.py (two-step SAM optimizer wrapper).

The adapter exposes the benchmark contract  [B, L, C] -> [B, H, C]  (float32). The upstream
network works on channel-first tensors [B, C, L] and returns [B, C, H] when
``flatten_output=False``; this wrapper only handles the transposes. No ``src.models`` import.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
from torch import nn

PINNED_REPO_URL = "https://github.com/romilbert/samformer"
PINNED_COMMIT = "71f10eaa696f2a098798779ee14b6ecd6b69bcd9"

_REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = _REPO_ROOT / "baselines" / "SAMformer"
_UPSTREAM_PKG_PARENT = UPSTREAM_DIR / "samformer_pytorch"

_CACHE: Dict[str, Any] = {}


def verify_upstream_commit() -> str:
    """Return upstream HEAD and raise if it is not the exact pinned 40-char commit."""
    if not UPSTREAM_DIR.is_dir():
        raise FileNotFoundError(
            f"Upstream repository not found at {UPSTREAM_DIR}. Run (see README.md):\n"
            f"  git clone {PINNED_REPO_URL} baselines/SAMformer\n"
            f"  git -C baselines/SAMformer checkout {PINNED_COMMIT}"
        )
    proc = subprocess.run(
        ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    )
    head = proc.stdout.strip().lower()
    if proc.returncode != 0 or head != PINNED_COMMIT:
        raise RuntimeError(
            f"baselines/SAMformer is at {head or 'unknown'} but the pinned commit is {PINNED_COMMIT}. "
            f"Run: git -C baselines/SAMformer checkout {PINNED_COMMIT}"
        )
    return head


def _load_upstream() -> Dict[str, Any]:
    """Import the upstream architecture and SAM optimizer with an isolated, temporary sys.path entry."""
    if _CACHE:
        return _CACHE
    if not _UPSTREAM_PKG_PARENT.is_dir():
        raise FileNotFoundError(f"Missing upstream package directory: {_UPSTREAM_PKG_PARENT}")
    entry = str(_UPSTREAM_PKG_PARENT)
    sys.path.insert(0, entry)
    try:
        from samformer.samformer import SAMFormerArchitecture  # type: ignore
        from samformer.utils.sam import SAM  # type: ignore
    finally:
        try:
            sys.path.remove(entry)
        except ValueError:
            pass
    _CACHE["arch"] = SAMFormerArchitecture
    _CACHE["sam"] = SAM
    return _CACHE


class SAMformerAdapter(nn.Module):
    """[B, L, C] -> [B, H, C] wrapper around upstream ``SAMFormerArchitecture``."""

    def __init__(self, seq_len: int, pred_len: int, c_in: int, hid_dim: int = 16, use_revin: bool = True) -> None:
        super().__init__()
        arch_cls = _load_upstream()["arch"]
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.c_in = int(c_in)
        self.net = arch_cls(
            num_channels=self.c_in,
            seq_len=self.seq_len,
            hid_dim=int(hid_dim),
            pred_horizon=self.pred_len,
            use_revin=bool(use_revin),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.c_in:
            raise ValueError(
                f"Expected input [B, {self.seq_len}, {self.c_in}], got {tuple(x.shape)}."
            )
        out = self.net(x.transpose(1, 2), flatten_output=False)  # [B, C, H]
        return out.transpose(1, 2).contiguous()  # [B, H, C]


def build_student_model(seq_len: int, pred_len: int, c_in: int, hyperparams: Optional[Dict[str, Any]] = None) -> nn.Module:
    """Build the SAMformer baseline as an ``nn.Module`` mapping [B, L, C] -> [B, H, C] (float32)."""
    hp = dict(hyperparams or {})
    model = SAMformerAdapter(
        seq_len=seq_len,
        pred_len=pred_len,
        c_in=c_in,
        hid_dim=int(hp.get("hid_dim", 16)),
        use_revin=bool(hp.get("use_revin", True)),
    )
    return model.float()


def build_sam_optimizer(params: Iterable[torch.nn.Parameter], hyperparams: Optional[Dict[str, Any]] = None):
    """
    Upstream two-step SAM wrapper with an AdamW base optimizer (benchmark rule: AdamW; SPEC-009 section 2).
    Use ``first_step`` / ``second_step`` of the returned optimizer.
    """
    hp = dict(hyperparams or {})
    sam_cls = _load_upstream()["sam"]
    return sam_cls(
        params,
        base_optimizer=torch.optim.AdamW,
        rho=float(hp.get("rho", 0.5)),
        adaptive=bool(hp.get("sam_adaptive", False)),
        lr=float(hp.get("lr", 1e-3)),
        weight_decay=float(hp.get("weight_decay", 1e-5)),
    )


__all__ = [
    "PINNED_REPO_URL",
    "PINNED_COMMIT",
    "SAMformerAdapter",
    "build_student_model",
    "build_sam_optimizer",
    "verify_upstream_commit",
]
