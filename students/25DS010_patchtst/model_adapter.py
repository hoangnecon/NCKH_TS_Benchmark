"""
Model adapter wrapping upstream PatchTST (STU-001, SPEC-010 §4).

Requirements:
  - Clone https://github.com/yuqinie98/PatchTST at commit 204c21efe0b39603ad6e2ca640ef5896646ab1a9 (entry file: PatchTST_supervised/models/PatchTST.py).
  - Wrap the model to accept [B, seq_len, c_in] and return [B, pred_len, c_in] (float32).
"""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn


def build_student_model(
    seq_len: int,
    pred_len: int,
    c_in: int,
    hyperparams: Dict[str, Any],
) -> nn.Module:
    """Instantiate and return an nn.Module mapping [B, seq_len, c_in] -> [B, pred_len, c_in]."""
    raise NotImplementedError("Implement build_student_model() using the checked-out upstream repo.")
