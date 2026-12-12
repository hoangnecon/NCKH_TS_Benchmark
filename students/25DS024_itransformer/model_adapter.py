"""
Model adapter wrapping upstream iTransformer (STU-002, SPEC-010 §4).

Requirements:
  - Clone https://github.com/thuml/iTransformer at commit c2426e68ca13f74aaec08045c5c724d8ad328124 (entry file: model/iTransformer.py).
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
