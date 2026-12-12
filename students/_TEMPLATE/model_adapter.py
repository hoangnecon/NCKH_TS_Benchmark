"""
Model adapter wrapping upstream <MODEL_UPPER> (<STU_ID>, SPEC-010 §4).

Requirements:
  - Clone <REPO_URL> at commit <REPO_COMMIT> (entry file: <ENTRY_FILE>).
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
