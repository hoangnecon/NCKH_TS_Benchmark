"""
Independent dataset pipeline for itransformer (STU-002, SPEC-009 §1 & SPEC-010 §4).

Requirements:
  - Load CSV/TXT/NPZ, apply chronological splits (ETT: 12/4/4 mo; custom_70_10_20 with
    border1s=[0, n_train - L, T - n_test - L], border2s=[n_train, n_train + n_val, T]).
  - Impute NaNs causally isolated at train_end (never bfill across or within val/test).
  - Fit StandardScaler (ddof=0) on train [0 : train_end] only; cast windows to float32.
  - Honor batch_size dynamically; set shuffle=False and drop_last=False on val/test;
    set RandomSampler + torch.Generator(seed) on train.
  - Only src.datasets.registry and src.utils.seed may be imported from src/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from torch.utils.data import DataLoader


def build_student_dataloaders(
    data_dir: str | Path,
    dataset_name: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 64,
    seed: int = 2026,
    manifest_path: Optional[str | Path] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Return `(train_loader, val_loader, test_loader, provenance_info)`.

    Required keys in `provenance_info`:
      dataset_key, file_name, sha256, split_type, total_rows, c_in, columns,
      nan_count_before_fill, nan_policy, border1s, border2s, scaler_fit_slice,
      train_windows, val_windows, test_windows, val_drop_last (False), test_drop_last (False).
    """
    raise NotImplementedError("Implement build_student_dataloaders() per SPEC-009 §1 & SPEC-010 §4.")
