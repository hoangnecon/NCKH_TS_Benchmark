"""
Independent dataset pipeline for PatchTST (STU-001, SPEC-009 §1 & SPEC-010 §4).

Contract:
  - Load CSV (UTF-8, drop timestamp/index cols), headerless TXT (ch_0..ch_{C-1}),
    or NPZ (npz["data"], slice [:, :, 0] if 3D).
  - Replace +/-Inf with NaN and record nan_count_before_fill prior to imputation.
    Never call dropna().
  - Apply exact chronological split borders (ett_hour, ett_minute, custom_70_10_20).
  - Apply causal, split-isolated NaN imputation at train_end = border2s[0]:
      * [0 : train_end]: ffill -> bfill (within train only) -> 0.0
      * [train_end : T]: causal ffill seeded from arr[train_end - 1], fallback to train mean
        (never bfill across or inside val/test).
  - Fit sklearn StandardScaler (ddof=0) on [0 : train_end] only, guard scale_ == 0 -> 1.0,
    transform full array, and cast to float32.
  - Build sliding windows (seq_x, seq_y) with zero label_len overlap.
  - DataLoaders:
      * train_loader: RandomSampler with make_torch_generator(seed),
        drop_last=(len(train_ds) >= batch_size), num_workers=0.
      * val_loader / test_loader: shuffle=False, drop_last=False, num_workers=0.
  - Only src.datasets.registry and src.utils.seed are imported from src/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src.datasets.registry import DATASET_REGISTRY, canonicalize_dataset_key
from src.utils.seed import make_torch_generator, seed_worker

TIME_AND_INDEX_COLUMNS = frozenset({
    "date",
    "datetime",
    "timestamp",
    "time",
    "unnamed: 0",
})


class SlidingWindowDataset(Dataset):
    """Contiguous float32 sliding-window forecasting dataset with zero label_len overlap."""

    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int) -> None:
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError(f"seq_len ({seq_len}) and pred_len ({pred_len}) must be positive.")
        self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_start = index
        x_end = x_start + self.seq_len
        y_start = x_end
        y_end = y_start + self.pred_len
        return self.data[x_start:x_end], self.data[y_start:y_end]


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def load_raw_dataframe(path: Path) -> pd.DataFrame:
    """Load raw CSV, headerless TXT, or NPZ file into a float64 DataFrame (Inf -> NaN)."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8")
        drop_cols = [
            col for col in df.columns
            if str(col).strip().lower() in TIME_AND_INDEX_COLUMNS
        ]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.select_dtypes(include=[np.number])
    elif suffix == ".txt":
        df = pd.read_csv(path, header=None)
        df.columns = [f"ch_{i}" for i in range(df.shape[1])]
    elif suffix == ".npz":
        with np.load(path) as npz:
            if "data" not in npz:
                raise KeyError(f"NPZ file {path.name} missing required 'data' array.")
            arr = npz["data"]
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array from NPZ (or 3D sliceable to 2D), got ndim={arr.ndim}.")
        df = pd.DataFrame(arr, columns=[f"ch_{i}" for i in range(arr.shape[1])])
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}' for {path}.")

    if df.empty or df.shape[1] == 0:
        raise ValueError(f"Dataset {path} contains no numeric feature columns or zero rows.")

    df = df.astype(np.float64)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def compute_split_borders(
    total_rows: int,
    seq_len: int,
    split_type: str,
) -> Tuple[List[int], List[int]]:
    """Compute exact chronological [border1s, border2s] per SPEC-009 §1."""
    if split_type == "ett_hour":
        border1s = [0, 8640 - seq_len, 11520 - seq_len]
        border2s = [8640, 11520, 14400]
    elif split_type == "ett_minute":
        border1s = [0, 34560 - seq_len, 46080 - seq_len]
        border2s = [34560, 46080, 57600]
    elif split_type == "custom_70_10_20":
        n_train = int(0.7 * total_rows)
        n_test = int(0.2 * total_rows)
        n_val = total_rows - n_train - n_test
        border1s = [0, n_train - seq_len, total_rows - n_test - seq_len]
        border2s = [n_train, n_train + n_val, total_rows]
    else:
        raise ValueError(f"Unsupported split_type: {split_type!r}")

    if min(border1s) < 0 or max(border2s) > total_rows or border2s[0] <= 0:
        raise ValueError(
            f"Invalid split boundaries for total_rows={total_rows}, seq_len={seq_len}, "
            f"split_type={split_type!r}: border1s={border1s}, border2s={border2s}."
        )
    return border1s, border2s


def impute_and_scale(df: pd.DataFrame, train_end: int) -> np.ndarray:
    """
    Causal, split-isolated NaN imputation followed by train-only StandardScaler (ddof=0).

    - [0 : train_end]: ffill -> bfill (strictly inside train) -> 0.0
    - [train_end : T]: causal ffill seeded from imputed train_df.iloc[-1], fallback to train mean
    - StandardScaler fitted exclusively on [0 : train_end], with scale_ == 0 -> 1.0
    """
    train_df = df.iloc[:train_end].copy()
    post_train_df = df.iloc[train_end:].copy()

    # 1. Impute training partition strictly inside [0 : train_end]
    train_df = train_df.ffill().bfill().fillna(0.0)
    train_means = train_df.mean(axis=0).fillna(0.0)

    # 2. Impute post-training partition strictly causally (never bfill)
    if len(post_train_df) > 0:
        seeded = pd.concat([train_df.iloc[[-1]], post_train_df], ignore_index=True)
        post_train_df = seeded.ffill().iloc[1:].fillna(train_means)
        full_df = pd.concat([train_df, post_train_df], ignore_index=True)
    else:
        full_df = train_df

    # 3. Fit StandardScaler (ddof=0) on train only; guard zero-variance columns
    train_arr = train_df.to_numpy(dtype=np.float64)
    full_arr = full_df.to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    scaler.fit(train_arr)
    scaler.scale_[scaler.scale_ == 0.0] = 1.0

    scaled = scaler.transform(full_arr).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite (NaN/Inf) values remain after imputation and scaling.")
    return scaled


def _resolve_manifest_entry(
    manifest_path: Optional[str | Path],
    dataset_key: str,
) -> Optional[Dict[str, Any]]:
    if manifest_path is None:
        return None
    mpath = Path(manifest_path)
    if not mpath.is_file():
        return None
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    datasets_map = manifest.get("datasets", manifest) if isinstance(manifest, dict) else {}
    if not isinstance(datasets_map, dict):
        return None
    entry = datasets_map.get(dataset_key)
    return entry if isinstance(entry, dict) else None


def build_student_dataloaders(
    data_dir: str | Path,
    dataset_name: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 64,
    seed: int = 2026,
    manifest_path: Optional[str | Path] = None,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Build deterministic PyTorch DataLoaders and provenance dictionary per SPEC-009 §1.

    Returns:
      `(train_loader, val_loader, test_loader, provenance_info)`
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    data_root = Path(data_dir)
    dataset_key = canonicalize_dataset_key(dataset_name)
    if dataset_key not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset {dataset_name!r} (canonical={dataset_key!r}). "
            f"Registered: {sorted(DATASET_REGISTRY.keys())}."
        )
    spec = DATASET_REGISTRY[dataset_key]

    manifest_entry = _resolve_manifest_entry(manifest_path, dataset_key)

    candidates: List[str] = []
    if manifest_entry is not None and manifest_entry.get("file_name"):
        candidates.append(str(manifest_entry["file_name"]))
    for cand in spec.candidates:
        if cand not in candidates:
            candidates.append(cand)

    data_path: Optional[Path] = None
    for fname in candidates:
        candidate = data_root / fname
        if candidate.is_file():
            data_path = candidate
            break
    if data_path is None:
        raise FileNotFoundError(
            f"Dataset file for {dataset_key!r} not found in {data_root}. Tried: {candidates}."
        )

    sha256 = compute_file_sha256(data_path)
    manifest_verified = False
    if manifest_entry is not None and manifest_entry.get("sha256"):
        expected_sha = str(manifest_entry["sha256"]).strip().lower()
        if sha256 != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {dataset_key!r} ({data_path.name}): "
                f"actual={sha256} vs manifest={expected_sha}."
            )
        manifest_verified = True

    df = load_raw_dataframe(data_path)
    total_rows = int(len(df))
    c_in = int(df.shape[1])
    columns = [str(col) for col in df.columns.tolist()]
    nan_count_before_fill = int(df.isna().sum().sum())

    border1s, border2s = compute_split_borders(
        total_rows=total_rows,
        seq_len=seq_len,
        split_type=spec.split_type,
    )
    train_end = border2s[0]

    scaled_data = impute_and_scale(df, train_end=train_end)

    train_ds = SlidingWindowDataset(scaled_data[border1s[0]:border2s[0]], seq_len=seq_len, pred_len=pred_len)
    val_ds = SlidingWindowDataset(scaled_data[border1s[1]:border2s[1]], seq_len=seq_len, pred_len=pred_len)
    test_ds = SlidingWindowDataset(scaled_data[border1s[2]:border2s[2]], seq_len=seq_len, pred_len=pred_len)

    if min(len(train_ds), len(val_ds), len(test_ds)) == 0:
        raise ValueError(
            f"Empty sliding-window split for {dataset_key!r} (L={seq_len}, H={pred_len}): "
            f"windows=(tr={len(train_ds)}, va={len(val_ds)}, te={len(test_ds)})."
        )

    worker_init = seed_worker if num_workers > 0 else None
    train_gen = make_torch_generator(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=RandomSampler(train_ds, generator=train_gen),
        drop_last=(len(train_ds) >= batch_size),
        num_workers=num_workers,
        worker_init_fn=worker_init,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=worker_init,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=worker_init,
    )

    provenance_info: Dict[str, Any] = {
        "dataset_key": dataset_key,
        "file_name": data_path.name,
        "sha256": sha256,
        "manifest_verified": manifest_verified,
        "split_type": spec.split_type,
        "total_rows": total_rows,
        "c_in": c_in,
        "columns": columns,
        "nan_count_before_fill": nan_count_before_fill,
        "nan_policy": "train_ffill_bfill_zero;post_train_causal_ffill_train_mean",
        "border1s": border1s,
        "border2s": border2s,
        "scaler_fit_slice": [border1s[0], border2s[0]],
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "val_drop_last": False,
        "test_drop_last": False,
    }
    return train_loader, val_loader, test_loader, provenance_info
