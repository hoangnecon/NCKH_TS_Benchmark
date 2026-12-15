"""
Independent data pipeline for the K25 baseline benchmark (STU-004, SAMformer).

Implements SPEC-009 section 1 from scratch:
  * file loading (.csv / headerless .txt / .npz) with timestamp-column filtering,
  * chronological split borders (ett_hour / ett_minute / custom_70_10_20),
  * causal, split-isolated NaN imputation (never dropna, never bfill across splits),
  * train-only StandardScaler (ddof=0, zero-variance guard) cast to float32,
  * sliding windows with zero label overlap, and the required DataLoader settings.

Only ``src.datasets.registry`` and ``src.utils.seed`` are imported from ``src/``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.registry import DATASET_REGISTRY, canonicalize_dataset_key  # noqa: E402
from src.utils.seed import make_torch_generator, seed_worker  # noqa: E402

PathLike = Union[str, Path]

_TIME_COLUMN_NAMES = {"date", "datetime", "timestamp", "time", "unnamed: 0"}

NAN_POLICY = (
    "inf->NaN; train slice [0:train_end]: ffill -> bfill (bounded inside train) -> 0.0; "
    "post-train slice [train_end:T]: causal ffill seeded from last imputed train row "
    "(fallback train column means); no bfill across/inside val/test; no dropna"
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_data_file(data_dir: Path, key: str) -> Path:
    spec = DATASET_REGISTRY[key]
    for name in spec.candidates:
        p = data_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No data file for dataset '{key}' in {data_dir}. Looked for: {list(spec.candidates)}. "
        "Download it following data/README.md."
    )


def _load_raw_array(path: Path) -> Tuple[np.ndarray, List[str]]:
    """Load a raw file into a float64 [T, C] array and its column names (no row is ever dropped)."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path) as npz:
            arr = np.asarray(npz["data"], dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            raise ValueError(f"{path.name}: expected a 2D array, got shape {arr.shape}.")
        cols = [f"ch_{i}" for i in range(arr.shape[1])]
        return arr, cols

    if suffix == ".txt":
        df = pd.read_csv(path, header=None, encoding="utf-8")
        df = df.apply(pd.to_numeric, errors="coerce")
        cols = [f"ch_{i}" for i in range(df.shape[1])]
        return df.to_numpy(dtype=np.float64), cols

    # .csv (header row; first-level timestamp/index columns are dropped)
    df = pd.read_csv(path, encoding="utf-8")
    keep = [c for c in df.columns if str(c).strip().lower() not in _TIME_COLUMN_NAMES]
    df = df[keep]
    df = df.select_dtypes(include=[np.number])
    if df.shape[1] == 0:
        raise ValueError(f"{path.name}: no numeric feature columns found after dropping time columns.")
    cols = [str(c) for c in df.columns]
    return df.to_numpy(dtype=np.float64), cols


def _split_borders(split_type: str, total_rows: int, seq_len: int) -> Tuple[List[int], List[int]]:
    L = int(seq_len)
    if split_type == "ett_hour":
        return [0, 8640 - L, 11520 - L], [8640, 11520, 14400]
    if split_type == "ett_minute":
        return [0, 34560 - L, 46080 - L], [34560, 46080, 57600]
    if split_type == "custom_70_10_20":
        T = int(total_rows)
        n_train = int(0.7 * T)
        n_test = int(0.2 * T)
        n_val = T - n_train - n_test
        return [0, n_train - L, T - n_test - L], [n_train, n_train + n_val, T]
    raise ValueError(f"Unknown split_type {split_type!r}.")


def _impute_causal(arr: np.ndarray, train_end: int) -> np.ndarray:
    """
    Split-isolated causal imputation (SPEC-009 section 1.3). Returns a float64 array with no NaN.
    """
    total = arr.shape[0]
    train = pd.DataFrame(arr[:train_end])
    train = train.ffill().bfill().fillna(0.0)  # bfill is bounded strictly inside [0:train_end]

    if train_end >= total:
        return train.to_numpy(dtype=np.float64)

    train_means = train.mean(axis=0)
    post = pd.DataFrame(arr[train_end:])
    seeded = pd.concat([train.iloc[[-1]], post], ignore_index=True)
    seeded = seeded.ffill()  # strictly causal, seeded from the last imputed training row
    post_filled = seeded.iloc[1:].reset_index(drop=True)
    post_filled = post_filled.fillna(train_means)  # defensive fallback; should be a no-op
    out = np.concatenate([train.to_numpy(dtype=np.float64), post_filled.to_numpy(dtype=np.float64)], axis=0)
    return out


class _WindowDataset(Dataset):
    """Sliding-window dataset over one split slice S: item i -> (S[i:i+L], S[i+L:i+L+H])."""

    def __init__(self, slice_f32: np.ndarray, seq_len: int, pred_len: int) -> None:
        self.data = torch.from_numpy(np.ascontiguousarray(slice_f32, dtype=np.float32))
        self.L = int(seq_len)
        self.H = int(pred_len)
        self.n_windows = int(self.data.shape[0]) - self.L - self.H + 1
        if self.n_windows <= 0:
            raise ValueError(
                f"Split slice of length {self.data.shape[0]} is too short for L={self.L}, H={self.H}."
            )

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.n_windows:
            raise IndexError(idx)
        x = self.data[idx : idx + self.L]
        y = self.data[idx + self.L : idx + self.L + self.H]
        return x, y


def _verify_against_manifest(
    manifest_path: Path, key: str, sha256: str, total_rows: int, c_in: int, nan_count: int
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest.get("datasets", {}).get(key)
    if entry is None:
        raise ValueError(f"Dataset '{key}' is not listed in {manifest_path.name}.")
    if str(entry.get("sha256", "")).lower() != sha256:
        raise ValueError(
            f"SHA-256 mismatch for '{key}': file={sha256[:12]}... manifest={str(entry.get('sha256'))[:12]}... "
            "Re-download the file (see data/README.md)."
        )
    if entry.get("rows") is not None and int(entry["rows"]) != int(total_rows):
        raise ValueError(f"Row count mismatch for '{key}': file={total_rows} manifest={entry['rows']}.")
    if entry.get("c_in") is not None and int(entry["c_in"]) != int(c_in):
        raise ValueError(f"Channel count mismatch for '{key}': file={c_in} manifest={entry['c_in']}.")
    nan_match = (
        entry.get("nan_count_before_fill") is None or int(entry["nan_count_before_fill"]) == int(nan_count)
    )
    return {"manifest_verified": True, "manifest_nan_count_match": bool(nan_match)}


# --------------------------------------------------------------------------- #
# Public API (SPEC-010 section 4)
# --------------------------------------------------------------------------- #
def build_student_dataloaders(
    data_dir: PathLike,
    dataset_name: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 64,
    seed: int = 2026,
    manifest_path: Optional[PathLike] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Build (train_loader, val_loader, test_loader, info) following SPEC-009 section 1."""
    data_dir = Path(data_dir)
    key = canonicalize_dataset_key(dataset_name)
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unregistered dataset '{dataset_name}' (resolved key '{key}').")
    spec = DATASET_REGISTRY[key]
    L, H, bs = int(seq_len), int(pred_len), int(batch_size)
    if bs <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    path = _resolve_data_file(data_dir, key)
    sha256 = _sha256_of_file(path)

    arr, columns = _load_raw_array(path)
    total_rows, c_in = int(arr.shape[0]), int(arr.shape[1])

    arr = np.where(np.isfinite(arr), arr, np.nan)  # +-Inf -> NaN
    nan_count_before_fill = int(np.isnan(arr).sum())

    manifest_info: Dict[str, Any] = {"manifest_verified": False, "manifest_nan_count_match": None}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest_info = _verify_against_manifest(
            Path(manifest_path), key, sha256, total_rows, c_in, nan_count_before_fill
        )

    border1s, border2s = _split_borders(spec.split_type, total_rows, L)
    train_end = int(border2s[0])

    filled = _impute_causal(arr, train_end)
    if not np.isfinite(filled).all():
        raise RuntimeError("Non-finite values remain after imputation.")

    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(filled[border1s[0] : border2s[0]])  # train-only fit, ddof=0 (sklearn default)
    scaler.scale_ = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    scaled = scaler.transform(filled).astype(np.float32)

    datasets: List[_WindowDataset] = []
    for b1, b2 in zip(border1s, border2s):
        datasets.append(_WindowDataset(scaled[b1:b2], L, H))
    train_ds, val_ds, test_ds = datasets

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        drop_last=bool(len(train_ds) >= bs),
        generator=make_torch_generator(int(seed)),
        num_workers=0,
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, drop_last=False, num_workers=0)

    info: Dict[str, Any] = {
        "dataset_key": key,
        "file_name": path.name,
        "sha256": sha256,
        "split_type": spec.split_type,
        "total_rows": total_rows,
        "c_in": c_in,
        "columns": list(columns),
        "nan_count_before_fill": nan_count_before_fill,
        "nan_policy": NAN_POLICY,
        "border1s": [int(v) for v in border1s],
        "border2s": [int(v) for v in border2s],
        "scaler_fit_slice": [int(border1s[0]), int(border2s[0])],
        "train_windows": int(len(train_ds)),
        "val_windows": int(len(val_ds)),
        "test_windows": int(len(test_ds)),
        "val_drop_last": False,
        "test_drop_last": False,
        "seq_len": L,
        "pred_len": H,
        "batch_size": bs,
        "seed": int(seed),
        "scaler": {"type": "StandardScaler", "ddof": 0, "fit_rows": int(border2s[0] - border1s[0])},
        "train_drop_last": bool(len(train_ds) >= bs),
    }
    info.update(manifest_info)
    return train_loader, val_loader, test_loader, info


__all__ = ["build_student_dataloaders"]
