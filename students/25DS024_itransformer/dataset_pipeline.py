"""
Independent dataset pipeline for iTransformer.
STU-002, SPEC-009 §1 and SPEC-010 §4.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src.datasets.registry import (
    DATASET_REGISTRY,
    canonicalize_dataset_key,
)
from src.utils.seed import make_torch_generator


TIMESTAMP_COLUMNS = {
    "date", "datetime", "timestamp", "time", "unnamed: 0"
}


class WindowDataset(Dataset):
    """Chronological sliding-window dataset."""

    def __init__(self, values: np.ndarray, seq_len: int, pred_len: int):
        self.values = np.asarray(values, dtype=np.float32)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)

        self.n_windows = (
            len(self.values) - self.seq_len - self.pred_len + 1
        )

        if self.n_windows <= 0:
            raise ValueError(
                f"Not enough rows for windows: rows={len(self.values)}, "
                f"seq_len={seq_len}, pred_len={pred_len}"
            )

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, index: int):
        if index < 0 or index >= self.n_windows:
            raise IndexError(index)

        x_start = index
        x_end = x_start + self.seq_len
        y_end = x_end + self.pred_len

        seq_x = torch.from_numpy(self.values[x_start:x_end])
        seq_y = torch.from_numpy(self.values[x_end:y_end])

        return seq_x, seq_y


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _resolve_data_file(
    data_dir: Path,
    dataset_key: str,
) -> Path:
    spec = DATASET_REGISTRY[dataset_key]

    for candidate in spec.candidates:
        path = data_dir / candidate
        if path.is_file():
            return path

    available = sorted(p.name for p in data_dir.iterdir())

    raise FileNotFoundError(
        f"Cannot find dataset {dataset_key}. "
        f"Expected one of {spec.candidates}. "
        f"Available files: {available}"
    )


def _load_csv(path: Path) -> Tuple[np.ndarray, list]:
    df = pd.read_csv(path, encoding="utf-8")

    # Preserve original order and remove timestamp/index columns.
    keep_columns = []

    for column in df.columns:
        if str(column).strip().lower() in TIMESTAMP_COLUMNS:
            continue

        converted = pd.to_numeric(df[column], errors="coerce")

        # Keep numeric columns, including numeric columns that are
        # entirely missing. Reject non-numeric metadata columns.
        if (
            pd.api.types.is_numeric_dtype(df[column])
            or converted.notna().any()
        ):
            df[column] = converted
            keep_columns.append(column)

    if not keep_columns:
        raise ValueError(f"No numeric feature columns found in {path}")

    df = df[keep_columns]

    return (
        df.to_numpy(dtype=np.float64),
        [str(c) for c in keep_columns],
    )


def _load_txt(path: Path) -> Tuple[np.ndarray, list]:
    # Solar raw TXT is headerless and comma-separated.
    df = pd.read_csv(path, header=None, sep=",", encoding="utf-8")

    values = df.to_numpy(dtype=np.float64)
    columns = [f"ch_{i}" for i in range(values.shape[1])]

    return values, columns


def _load_npz(path: Path) -> Tuple[np.ndarray, list]:
    with np.load(path, allow_pickle=False) as archive:
        if "data" not in archive:
            raise KeyError(f"NPZ file has no 'data' array: {path}")

        values = np.asarray(archive["data"])

    if values.ndim == 3:
        values = values[:, :, 0]
    elif values.ndim != 2:
        raise ValueError(
            f"NPZ data must be 2D or 3D, got shape={values.shape}"
        )

    columns = [f"ch_{i}" for i in range(values.shape[1])]

    return values.astype(np.float64), columns


def _load_raw_data(path: Path) -> Tuple[np.ndarray, list, int]:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        values, columns = _load_csv(path)
    elif suffix == ".txt":
        values, columns = _load_txt(path)
    elif suffix == ".npz":
        values, columns = _load_npz(path)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}")

    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(f"Expected 2D data, got {values.shape}")

    # Convert +/-Inf to NaN before counting missing cells.
    values[~np.isfinite(values)] = np.nan
    nan_count_before_fill = int(np.isnan(values).sum())

    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Dataset contains no rows or no features.")

    return values, columns, nan_count_before_fill


def _causal_impute(
    values: np.ndarray,
    train_end: int,
) -> np.ndarray:
    """
    Training:
        ffill -> bfill inside training only -> 0.0

    Validation/test:
        ffill seeded from the last imputed training row.
        Never bfill validation/test.
    """
    df = pd.DataFrame(values, dtype=np.float64)

    train = df.iloc[:train_end].copy()
    post = df.iloc[train_end:].copy()

    train = train.ffill().bfill().fillna(0.0)

    seed_row = train.iloc[-1].to_numpy(dtype=np.float64)

    train_means = (
        train.mean(axis=0)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    seed_row = np.where(
        np.isfinite(seed_row),
        seed_row,
        train_means,
    )

    if len(post) > 0:
        combined = pd.DataFrame(
            np.vstack([
                seed_row,
                post.to_numpy(dtype=np.float64),
            ])
        )

        post_filled = combined.ffill().iloc[1:].to_numpy()

        filled = np.vstack([
            train.to_numpy(),
            post_filled,
        ])
    else:
        filled = train.to_numpy()

    filled = np.nan_to_num(
        filled,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return filled.astype(np.float64)


def _compute_borders(
    split_type: str,
    total_rows: int,
    seq_len: int,
):
    if split_type == "ett_hour":
        border1s = [
            0,
            8640 - seq_len,
            11520 - seq_len,
        ]
        border2s = [8640, 11520, 14400]

    elif split_type == "ett_minute":
        border1s = [
            0,
            34560 - seq_len,
            46080 - seq_len,
        ]
        border2s = [34560, 46080, 57600]

    elif split_type == "custom_70_10_20":
        n_train = int(0.7 * total_rows)
        n_test = int(0.2 * total_rows)
        n_val = total_rows - n_train - n_test

        border1s = [
            0,
            n_train - seq_len,
            total_rows - n_test - seq_len,
        ]

        border2s = [
            n_train,
            n_train + n_val,
            total_rows,
        ]

    else:
        raise ValueError(f"Unsupported split_type: {split_type}")

    for i in range(3):
        if border1s[i] < 0 or border2s[i] > total_rows:
            raise ValueError(
                f"Invalid split borders: {border1s}, {border2s}"
            )

        if border2s[i] - border1s[i] < seq_len:
            raise ValueError(
                f"Split {i} is shorter than seq_len={seq_len}"
            )

    return border1s, border2s


def _verify_manifest(
    manifest_path: Optional[Path],
    dataset_key: str,
    file_name: str,
    actual_sha256: str,
):
    if manifest_path is None or not manifest_path.is_file():
        return None

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    datasets = manifest.get("datasets", {})
    expected = datasets.get(dataset_key)

    if expected is None:
        raise KeyError(
            f"Dataset {dataset_key} is absent from manifest."
        )

    expected_sha256 = expected.get("sha256", "").lower()

    if not expected_sha256:
        raise ValueError(
            f"Missing SHA-256 in manifest for {dataset_key}."
        )

    if actual_sha256.lower() != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {file_name}: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )

    return True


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
    Return:
        train_loader, val_loader, test_loader, provenance_info
    """
    if seq_len <= 0 or pred_len <= 0 or batch_size <= 0:
        raise ValueError("seq_len, pred_len and batch_size must be positive.")

    data_dir = Path(data_dir).expanduser().resolve()

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    dataset_key = canonicalize_dataset_key(dataset_name)

    if dataset_key not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset: {dataset_name}")

    spec = DATASET_REGISTRY[dataset_key]
    file_path = _resolve_data_file(data_dir, dataset_key)

    values, columns, nan_count_before_fill = _load_raw_data(file_path)

    total_rows, c_in = values.shape

    border1s, border2s = _compute_borders(
        spec.split_type,
        total_rows,
        seq_len,
    )

    train_end = border2s[0]

    # Causal, split-isolated imputation.
    imputed = _causal_impute(values, train_end)

    # Fit scaler exclusively on the training interval.
    scaler = StandardScaler()
    scaler.fit(imputed[:train_end])

    # Prevent division by zero for constant features.
    scaler.scale_ = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)

    standardized = scaler.transform(imputed).astype(np.float32)

    datasets = []

    for i in range(3):
        split_values = standardized[
            border1s[i]:border2s[i]
        ]

        datasets.append(
            WindowDataset(split_values, seq_len, pred_len)
        )

    train_ds, val_ds, test_ds = datasets

    train_sampler = RandomSampler(
        train_ds,
        generator=make_torch_generator(seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=0,
        drop_last=(len(train_ds) >= batch_size),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    actual_sha256 = _sha256_file(file_path)

    manifest = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else None
    )

    manifest_verified = _verify_manifest(
        manifest,
        dataset_key,
        file_path.name,
        actual_sha256,
    )

    provenance_info = {
        "dataset_key": dataset_key,
        "canonical_name": spec.canonical_name,
        "file_name": file_path.name,
        "sha256": actual_sha256,
        "manifest_verified": manifest_verified,
        "split_type": spec.split_type,
        "total_rows": total_rows,
        "c_in": c_in,
        "columns": columns,
        "nan_count_before_fill": nan_count_before_fill,
        "nan_policy": (
            "train: ffill->bfill(train only)->0; "
            "val/test: causal ffill seeded from last train row"
        ),
        "border1s": border1s,
        "border2s": border2s,
        "scaler_fit_slice": [0, train_end],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "batch_size": batch_size,
        "seed": seed,
        "train_drop_last": train_loader.drop_last,
        "val_drop_last": val_loader.drop_last,
        "test_drop_last": test_loader.drop_last,
    }

    return train_loader, val_loader, test_loader, provenance_info
