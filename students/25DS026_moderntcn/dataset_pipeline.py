"""
Independent dataset pipeline for moderntcn (STU-003, SPEC-009 §1 & SPEC-010 §4).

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


def make_torch_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


class SlidingWindowDataset(Dataset):

    def __init__(self, data, seq_len, pred_len):
        self.data = torch.from_numpy(data)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return max(
            0,
            len(self.data)
            - self.seq_len
            - self.pred_len
            + 1
        )

    def __getitem__(self, index):

        x_start = index
        x_end = index + self.seq_len

        y_start = x_end
        y_end = y_start + self.pred_len

        seq_x = self.data[x_start:x_end]
        seq_y = self.data[y_start:y_end]

        return seq_x, seq_y


def load_raw_data(path):

    suffix = path.suffix.lower()

    if suffix == ".csv":

        df = pd.read_csv(path, encoding="utf-8")

        time_columns = {
            "date",
            "datetime",
            "timestamp",
            "time",
            "unnamed: 0",
        }

        drop_columns = [
            col for col in df.columns
            if str(col).strip().lower() in time_columns
        ]

        df = df.drop(columns=drop_columns)

        df = df.select_dtypes(include=[np.number])

    elif suffix == ".txt":

        df = pd.read_csv(path, header=None)

        df.columns = [
            f"ch_{i}" for i in range(df.shape[1])
        ]

    elif suffix == ".npz":

        with np.load(path) as npz:
            arr = npz["data"]

        if arr.ndim == 3:
            arr = arr[:, :, 0]

        if arr.ndim != 2:
            raise ValueError("Expected 2D dataset.")

        df = pd.DataFrame(
            arr,
            columns=[
                f"ch_{i}" for i in range(arr.shape[1])
            ],
        )

    else:
        raise ValueError(
            f"Unsupported dataset format: {suffix}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df.astype(np.float64)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df



def get_split_borders(
    total_rows,
    seq_len,
    split_type
):

    if split_type == "ett_hour":

        border1s = [
            0,
            8640 - seq_len,
            11520 - seq_len
        ]

        border2s = [
            8640,
            11520,
            14400
        ]

    elif split_type == "ett_minute":

        border1s = [
            0,
            34560 - seq_len,
            46080 - seq_len
        ]

        border2s = [
            34560,
            46080,
            57600
        ]

    elif split_type == "custom_70_10_20":

        n_train = int(0.7 * total_rows)
        n_test = int(0.2 * total_rows)
        n_val = total_rows - n_train - n_test

        border1s = [
            0,
            n_train - seq_len,
            total_rows - n_test - seq_len
        ]

        border2s = [
            n_train,
            n_train + n_val,
            total_rows
        ]

    else:
        raise ValueError(
            f"Unknown split type: {split_type}"
        )

    if min(border1s) < 0 or max(border2s) > total_rows:
        raise ValueError("Invalid dataset split boundaries.")

    return border1s, border2s  

def preprocess_data(df, train_end):

    train_df = df.iloc[:train_end].copy()

    post_train_df = df.iloc[train_end:].copy()

    # Missing values inside training data.
    train_df = (
        train_df
        .ffill()
        .bfill()
        .fillna(0.0)
    )

    # Seed post-training forward fill with
    # the last imputed training row.
    seeded_post_train = pd.concat(
        [
            train_df.iloc[[-1]],
            post_train_df
        ],
        ignore_index=True
    )

    post_train_df = (
        seeded_post_train
        .ffill()
        .iloc[1:]
        .fillna(train_df.mean())
    )

    full_df = pd.concat(
        [train_df, post_train_df],
        ignore_index=True
    )

    # Fit scaler on training data only.
    scaler = StandardScaler()

    scaler.fit(
        train_df.to_numpy()
    )

    scaler.scale_[scaler.scale_ == 0] = 1.0

    scaled_data = scaler.transform(
        full_df.to_numpy()
    ).astype(np.float32)

    if not np.isfinite(scaled_data).all():
        raise ValueError(
            "Non-finite values remain after preprocessing."
        )

    return scaled_data


def build_student_dataloaders(
    data_dir,
    dataset_name,
    seq_len=96,
    pred_len=96,
    batch_size=64,
    seed=2026,
    manifest_path=None
):

    # 1. Resolve dataset from the canonical registry.
    data_dir = Path(data_dir)

    dataset_key = canonicalize_dataset_key(
        dataset_name
    )

    if dataset_key not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    spec = DATASET_REGISTRY[dataset_key]

    manifest_entry = None

    if manifest_path is not None:
        manifest_path = Path(manifest_path)

        if manifest_path.is_file():
            with manifest_path.open(
                encoding="utf-8"
            ) as f:
                manifest = json.load(f)

            manifest_entry = manifest["datasets"].get(
                dataset_key
            )

            if manifest_entry is None:
                raise ValueError(
                    f"Dataset missing from manifest: {dataset_key}"
                )

    # 2. Locate raw dataset file.
    candidates = list(spec.candidates)

    if manifest_entry is not None:
        candidates.insert(
            0, manifest_entry["file_name"]
        )

    data_path = None

    for filename in candidates:

        candidate = data_dir / filename

        if candidate.is_file():
            data_path = candidate
            break

    if data_path is None:
        raise FileNotFoundError(
            f"Dataset not found: {dataset_name}"
        )

    # 3. Calculate and verify SHA-256.
    hasher = hashlib.sha256()

    with data_path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            hasher.update(chunk)

    sha256 = hasher.hexdigest()

    manifest_verified = False

    if manifest_entry is not None:

        if sha256 != manifest_entry["sha256"]:
            raise ValueError("Dataset SHA-256 mismatch.")

        manifest_verified = True

    # 4. Load raw data.
    df = load_raw_data(data_path)

    total_rows = len(df)
    c_in = df.shape[1]

    columns = df.columns.tolist()

    nan_count = int(
        df.isna().sum().sum()
    )

    # 5. Determine chronological split boundaries.
    border1s, border2s = get_split_borders(
        total_rows,
        seq_len,
        spec.split_type
    )

    train_end = border2s[0]

    # 6. Impute and standardize.
    data = preprocess_data(
        df,
        train_end
    )

    # 7. Create sliding window datasets.
    train_ds = SlidingWindowDataset(
        data[border1s[0]:border2s[0]],
        seq_len,
        pred_len
    )

    val_ds = SlidingWindowDataset(
        data[border1s[1]:border2s[1]],
        seq_len,
        pred_len
    )

    test_ds = SlidingWindowDataset(
        data[border1s[2]:border2s[2]],
        seq_len,
        pred_len
    )

    if min(len(train_ds), len(val_ds), len(test_ds)) == 0:
        raise ValueError("A dataset split has no valid windows.")

    # 8. Create PyTorch DataLoaders.
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=RandomSampler(
            train_ds,
            generator=make_torch_generator(seed)
        ),
        drop_last=(len(train_ds) >= batch_size),
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    # 9. Record dataset provenance.
    info = {
        "dataset_key": dataset_key,
        "file_name": data_path.name,
        "sha256": sha256,
        "manifest_verified": manifest_verified,
        "split_type": spec.split_type,
        "total_rows": total_rows,
        "c_in": c_in,
        "columns": columns,
        "nan_count_before_fill": nan_count,
        "nan_policy": (
            "train_ffill_bfill_zero;"
            "post_train_causal_ffill"
        ),
        "border1s": border1s,
        "border2s": border2s,
        "scaler_fit_slice": [0, train_end],
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "val_drop_last": False,
        "test_drop_last": False,
    }

    return (
        train_loader,
        val_loader,
        test_loader,
        info
    )