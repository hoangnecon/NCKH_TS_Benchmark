---
id: SPEC-009
title: "Experimental Protocol, Preprocessing, Training Defaults, and Output Log Schema"
category: spec
status: active
version: "2.2"
created: 2026-12-12
updated: 2026-12-12
tags: [protocol, dataset, preprocessing, training, seed, logging, schema, reproducibility]
related: [SPEC-010]
---

# Experimental Protocol, Preprocessing, Training Defaults, and Output Log Schema

This document specifies the dataset registry, chronological splitting and imputation rules, baseline training defaults on **1x NVIDIA Tesla T4 (16 GB VRAM)**, random seeding, storage layout, and JSON/JSONL output schema for the K25 baseline benchmark suite.

---

## 1. Datasets and Preprocessing Specification

Canonical dataset keys are defined in [`src/datasets/registry.py`](../../src/datasets/registry.py):

| Tier | Key | Dataset | Filename | Split Protocol | Frequency | Channels ($C$) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `core` | `etth1` | ETTh1 | `ETTh1.csv` | `ett_hour` (12/4/4 mo) | 1h | 7 |
| `core` | `etth2` | ETTh2 | `ETTh2.csv` | `ett_hour` (12/4/4 mo) | 1h | 7 |
| `core` | `ettm1` | ETTm1 | `ETTm1.csv` | `ett_minute` (12/4/4 mo) | 15m | 7 |
| `core` | `ettm2` | ETTm2 | `ETTm2.csv` | `ett_minute` (12/4/4 mo) | 15m | 7 |
| `core` | `weather` | Weather | `weather.csv` | `custom_70_10_20` | 10m | 21 |
| `core` | `electricity` | ECL | `electricity.csv` | `custom_70_10_20` | 1h | 321 |
| `core` | `metropt3` | MetroPT-3 | `metropt3_5min.csv` | `custom_70_10_20` | 5m | 6 |
| `core` | `solar` | Solar-Energy | `solar_AL.txt` / `solar_AL.csv` | `custom_70_10_20` | 10m | 137 |
| `optional` | `exchange`, `eweld`, `sg_pm25`, `pems08` | Optional | — | `custom_70_10_20` | — | — |

*(Note: `exchange` ($T=7,588$) is kept in `optional` because `custom_70_10_20` leaves only 41 overlapping validation windows at $H=720$. Exact download URLs, 8/8 verified SHA-256 checksums, and reference window counts for $L=96$ are listed in [`data/README.md`](../../data/README.md) and [`data/data_manifest.json`](../../data/data_manifest.json).)*

Exact preprocessing rules (checked during submission evaluation):
1. **Input loading & column filtering:**
   - `.csv`: read as UTF-8, preserve original column order and names, drop timestamp/index columns matching `{date, datetime, timestamp, time, unnamed: 0}` (case-insensitive), and retain numeric feature columns in original order.
   - `.txt` (e.g., raw `solar_AL.txt`): headerless comma-separated numeric matrix (`header=None`); assign canonical column names `["ch_0", "ch_1", ..., f"ch_{C-1}"]`.
   - `.npz`: read 2D array `npz["data"]` (or slice `[:, :, 0]` if 3D).
   - Convert non-finite values (`±Inf`) to `NaN` and record `nan_count_before_fill` **before** imputation. **Never drop rows** (`dropna()` is forbidden; e.g., `metropt3_5min.csv` has `17,809` rows with `18,282` raw missing sensor cells that must stay aligned on the 5-minute grid).
2. **Chronological split boundaries `[border1s, border2s]` (no pre-split shuffling):**
   - `ett_hour`: `border1s = [0, 8640 - L, 11520 - L]`, `border2s = [8640, 11520, 14400]`.
   - `ett_minute`: `border1s = [0, 34560 - L, 46080 - L]`, `border2s = [34560, 46080, 57600]`.
   - `custom_70_10_20`: with `n_train = int(0.7 * T)`, `n_test = int(0.2 * T)`, `n_val = T - n_train - n_test`:
     `border1s = [0, n_train - L, T - n_test - L]`, `border2s = [n_train, n_train + n_val, T]`.
3. **Causal, split-isolated NaN imputation (zero future-to-past leakage):**
   - Training slice `[0 : train_end]` (`train_end = border2s[0]`): causal `ffill()`, then `bfill()` bounded strictly inside `[0 : train_end]`, then `0.0` if an entire training column is `NaN`.
   - Post-training slice `[train_end : T]`: strictly causal `ffill()` seeded from the last imputed training row `arr[train_end - 1]`, falling back to training column means. Never apply `bfill()` across or inside validation/test splits.
4. **Train-only standardization (`ddof=0`) and window slicing:**
   - Fit `sklearn.preprocessing.StandardScaler` exclusively on `[0 : train_end]`, set `scale_ = 1.0` where `scale_ == 0`, transform all splits, and cast to `float32`.
   - For each split slice `S = data[border1 : border2]`, define `n_windows = len(S) - L - H + 1`, with item `i` returning `(seq_x = S[i : i + L], seq_y = S[i + L : i + L + H])` as `torch.float32` (no `label_len` overlap).
5. **DataLoader settings:**
   - `train_loader`: `shuffle=True`, `drop_last = (len(train_ds) >= batch_size)`, `generator = make_torch_generator(seed)`, `num_workers = 0` (if `num_workers > 0`, set `worker_init_fn = seed_worker`).
   - `val_loader` and `test_loader`: `shuffle=False`, `drop_last=False`.
6. **File provenance:** Record the SHA-256 hex digest of the raw file in `data_provenance.json` and cross-check against [`data/data_manifest.json`](../../data/data_manifest.json) when present.

---

## 2. Training Defaults, Evaluation, and T4 Compute Protocol

- **Target hardware:** 1x NVIDIA Tesla T4 (16 GB VRAM, ~12.7 GB host RAM).
- **Fixed evaluation settings:** lookback $L = 96$, horizons $H \in \{96, 336, 720\}$, official seeds `{2026, 2027, 2028}`. Exploratory runs must use `exp_group` prefixed with `dev_` and `is_official=False`.
- **Shared training defaults** (`TRAINING_DEFAULTS` in [`src/experiment/schema.py`](../../src/experiment/schema.py)):
  - **Loss:** `MSELoss` on standardized (`z`-scored) targets.
  - **Precision:** `FP32` (if `bfloat16`/`float16` autocast is ever used in ablation, log `"precision"` explicitly in `hyperparams`).
  - **Optimizer & regularization:** `AdamW`, `max_epochs = 20`, early stopping `patience = 5` on exact **sample-weighted** `val_mse`, `grad_clip = 1.0`.
  - **Batch size (strictly locked per dataset across all models for fair T4 comparison):** `64` for `etth1`, `etth2`, `ettm1`, `ettm2`, `weather`, `metropt3` ($C \le 21$); **`32`** for `solar` ($C = 137$); **`16`** for `electricity` ($C = 321$). Log the exact value in `config.json -> hyperparams`.
  - **Best-state restoration & checkpoint storage:** Restore the lowest-`val_mse` weights prior to test evaluation (either via CPU RAM `copy.deepcopy` or a `.pt` checkpoint saved to your Google Drive workspace). **Never** commit `.pt`/`.pth` checkpoints into GitHub PRs or place them inside `experiments/baseline_v1/` run directories.
  - **Documented model-specific requirements:**
    - `SAMformer`: requires the 2-step `SAM` wrapper from upstream `utils/sam.py` (log `rho` in `hyperparams`).
    - `ModernTCN`: verify upstream compatibility fixes (e.g., `fuse_bn` / `structural_reparam` and unused multi-scale layers) and document them in `REPORT.md`.
    - Log `revin` / non-stationary normalization flag and all architectural hyperparameters (`d_model`, `e_layers`, `patch_len`, `stride`, `dropout`, etc.) in `config.json -> hyperparams`.
- **Compute profiling:** Measure `peak_vram_mb` via `torch.cuda.reset_peak_memory_stats()` + `torch.cuda.max_memory_allocated() / 1024**2`, synchronize CUDA (`torch.cuda.synchronize()`) before wall-clock reads, report `sec_per_epoch` (median after 1 warm-up epoch) and `ms_per_batch` (test inference latency). Cross-model efficiency comparisons are profiled on one Tesla T4 SKU.
- **Statistical reporting:** Report 3-seed `mean ± std` per `(dataset, H)` plus benchmark-wide non-parametric **Friedman + Wilcoxon–Holm** rank tests across `(dataset, H)` tasks.

---

## 3. Run Identifier and Storage Layout

Deterministic `run_id` format:

```text
<exp_group>__<dataset>__<model>__L<seq_len>_H<pred_len>__s<seed>
```

Experiment group ownership:
- `baseline_v1`: official pinned baseline benchmark runs (`patchtst`, `itransformer`, `moderntcn`, `samformer`).
- `dev_<student_id>`: exploratory runs (`is_official=False`) and OOM/failure debugging logs.

Directory hierarchy:

```text
experiments/
└── <exp_group>/
    ├── summary.csv                     # Flat table of validated runs (aggregator output)
    ├── summary_grouped.json            # Mean ± std across seeds
    ├── validation_report.json          # Per-run validation status
    └── <dataset>/
        └── <model>/
            └── L<seq_len>_H<pred_len>_s<seed>/
                ├── config.json
                ├── data_provenance.json
                ├── epoch_history.jsonl
                ├── metrics.json
                └── run.log
```

Storage policy:
- **Git repository (`experiments/`):** Never commit `.pt`/`.pth`/`.ckpt` files or figure files (`.png`, `.pdf`, `.jpg`, `.svg`) inside run directories; plots are generated downstream from aggregated logs. Save best model weights (`.pt`) to your Google Drive workspace outside Git so reviewers can inspect or re-evaluate them directly.

---

## 4. Per-Run Output Schema (`schema_version = "1.0"`)

JSON files are written atomically via [`RunManager`](../../src/experiment/run_manager.py) (`NamedTemporaryFile` + `fsync` + `os.replace`, `allow_nan=False`).

1. **`config.json`**: `schema_version`, `run_id`, `exp_group`, `dataset`, `model`, `seq_len`, `pred_len`, `seed`, `is_official`, `owner`, `save_checkpoint`, `baseline_repo_url`, `baseline_repo_commit` (40-char SHA-1 for pinned baselines), `hyperparams`, `environment` (`git_commit`, `git_dirty`, `python_version`, `torch_version`, `cuda_version`, `device`, `gpu_name`), `created_at_utc`.
2. **`data_provenance.json`**: `schema_version`, `run_id`, `dataset_key`, `file_name`, `sha256`, `split_type`, `total_rows`, `c_in`, `columns`, `nan_count_before_fill`, `nan_policy`, `border1s`, `border2s`, `scaler_fit_slice`, `train_windows`, `val_windows`, `test_windows`, `val_drop_last` (`false`), `test_drop_last` (`false`).
3. **`epoch_history.jsonl`**: one JSON object per epoch with `epoch`, `train_loss`, `val_mse`, `val_mae`, `lr`, `epoch_time_s`, `is_best` (and optional `grad_norm`, `gpu_mem_mb`).
4. **`metrics.json`**:
   - Core metrics: `status` (`"completed"` | `"failed"`), `test_mse`, `test_mae`, `test_rmse`, `n_test_samples`, `best_epoch`, `best_val_mse`, `epochs_ran`.
   - `error_quantiles`: `abs_p50/p90/p95/p99`, `sq_p50/p90/p95/p99` (exact up to `2M` elements; deterministic fixed-size reservoir sample capped at `2M` float32 = 8 MB on wide long-horizon datasets; recorded via `quantiles_exact`).
   - `per_channel`: `n_channels`, `mse_summary`, `mae_summary`, `worst_5`, `best_5`, plus full `mse_by_channel` and `mae_by_channel` maps when $C \le 32$.
   - `horizon_profile`: 4 equal horizon segments `q1..q4` (`q1_mse..q4_mse`, `q1_mae..q4_mae`, `degradation_q4_over_q1`).
   - `window_error_stats`: `n_windows`, `mse_summary` (`min, p10, p25, p50, p75, p90, p95, p99, max, mean, std`), and `worst_5_windows`.
   - `efficiency`: `params`, `macs`, `peak_vram_mb`, `sec_per_epoch`, `ms_per_batch`.
5. **`run.log`**: plain-text log formatted as `[YYYY-MM-DD HH:MM:SS] [LEVEL] message` via [`src/utils/logger.py`](../../src/utils/logger.py).

---

## 5. Validation and Aggregation

Run [`scripts/validate_and_aggregate.py`](../../scripts/validate_and_aggregate.py) (standard-library Python; no `torch` or `pandas` required):

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <model> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
```

When `--model <name>` is passed without `--no_write`, model-scoped files (`summary_<model>.csv`, `summary_grouped_<model>.json`, `validation_report_<model>.json`) are written so shared top-level summaries are never overwritten.
