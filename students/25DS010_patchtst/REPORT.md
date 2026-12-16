---
id: STU-001
title: "PatchTST Baseline Benchmark Report (M1_smoke)"
category: student_report
status: submitted
student_id: "25DS010"
student_name: "Phan Khánh Hưng"
model: "patchtst"
exp_group: "baseline_v1"
milestone: "M1_smoke"
baseline_repo_url: "https://github.com/yuqinie98/PatchTST"
baseline_repo_commit: "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
updated: 2026-12-16
---

# PatchTST Baseline Benchmark Report (`STU-001`)

## 1. Setup and Source Code
- Upstream repository: `https://github.com/yuqinie98/PatchTST` @ `204c21efe0b39603ad6e2ca640ef5896646ab1a9` (`PatchTST_supervised/models/PatchTST.py`)
- Hardware: Tesla T4 (14912.7 MB), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training & architecture hyperparameters: `batch_size=64` (locked: `64` ETT/Weather/MetroPT-3, `32` solar, `16` electricity), `lr=0.0001`, `optimizer=AdamW`, `weight_decay=0.01`, `scheduler=none`, `max_epochs=20`, `patience=5`, `grad_clip=1.0`, `precision=FP32`, `loss=MSELoss`, `num_workers=0`, `patch_len=16`, `stride=8`, `padding_patch=end`, `e_layers=3`, `n_heads=4`, `d_model=16`, `d_ff=128`, `dropout=0.3`, `fc_dropout=0.3`, `head_dropout=0.0`, `revin=True`, `affine=False`, `subtract_last=False`, `decomposition=False`, `kernel_size=25`, `individual=False`

## 2. Dataset Implementation
- Implemented independent `dataset_pipeline.py` per SPEC-009 §1: CSV/TXT/NPZ loading with timestamp column stripping and `±Inf -> NaN` before counting `nan_count_before_fill` (no `dropna()`), causal split-isolated NaN imputation (`train`: `ffill -> bfill -> 0.0`; `val/test`: causal `ffill` seeded from `arr[train_end-1]` with train-mean fallback, never `bfill`), train-only `StandardScaler` (`ddof=0`, `scale_ == 0 -> 1.0`), `float32` sliding windows with zero `label_len` overlap, deterministic `RandomSampler(generator=make_torch_generator(seed))` on train, and `shuffle=False, drop_last=False` on val/test. SHA-256 verified against `data/data_manifest.json`. Official validation: `6/6 PASS, 0 FAIL`.

| Dataset | Split Policy | Rows | Channels | `border1s` | `border2s` | Windows (`H=96`: train/val/test) | Raw NaNs |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| `etth1` | `ett_hour` | 17,420 | 7 | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `8,449 / 2,785 / 2,785` | 0 |

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3844 ± 0.0006 | 0.3982 ± 0.0004 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4783 ± 0.0035 | 0.4493 ± 0.0021 | `3/3` | `f18de3ad269c` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Batch Size | Params | MACs | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 96 | 64 | 35,171 | 1.54M | 54.05 | 2.15 | 4.49 |
| `etth1` | 96 | 336 | 64 | 81,491 | 1.86M | 55.81 | 2.23 | 4.43 |

- Notes: MACs count all active `nn.Linear`, `nn.Conv1d`, and `_ScaledDotProductAttention` (`Q@K` and `Attn@V`) operations at `batch_size=1`. Peak VRAM reports the maximum across seeds. `Train (s/epoch)` measures full epoch wall-clock time (training + validation + CPU `state_dict` copy on best epochs), taking the median after 1 warm-up epoch and averaging across seeds. `Infer (ms/batch)` reports the mean across seeds.

## 5. Implementation Notes, Diagnostics, and Paper Comparison
- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): Upstream `PatchTST_supervised/models/PatchTST.py` (`Model`) is wrapped directly via `SimpleNamespace` without modifying any upstream file (`git diff HEAD --quiet` verified). RevIN (`revin=True, affine=False, subtract_last=False`) and `padding_patch='end'` match the official `etth1.sh` configuration. Validation and test DataLoaders enforce `drop_last=False` with exact sample-weighted `WeightedMetricAccumulator`. Best validation weights are restored in CPU memory before test evaluation; optional `.pt` checkpoints are saved strictly outside Git (`--checkpoint_dir`).
- Failed or OOM runs (logged under `dev_25ds010` with `run.log` paths, or state "None"): None.

### 5.1. Convergence and Error Diagnostics (from `metrics.json`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | H | `best_epoch / epochs_ran` (seeds) | `abs_p50 / abs_p99` | Horizon `Q4/Q1` | Worst / Best Channel (MSE) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | `20/20, 19/20, 20/20` | 0.256 / 2.471 | 1.42x | `MUFL` (0.815) / `OT` (0.055) |
| `etth1` | 336 | `19/20, 20/20, 20/20` | 0.293 / 2.757 | 1.44x | `MUFL` (1.041) / `OT` (0.090) |

### 5.2. Comparison with Published Paper Results (Table 3)
- Reference: Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*. ICLR 2023 ([arXiv:2211.14730](https://arxiv.org/abs/2211.14730), [GitHub](https://github.com/yuqinie98/PatchTST)).
- Published Table 3 reports **PatchTST/42** (`L=336`, 42 patches) and **PatchTST/64** (`L=512`, 64 patches) with `patch_len=16`, `stride=8`, `train_epochs=100`, `batch_size=128`. Because this benchmark locks lookback `L=96` (12 patches), `max_epochs=20`, `patience=5`, locked per-dataset batch sizes (`64/32/16`), and 3-seed `mean ± std`, higher error at `L=96` is expected due to the shorter historical context window and 20-epoch cap.

| Dataset | H | Ours (`L=96`) MSE | Ours (`L=96`) MAE | Paper PatchTST/42 (`L=336`) MSE / MAE | Paper PatchTST/64 (`L=512`) MSE / MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 0.3844 ± 0.0006 | 0.3982 ± 0.0004 | 0.375 / 0.399 | 0.370 / 0.400 |
| `etth1` | 336 | 0.4783 ± 0.0035 | 0.4493 ± 0.0021 | 0.431 / 0.436 | 0.422 / 0.440 |
