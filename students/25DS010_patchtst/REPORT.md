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
- Implemented independent `dataset_pipeline.py` per SPEC-009 §1: CSV/TXT/NPZ loading with timestamp column stripping and `±Inf -> NaN` before counting `nan_count_before_fill` (no `dropna()`), exact chronological split boundaries (e.g., `etth1`: `border1s=[0, 8544, 11424]`, `border2s=[8640, 11520, 14400]`), causal split-isolated NaN imputation (`train`: `ffill -> bfill -> 0.0`; `val/test`: causal `ffill` seeded from `arr[train_end-1]` with train-mean fallback, never `bfill`), train-only `StandardScaler` (`ddof=0`, `scale_ == 0 -> 1.0`), `float32` sliding windows with zero `label_len` overlap, deterministic `RandomSampler(generator=make_torch_generator(seed))` on train, and `shuffle=False, drop_last=False` on val/test. SHA-256 verified against `data/data_manifest.json`. Official validation: `6/6 PASS, 0 FAIL`.

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3844 ± 0.0006 | 0.3982 ± 0.0004 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4783 ± 0.0035 | 0.4493 ± 0.0021 | `3/3` | `f18de3ad269c` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Params | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 96 | 35171 | 54.05 | 2.15 | 4.49 |
| `etth1` | 96 | 336 | 81491 | 55.81 | 2.23 | 4.43 |

## 5. Implementation Notes and Failure Cases
- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): Upstream `PatchTST_supervised/models/PatchTST.py` (`Model`) is wrapped directly via `SimpleNamespace` without modifying any upstream file (`git diff HEAD --quiet` verified). RevIN (`revin=True, affine=False, subtract_last=False`) and `padding_patch='end'` match the official `etth1.sh` configuration. Validation and test DataLoaders enforce `drop_last=False` with exact sample-weighted `WeightedMetricAccumulator`. Best validation weights are restored in CPU memory before test evaluation; optional `.pt` checkpoints are saved strictly outside Git (`--checkpoint_dir`). MACs count all active `nn.Linear`, `nn.Conv1d`, and `_ScaledDotProductAttention` (`Q@K` and `Attn@V`) operations at `batch_size=1`. Peak VRAM reports the maximum across seeds; `s/epoch` (median after 1 warm-up epoch) and `ms/batch` report the mean across seeds.
- Failed or OOM runs (logged under `dev_25ds010` with `run.log` paths, or state "None"): None.
- Comparison with published `ETTh1` numbers in `PatchTST_A_Time_Series_is_Worth_64_Words.pdf`: Published PatchTST/42 (`L=336`, `patch_len=16`, `stride=8`, `train_epochs=100`, `batch_size=128`) in *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (Nie et al., ICLR 2023, Table 1) reports on `ETTh1`: `H=96` MSE `0.375` / MAE `0.399`, `H=336` MSE `0.422` / MAE `0.436` (and PatchTST/64 at `L=512`: `H=96` MSE `0.370` / MAE `0.400`, `H=336` MSE `0.413` / MAE `0.430`). Because this benchmark locks lookback `L=96`, `max_epochs=20`, `patience=5`, `batch_size=64`, and reports 3-seed `mean ± std` (`{2026, 2027, 2028}`), slightly higher error at `L=96` is expected due to the shorter historical context window (12 patches at `L=96` vs 42 patches at `L=336`). Measured `L=96` benchmark results: `H=96` MSE `0.3844 ± 0.0006` (MAE `0.3982 ± 0.0004`), `H=336` MSE `0.4783 ± 0.0035` (MAE `0.4493 ± 0.0021`).
