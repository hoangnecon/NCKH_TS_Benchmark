---
id: STU-001
title: "PatchTST Baseline Benchmark Report (M2_full)"
category: student_report
status: submitted
student_id: "25DS010"
student_name: "Phan Khánh Hưng"
model: "patchtst"
exp_group: "baseline_v1"
milestone: "M2_full"
baseline_repo_url: "https://github.com/yuqinie98/PatchTST"
baseline_repo_commit: "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
updated: 2026-12-20
---

# PatchTST Baseline Benchmark Report (`STU-001`)

## 1. Setup and Source Code
- Upstream repository: `https://github.com/yuqinie98/PatchTST` @ `204c21efe0b39603ad6e2ca640ef5896646ab1a9` (`PatchTST_supervised/models/PatchTST.py`)
- Hardware: Tesla T4 (14912.7 MB), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training & architecture hyperparameters: `batch_size=16` (locked: `64` ETT/Weather/MetroPT-3, `32` solar, `16` electricity), `lr=0.0001`, `optimizer=AdamW`, `weight_decay=0.01`, `scheduler=none`, `max_epochs=20`, `patience=5`, `grad_clip=1.0`, `precision=FP32`, `loss=MSELoss`, `num_workers=0`, `patch_len=16`, `stride=8`, `padding_patch=end`, `e_layers=3`, `n_heads=4`, `d_model=16`, `d_ff=128`, `dropout=0.3`, `fc_dropout=0.3`, `head_dropout=0.0`, `revin=True`, `affine=False`, `subtract_last=False`, `decomposition=False`, `kernel_size=25`, `individual=False`

## 2. Dataset Implementation
- Implemented independent `dataset_pipeline.py` per SPEC-009 §1: CSV/TXT/NPZ loading with timestamp column stripping and `±Inf -> NaN` before counting `nan_count_before_fill` (no `dropna()`), causal split-isolated NaN imputation (`train`: `ffill -> bfill -> 0.0`; `val/test`: causal `ffill` seeded from `arr[train_end-1]` with train-mean fallback, never `bfill`), train-only `StandardScaler` (`ddof=0`, `scale_ == 0 -> 1.0`), `float32` sliding windows with zero `label_len` overlap, deterministic `RandomSampler(generator=make_torch_generator(seed))` on train, and `shuffle=False, drop_last=False` on val/test. SHA-256 verified against `data/data_manifest.json`. Official validation: `72/72 PASS, 0 FAIL`.

| Dataset | Split Policy | Rows | Channels | `border1s` | `border2s` | Windows (`H=96`: train/val/test) | Raw NaNs |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| `etth1` | `ett_hour` | 17,420 | 7 | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `8,449 / 2,785 / 2,785` | 0 |
| `etth2` | `ett_hour` | 17,420 | 7 | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `8,449 / 2,785 / 2,785` | 0 |
| `ettm1` | `ett_minute` | 69,680 | 7 | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `34,369 / 11,425 / 11,425` | 0 |
| `ettm2` | `ett_minute` | 69,680 | 7 | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `34,369 / 11,425 / 11,425` | 0 |
| `weather` | `custom_70_10_20` | 52,696 | 21 | `[0, 36791, 42061]` | `[36887, 42157, 52696]` | `36,696 / 5,175 / 10,444` | 0 |
| `electricity` | `custom_70_10_20` | 26,304 | 321 | `[0, 18316, 20948]` | `[18412, 21044, 26304]` | `18,221 / 2,537 / 5,165` | 0 |
| `metropt3` | `custom_70_10_20` | 17,809 | 6 | `[0, 12370, 14152]` | `[12466, 14248, 17809]` | `12,275 / 1,687 / 3,466` | 18,282 |
| `solar` | `custom_70_10_20` | 52,560 | 137 | `[0, 36696, 41952]` | `[36792, 42048, 52560]` | `36,601 / 5,161 / 10,417` | 0 |

- `metropt3` contains `18,282` raw missing values (`nan_count_before_fill`) across 6 channels; imputed strictly causally across the `train_end` boundary without `dropna()`.
- `solar` is loaded from headerless `solar_AL.txt` with 137 numeric channels named `ch_0`..`ch_136`.

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3844 ± 0.0006 | 0.3982 ± 0.0004 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4783 ± 0.0035 | 0.4493 ± 0.0021 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 720 | 0.4820 ± 0.0036 | 0.4711 ± 0.0027 | `3/3` | `f18de3ad269c` |
| `etth2` | 96 | 96 | 0.2909 ± 0.0014 | 0.3404 ± 0.0014 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 336 | 0.4162 ± 0.0009 | 0.4275 ± 0.0008 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 720 | 0.4230 ± 0.0011 | 0.4419 ± 0.0007 | `3/3` | `a3dc2c597b92` |
| `ettm1` | 96 | 96 | 0.3360 ± 0.0080 | 0.3644 ± 0.0040 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 336 | 0.4045 ± 0.0019 | 0.4018 ± 0.0025 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 720 | 0.4800 ± 0.0135 | 0.4450 ± 0.0106 | `3/3` | `6ce1759b1a18` |
| `ettm2` | 96 | 96 | 0.1766 ± 0.0012 | 0.2606 ± 0.0013 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 336 | 0.3023 ± 0.0006 | 0.3404 ± 0.0003 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 720 | 0.4009 ± 0.0006 | 0.3964 ± 0.0001 | `3/3` | `db973ca252c6` |
| `weather` | 96 | 96 | 0.1881 ± 0.0018 | 0.2280 ± 0.0021 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 336 | 0.2864 ± 0.0006 | 0.3020 ± 0.0010 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 720 | 0.3608 ± 0.0007 | 0.3496 ± 0.0007 | `3/3` | `34ee981d0731` |
| `electricity` | 96 | 96 | 0.1967 ± 0.0010 | 0.2834 ± 0.0016 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 336 | 0.2200 ± 0.0016 | 0.3082 ± 0.0017 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 720 | 0.2626 ± 0.0009 | 0.3403 ± 0.0011 | `3/3` | `7e45845d54c5` |
| `metropt3` | 96 | 96 | 0.7533 ± 0.0017 | 0.6677 ± 0.0021 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 336 | 0.7812 ± 0.0048 | 0.6892 ± 0.0011 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 720 | 0.8008 ± 0.0004 | 0.7030 ± 0.0002 | `3/3` | `fc65fdaeac4f` |
| `solar` | 96 | 96 | 0.2627 ± 0.0030 | 0.3020 ± 0.0059 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 336 | 0.3106 ± 0.0027 | 0.3266 ± 0.0021 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 720 | 0.3105 ± 0.0039 | 0.3257 ± 0.0010 | `3/3` | `230327ef72d2` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Batch Size | Params | MACs | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 96 | 64 | 35,171 | 1.54M | 54.05 | 2.15 | 4.49 |
| `etth1` | 96 | 336 | 64 | 81,491 | 1.86M | 55.81 | 2.23 | 4.43 |
| `etth1` | 96 | 720 | 64 | 155,603 | 2.38M | 59.08 | 2.24 | 4.45 |
| `etth2` | 96 | 96 | 64 | 35,171 | 1.54M | 54.05 | 2.13 | 4.98 |
| `etth2` | 96 | 336 | 64 | 81,491 | 1.86M | 55.81 | 2.19 | 4.11 |
| `etth2` | 96 | 720 | 64 | 155,603 | 2.38M | 59.08 | 2.23 | 4.26 |
| `ettm1` | 96 | 96 | 64 | 35,171 | 1.54M | 54.05 | 8.90 | 3.78 |
| `ettm1` | 96 | 336 | 64 | 81,491 | 1.86M | 55.81 | 9.52 | 3.85 |
| `ettm1` | 96 | 720 | 64 | 155,603 | 2.38M | 59.08 | 10.17 | 4.02 |
| `ettm2` | 96 | 96 | 64 | 35,171 | 1.54M | 54.05 | 9.33 | 4.25 |
| `ettm2` | 96 | 336 | 64 | 81,491 | 1.86M | 55.81 | 9.89 | 4.20 |
| `ettm2` | 96 | 720 | 64 | 155,603 | 2.38M | 59.08 | 10.50 | 3.97 |
| `weather` | 96 | 96 | 64 | 35,171 | 4.61M | 128.98 | 9.24 | 3.70 |
| `weather` | 96 | 336 | 64 | 81,491 | 5.58M | 134.81 | 10.41 | 5.07 |
| `weather` | 96 | 720 | 64 | 155,603 | 7.13M | 141.38 | 11.96 | 5.92 |
| `electricity` | 96 | 96 | 16 | 35,171 | 70.51M | 447.71 | 48.62 | 10.30 |
| `electricity` | 96 | 336 | 16 | 81,491 | 85.30M | 464.07 | 56.08 | 17.06 |
| `electricity` | 96 | 720 | 16 | 155,603 | 108.97M | 488.36 | 65.17 | 17.94 |
| `metropt3` | 96 | 96 | 64 | 35,171 | 1.32M | 49.34 | 2.77 | 3.99 |
| `metropt3` | 96 | 336 | 64 | 81,491 | 1.59M | 50.92 | 2.90 | 3.79 |
| `metropt3` | 96 | 720 | 64 | 155,603 | 2.04M | 53.60 | 2.80 | 3.70 |
| `solar` | 96 | 96 | 32 | 35,171 | 30.09M | 389.53 | 42.27 | 8.88 |
| `solar` | 96 | 336 | 32 | 81,491 | 36.40M | 401.59 | 50.21 | 14.00 |
| `solar` | 96 | 720 | 32 | 155,603 | 46.51M | 421.48 | 61.46 | 14.41 |

- Notes: MACs count all active `nn.Linear`, `nn.Conv1d`, and `_ScaledDotProductAttention` (`Q@K` and `Attn@V`) operations at `batch_size=1`. Peak VRAM reports the maximum across seeds. `Train (s/epoch)` measures full epoch wall-clock time (training + validation + CPU `state_dict` copy on best epochs), taking the median after 1 warm-up epoch and averaging across seeds. `Infer (ms/batch)` reports the mean across seeds.

## 5. Implementation Notes, Diagnostics, and Paper Comparison
- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): Upstream `PatchTST_supervised/models/PatchTST.py` (`Model`) is wrapped directly via `SimpleNamespace` without modifying any upstream file (`git diff HEAD --quiet` verified). RevIN (`revin=True, affine=False, subtract_last=False`) and `padding_patch='end'` match the official `etth1.sh` configuration. Validation and test DataLoaders enforce `drop_last=False` with exact sample-weighted `WeightedMetricAccumulator`. Best validation weights are restored in CPU memory before test evaluation; optional `.pt` checkpoints are saved strictly outside Git (`--checkpoint_dir`).
- Failed or OOM runs (logged under `dev_25ds010` with `run.log` paths, or state "None"): None.

### 5.1. Convergence and Error Diagnostics (from `metrics.json`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | H | `best_epoch / epochs_ran` (seeds) | `abs_p50 / abs_p99` | Horizon `Q4/Q1` | Worst / Best Channel (MSE) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | `20/20, 19/20, 20/20` | 0.256 / 2.471 | 1.42x | `MUFL` (0.815) / `OT` (0.055) |
| `etth1` | 336 | `19/20, 20/20, 20/20` | 0.293 / 2.757 | 1.44x | `MUFL` (1.041) / `OT` (0.090) |
| `etth1` | 720 | `10/15, 18/20, 15/20` | 0.321 / 2.601 | 1.34x | `MUFL` (0.965) / `OT` (0.102) |
| `etth2` | 96 | `15/20, 18/20, 18/20` | 0.190 / 1.985 | 2.10x | `MULL` (0.726) / `LULL` (0.010) |
| `etth2` | 336 | `19/20, 20/20, 20/20` | 0.249 / 2.109 | 1.95x | `MULL` (0.876) / `LULL` (0.016) |
| `etth2` | 720 | `19/20, 19/20, 20/20` | 0.275 / 2.079 | 1.94x | `MULL` (0.829) / `LULL` (0.020) |
| `ettm1` | 96 | `4/9, 14/19, 5/10` | 0.230 / 2.288 | 1.48x | `MUFL` (0.671) / `OT` (0.033) |
| `ettm1` | 336 | `17/20, 18/20, 20/20` | 0.256 / 2.555 | 1.37x | `MUFL` (0.829) / `OT` (0.060) |
| `ettm1` | 720 | `2/7, 3/8, 20/20` | 0.290 / 2.772 | 1.47x | `MUFL` (1.031) / `OT` (0.081) |
| `ettm2` | 96 | `14/19, 11/16, 5/10` | 0.148 / 1.625 | 2.09x | `MULL` (0.422) / `LULL` (0.006) |
| `ettm2` | 336 | `6/11, 10/15, 8/13` | 0.183 / 2.050 | 2.24x | `MULL` (0.736) / `LULL` (0.009) |
| `ettm2` | 720 | `5/10, 8/13, 12/17` | 0.213 / 2.288 | 2.17x | `MULL` (1.002) / `LULL` (0.013) |
| `weather` | 96 | `20/20, 20/20, 20/20` | 0.106 / 1.590 | 2.10x | `raining (s)` (1.172) / `wv (m/s)` (0.001) |
| `weather` | 336 | `20/20, 20/20, 20/20` | 0.147 / 1.891 | 1.98x | `raining (s)` (1.235) / `wv (m/s)` (0.001) |
| `weather` | 720 | `20/20, 20/20, 20/20` | 0.172 / 2.107 | 2.03x | `p (mbar)` (1.303) / `wv (m/s)` (0.001) |
| `electricity` | 96 | `12/17, 19/20, 17/20` | 0.180 / 1.713 | 1.11x | `83` (1.301) / `182` (0.000) |
| `electricity` | 336 | `6/11, 11/16, 10/15` | 0.202 / 1.735 | 1.20x | `83` (1.247) / `182` (0.000) |
| `electricity` | 720 | `6/11, 12/17, 8/13` | 0.225 / 1.862 | 1.66x | `6` (1.454) / `182` (0.000) |
| `metropt3` | 96 | `18/20, 10/15, 19/20` | 0.570 / 2.549 | 1.42x | `TP2` (1.043) / `TP3` (0.383) |
| `metropt3` | 336 | `14/19, 10/15, 20/20` | 0.588 / 2.598 | 1.09x | `Motor_current` (1.161) / `TP3` (0.382) |
| `metropt3` | 720 | `10/15, 8/13, 10/15` | 0.597 / 2.596 | 1.02x | `Motor_current` (1.199) / `TP3` (0.389) |
| `solar` | 96 | `8/13, 20/20, 7/12` | 0.107 / 1.912 | 1.13x | `ch_14` (0.339) / `ch_0` (0.192) |
| `solar` | 336 | `17/20, 17/20, 18/20` | 0.103 / 2.002 | 1.42x | `ch_14` (0.396) / `ch_0` (0.215) |
| `solar` | 720 | `19/20, 18/20, 18/20` | 0.095 / 1.950 | 1.07x | `ch_14` (0.383) / `ch_0` (0.223) |

### 5.2. Comparison with Published Paper Results (Table 3)
- Reference: Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*. ICLR 2023 ([arXiv:2211.14730](https://arxiv.org/pdf/2211.14730v2#page=7), [GitHub](https://github.com/yuqinie98/PatchTST)).
- Table 3 (PDF page 7) reports **PatchTST/42** (`L=336`) and **PatchTST/64** (`L=512`), both with patch length 16 and stride 8. Our benchmark uses `L=96`, a 20-epoch cap, and per-dataset batch sizes. These are published reference results, not a controlled reproduction; differences cannot be attributed to lookback alone. Note: `metropt3`, `solar` are not evaluated in Nie et al. (ICLR 2023, Table 3).

| Dataset | H | Ours (`L=96`) MSE | Ours (`L=96`) MAE | Paper PatchTST/42 (`L=336`) MSE / MAE | Paper PatchTST/64 (`L=512`) MSE / MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 0.3844 ± 0.0006 | 0.3982 ± 0.0004 | 0.375 / 0.399 | 0.370 / 0.400 |
| `etth1` | 336 | 0.4783 ± 0.0035 | 0.4493 ± 0.0021 | 0.431 / 0.436 | 0.422 / 0.440 |
| `etth1` | 720 | 0.4820 ± 0.0036 | 0.4711 ± 0.0027 | 0.449 / 0.466 | 0.447 / 0.468 |
| `etth2` | 96 | 0.2909 ± 0.0014 | 0.3404 ± 0.0014 | 0.274 / 0.336 | 0.274 / 0.337 |
| `etth2` | 336 | 0.4162 ± 0.0009 | 0.4275 ± 0.0008 | 0.331 / 0.380 | 0.329 / 0.384 |
| `etth2` | 720 | 0.4230 ± 0.0011 | 0.4419 ± 0.0007 | 0.379 / 0.422 | 0.379 / 0.422 |
| `ettm1` | 96 | 0.3360 ± 0.0080 | 0.3644 ± 0.0040 | 0.290 / 0.342 | 0.293 / 0.346 |
| `ettm1` | 336 | 0.4045 ± 0.0019 | 0.4018 ± 0.0025 | 0.366 / 0.392 | 0.369 / 0.392 |
| `ettm1` | 720 | 0.4800 ± 0.0135 | 0.4450 ± 0.0106 | 0.420 / 0.424 | 0.416 / 0.420 |
| `ettm2` | 96 | 0.1766 ± 0.0012 | 0.2606 ± 0.0013 | 0.165 / 0.255 | 0.166 / 0.256 |
| `ettm2` | 336 | 0.3023 ± 0.0006 | 0.3404 ± 0.0003 | 0.278 / 0.329 | 0.274 / 0.329 |
| `ettm2` | 720 | 0.4009 ± 0.0006 | 0.3964 ± 0.0001 | 0.367 / 0.385 | 0.362 / 0.385 |
| `weather` | 96 | 0.1881 ± 0.0018 | 0.2280 ± 0.0021 | 0.152 / 0.199 | 0.149 / 0.198 |
| `weather` | 336 | 0.2864 ± 0.0006 | 0.3020 ± 0.0010 | 0.249 / 0.283 | 0.245 / 0.282 |
| `weather` | 720 | 0.3608 ± 0.0007 | 0.3496 ± 0.0007 | 0.320 / 0.335 | 0.314 / 0.334 |
| `electricity` | 96 | 0.1967 ± 0.0010 | 0.2834 ± 0.0016 | 0.130 / 0.222 | 0.129 / 0.222 |
| `electricity` | 336 | 0.2200 ± 0.0016 | 0.3082 ± 0.0017 | 0.167 / 0.261 | 0.163 / 0.259 |
| `electricity` | 720 | 0.2626 ± 0.0009 | 0.3403 ± 0.0011 | 0.202 / 0.291 | 0.197 / 0.290 |
