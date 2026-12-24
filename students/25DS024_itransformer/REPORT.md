---
id: STU-002
title: "iTransformer Baseline Benchmark Report (M2_full)"
category: student_report
status: submitted
student_id: "25DS024"
student_name: "Nguyễn Trần Thu Sang"
model: "itransformer"
exp_group: "baseline_v1"
milestone: "M2_full"
baseline_repo_url: "https://github.com/thuml/iTransformer"
baseline_repo_commit: "c2426e68ca13f74aaec08045c5c724d8ad328124"
updated: 2026-12-21
---

# iTransformer Baseline Benchmark Report (`STU-002`)

## 1. Setup and Source Code

- **Upstream repository:** [thuml/iTransformer](https://github.com/thuml/iTransformer), pinned at commit `c2426e68ca13f74aaec08045c5c724d8ad328124`, entry file `model/iTransformer.py`.
- **Execution environment:** Google Colab, 1x NVIDIA Tesla T4 (approximately 16 GB VRAM), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0.
- **Training configuration:**
  - Loss: MSE.
  - Precision: FP32.
  - Optimizer: AdamW.
  - Learning rate: `1e-4`.
  - Weight decay: `1e-4`.
  - Scheduler: none (fixed learning rate).
  - Maximum epochs: 20.
  - Early-stopping patience: 5.
  - Gradient clipping: 1.0.
  - Batch sizes: ETTh1, ETTh2, ETTm1, ETTm2, Weather, and MetroPT-3: 64; Electricity: 16; Solar: 32.
  - Workers: 0.
  - Best checkpoint selection: minimum sample-weighted validation MSE.
  - Best model weights are restored in CPU memory; checkpoint files are not saved.
- **iTransformer architecture:**
  - `d_model=512`, `n_heads=8`, `e_layers=2`, `d_ff=2048`.
  - `factor=1`, `dropout=0.1`.
  - `embed=timeF`, `freq=h`, `activation=gelu`.
  - `use_norm=true` (normalization enabled).
  - `class_strategy=projection`.
  - `patch_len`: not applicable to the original iTransformer architecture.
- **Benchmark scope:** 8 datasets, 3 prediction horizons (`H=96, 336, 720`), and 3 random seeds (`2026, 2027, 2028`), for 72 canonical runs.

## 2. Dataset Implementation

The benchmark uses eight datasets with chronological train/validation/test splits.
The lookback length is L=96. All window counts below use:
`number_of_windows = split_length - L - H + 1`.

| Dataset | Frequency | Rows | Channels | Split policy | border1s | border2s | Raw NaNs |
| ------- | --------- | ----:| --------:| ------------ | -------- | -------- | -------:|
| `etth1` | 1h | 17,420 | 7 | `ett_hour` | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | 0 |
| `etth2` | 1h | 17,420 | 7 | `ett_hour` | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | 0 |
| `ettm1` | 15min | 69,680 | 7 | `ett_minute` | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | 0 |
| `ettm2` | 15min | 69,680 | 7 | `ett_minute` | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | 0 |
| `weather` | 10min | 52,696 | 21 | `custom_70_10_20` | `[0, 36791, 42061]` | `[36887, 42157, 52696]` | 0 |
| `electricity` | 1h | 26,304 | 321 | `custom_70_10_20` | `[0, 18316, 20948]` | `[18412, 21044, 26304]` | 0 |
| `metropt3` | 5min | 17,809 | 6 | `custom_70_10_20` | `[0, 12370, 14152]` | `[12466, 14248, 17809]` | 18,282 |
| `solar` | 10min | 52,560 | 137 | `custom_70_10_20` | `[0, 36696, 41952]` | `[36792, 42048, 52560]` | 0 |

Solar is loaded from the headerless TXT file `solar_AL.txt`; its 137 columns are assigned names `ch_0` through `ch_136`. MetroPT-3 contains 18,282 raw NaN values before preprocessing.

The loader applies causal, split-isolated imputation and fits `StandardScaler` exclusively on the training interval. Validation and test windows include the required 96-point lookback overlap at their split boundaries.

**Window counts (train / validation / test):**

| Dataset | H=96 | H=336 | H=720 |
| ------- | ----:| -----:| -----:|
| `etth1` | 8449 / 2785 / 2785 | 8209 / 2545 / 2545 | 7825 / 2161 / 2161 |
| `etth2` | 8449 / 2785 / 2785 | 8209 / 2545 / 2545 | 7825 / 2161 / 2161 |
| `ettm1` | 34369 / 11425 / 11425 | 34129 / 11185 / 11185 | 33745 / 10801 / 10801 |
| `ettm2` | 34369 / 11425 / 11425 | 34129 / 11185 / 11185 | 33745 / 10801 / 10801 |
| `weather` | 36696 / 5175 / 10444 | 36456 / 4935 / 10204 | 36072 / 4551 / 9820 |
| `electricity` | 18221 / 2537 / 5165 | 17981 / 2297 / 4925 | 17597 / 1913 / 4541 |
| `metropt3` | 12275 / 1687 / 3466 | 12035 / 1447 / 3226 | 11651 / 1063 / 2842 |
| `solar` | 36601 / 5161 / 10417 | 36361 / 4921 / 10177 | 35977 / 4537 / 9793 |

Dataset hashes and provenance are verified against `data/data_manifest.json`. Individual run provenance records the actual SHA-256, split boundaries, scaler fit interval, and window counts.

## 3. Quantitative Results (`mean ± sample std`, 3 seeds `{2026, 2027, 2028}`)

All values below are calculated from the three completed canonical runs for each dataset and horizon. Standard deviations use the sample standard deviation (`ddof=1`).

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| ------- | -- | --- | ---------------- | ---------------- | ----- | ------------ |
| `etth1` | 96 | 96 | 0.384890 ± 0.002366 | 0.402397 ± 0.001023 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.481375 ± 0.003889 | 0.454631 ± 0.001084 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 720 | 0.504333 ± 0.010389 | 0.489446 ± 0.006258 | `3/3` | `f18de3ad269c` |
| `etth2` | 96 | 96 | 0.301503 ± 0.002985 | 0.351075 ± 0.001360 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 336 | 0.417421 ± 0.003799 | 0.428670 ± 0.001437 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 720 | 0.426708 ± 0.004169 | 0.445512 ± 0.003092 | `3/3` | `a3dc2c597b92` |
| `ettm1` | 96 | 96 | 0.343306 ± 0.002244 | 0.375367 ± 0.001660 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 336 | 0.425829 ± 0.010923 | 0.418486 ± 0.003903 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 720 | 0.496522 ± 0.001322 | 0.458654 ± 0.001205 | `3/3` | `6ce1759b1a18` |
| `ettm2` | 96 | 96 | 0.183465 ± 0.000784 | 0.266394 ± 0.000763 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 336 | 0.317809 ± 0.004645 | 0.352709 ± 0.001992 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 720 | 0.417341 ± 0.005490 | 0.408366 ± 0.003515 | `3/3` | `db973ca252c6` |
| `weather` | 96 | 96 | 0.179461 ± 0.001012 | 0.219622 ± 0.001575 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 336 | 0.282849 ± 0.000968 | 0.300419 ± 0.000565 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 720 | 0.359961 ± 0.001339 | 0.351435 ± 0.002154 | `3/3` | `34ee981d0731` |
| `electricity` | 96 | 96 | 0.149580 ± 0.001165 | 0.241347 ± 0.001541 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 336 | 0.177249 ± 0.000783 | 0.269905 ± 0.000266 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 720 | 0.210986 ± 0.000824 | 0.300436 ± 0.001300 | `3/3` | `7e45845d54c5` |
| `metropt3` | 96 | 96 | 0.738893 ± 0.003693 | 0.655486 ± 0.003354 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 336 | 0.764401 ± 0.002430 | 0.678092 ± 0.000800 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 720 | 0.788795 ± 0.001639 | 0.697227 ± 0.001298 | `3/3` | `fc65fdaeac4f` |
| `solar` | 96 | 96 | 0.208679 ± 0.004115 | 0.241957 ± 0.005965 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 336 | 0.255377 ± 0.003519 | 0.280800 ± 0.002061 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 720 | 0.257263 ± 0.003144 | 0.279831 ± 0.002220 | `3/3` | `230327ef72d2` |

**Result completeness:** all 24 dataset-horizon pairs have three completed seeds. The canonical M2 audit verified 72/72 completed runs with zero issues.

## 4. Measured Compute Cost (1x Tesla T4)

Values below are means across the three official seeds. Peak VRAM is reported in MB. Training time is seconds per epoch; inference time is milliseconds per batch.

| Dataset | L | H | Params | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) | Batch |
| ------- | -- | --- | ------ | -------------- | ----------------- | ------------------ | ----- |
| `etth1` | 96 | 96 | 6,404,704 | 140.19 | 2.0744 | 3.1311 | 64 |
| `etth1` | 96 | 336 | 6,527,824 | 143.52 | 2.1040 | 3.0525 | 64 |
| `etth1` | 96 | 720 | 6,724,816 | 153.29 | 1.9794 | 3.3063 | 64 |
| `etth2` | 96 | 96 | 6,404,704 | 139.94 | 2.0565 | 2.5421 | 64 |
| `etth2` | 96 | 336 | 6,527,824 | 143.52 | 2.0528 | 2.5440 | 64 |
| `etth2` | 96 | 720 | 6,724,816 | 153.29 | 2.0380 | 2.8269 | 64 |
| `ettm1` | 96 | 96 | 6,404,704 | 139.94 | 8.6466 | 2.7877 | 64 |
| `ettm1` | 96 | 336 | 6,527,824 | 143.52 | 8.7773 | 2.7328 | 64 |
| `ettm1` | 96 | 720 | 6,724,816 | 153.66 | 8.9161 | 3.9720 | 64 |
| `ettm2` | 96 | 96 | 6,404,704 | 139.94 | 8.7266 | 2.4861 | 64 |
| `ettm2` | 96 | 336 | 6,527,824 | 143.52 | 8.7910 | 3.1424 | 64 |
| `ettm2` | 96 | 720 | 6,724,816 | 153.66 | 8.8382 | 3.0623 | 64 |
| `weather` | 96 | 96 | 6,404,704 | 463.82 | 18.0727 | 5.2285 | 64 |
| `weather` | 96 | 336 | 6,527,824 | 471.26 | 18.3743 | 7.3947 | 64 |
| `weather` | 96 | 720 | 6,724,816 | 481.06 | 18.8469 | 11.3844 | 64 |
| `electricity` | 96 | 96 | 6,404,704 | 805.98 | 115.6640 | 22.7470 | 16 |
| `electricity` | 96 | 336 | 6,527,824 | 823.62 | 110.8795 | 37.8959 | 16 |
| `electricity` | 96 | 720 | 6,724,816 | 849.31 | 114.1830 | 39.9318 | 16 |
| `metropt3` | 96 | 96 | 6,404,704 | 140.35 | 2.7799 | 2.7345 | 64 |
| `metropt3` | 96 | 336 | 6,527,824 | 143.75 | 2.7346 | 3.3013 | 64 |
| `metropt3` | 96 | 720 | 6,724,816 | 151.56 | 2.6639 | 2.7665 | 64 |
| `solar` | 96 | 96 | 6,404,704 | 668.30 | 85.2576 | 16.1533 | 32 |
| `solar` | 96 | 336 | 6,527,824 | 682.69 | 93.9206 | 28.1336 | 32 |
| `solar` | 96 | 720 | 6,724,816 | 705.50 | 93.5178 | 29.7060 | 32 |

MACs were not reported because the available THOP profiling did not cover all operations in the iTransformer model. No MAC value is inferred or fabricated.

## 5. Implementation Notes, Diagnostics, and Failure Cases

### 5.1 Implementation Notes and Failure Cases

- **Upstream adaptation:** the upstream iTransformer implementation is pinned to the specified commit and wrapped by the student model adapter to provide the benchmark interface and map input tensors `[B, L, C]` to forecast tensors `[B, H, C]`. The upstream architecture is not replaced with a different model.
- **Training and checkpoint handling:** MSE loss, FP32, AdamW, gradient clipping, sample-weighted validation selection, early stopping, and in-memory restoration of the best model state are implemented. No `.pt` checkpoint files are written.
- **Other adaptations:** `SAM` and `fuse_bn` are not used. `patch_len` is not applicable to iTransformer. Training uses `drop_last=true`; validation and test use `drop_last=false`, as recorded in data provenance.
- **Runtime recovery:** during the Solar batch execution, a Colab runtime reset interrupted the environment. The benchmark repository and pinned upstream source were restored, and the missing `reformer-pytorch==1.4.4` dependency was installed before rerunning the affected experiment. The incomplete Solar attempt was retained separately as a backup and excluded from canonical aggregation. The replacement run completed successfully and is the canonical run used in the reported results.
- **Run provenance:** the upstream model source remained pinned to commit `c2426e68ca13f74aaec08045c5c724d8ad328124`. Run-level benchmark repository commit and environment details are preserved in each run's provenance. The recovered Solar run records local benchmark repository commit `4cbbf9f`; therefore, the report does not assume that every run used an identical local benchmark repository commit.
- **Duplicate directory:** an additional `electricity/itransformer/L96_H96_s2027 (1)` directory was found with `status=running`. It is not an exact canonical run directory and is excluded from all 72-run audits and result aggregation. The canonical `L96_H96_s2027` run has `status=completed`.
- **Official run status:** all 72 canonical M2 runs completed successfully. The final canonical audit reported 72 completed runs and zero issues.
- **Comparison with the iTransformer paper:** the original paper reports ETTh1 results with lookback `L=96` of MSE/MAE `0.386/0.405` for H=96, `0.487/0.458` for H=336, and `0.503/0.491` for H=720 (Table 10, fixed lookback length 96). The present benchmark reports `0.384890/0.402397`, `0.481375/0.454631`, and `0.504333/0.489446`, respectively. These results are close to the paper's reported values. This comparison is indicative only because implementation, environment, and run protocol may differ. The comparison uses the paper's `L=96` setting, not its separate longer-lookback experiments.
  - Paper: [iTransformer — Inverted Transformers Are Effective for Time Series Forecasting](https://proceedings.iclr.cc/paper_files/paper/2024/file/2ea18fdc667e0ef2ad82b2b4d65147ad-Paper-Conference.pdf).

### 5.2 Convergence Summary
Convergence statistics are aggregated across three canonical seeds for each dataset-horizon pair. The benchmark completed all 72 canonical runs. Across the 24 groups, mean best epoch ranges from 1.00 to 18.33, while mean epochs run ranges from 6.00 to 20.00. The overall averages across dataset-horizon groups are 5.11 for best epoch and 9.81 for epochs run. These values summarize early-stopping behavior and are not individual-run measurements.
Detailed per-group convergence statistics, including standard deviations across seeds, are provided in `diagnostics/convergence_diagnostics_by_horizon.csv`.

### 5.3 Horizon Profile Diagnostics
The horizon profile divides each forecast horizon into four consecutive quarters (Q1–Q4) and summarizes forecast errors within each quarter. The `degradation_q4_over_q1` metric compares Q4 MSE with Q1 MSE. Its mean across the 24 dataset-horizon groups is 1.6430, indicating that Q4 error is higher than Q1 error on average. The per-group values are available in the diagnostics CSV.

### 5.4 Error Distribution and Channel Diagnostics
Error distribution diagnostics include absolute-error and squared-error quantiles (P50, P90, P95, and P99). These quantiles complement aggregate test MSE and MAE by describing the upper tail of the error distribution. Per-channel diagnostics include channel-level MSE and MAE summaries, channel rankings, and individual channel values. The complete 72-run diagnostic records are preserved in `diagnostics/diagnostics_summary.json`; the compact dataset-horizon aggregation is provided in `diagnostics/convergence_diagnostics_by_horizon.csv`.
