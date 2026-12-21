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

- **Datasets:** ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, MetroPT-3, and Solar.
- **Input dimensions:** Electricity has 321 input variables; Solar has 137. Other dataset dimensions follow the benchmark dataset definitions and are recorded in each run's provenance.
- **Data integrity:** all 72 canonical runs record dataset provenance and successful manifest verification (`manifest_verified=true`).
- **Dataset splitting and windowing:**
  - Chronological train/validation/test splitting follows the benchmark's dataset-specific loader and split definitions.
  - Lookback length: `L=96`.
  - Prediction horizons: `H=96`, `H=336`, and `H=720`.
  - The loader applies the required lookback overlap at split boundaries.
  - Training uses `drop_last=true`; validation and test use `drop_last=false`.
- **Missing-value handling and scaling:**
  - The data pipeline preserves chronological order and applies the benchmark's dataset-specific missing-value handling.
  - StandardScaler is fitted on the training data only, using population standard deviation (`ddof=0`); fitted parameters are reused for validation and test.
  - MetroPT-3 contains 18,282 raw missing values before preprocessing. The raw rows are retained; the dataset is not processed by dropping all rows containing missing values.
- **Batch sizes:** 64 for ETTh1, ETTh2, ETTm1, ETTm2, Weather, and MetroPT-3; 16 for Electricity; 32 for Solar.
- **Window counts, split boundaries, dataset hashes, and preprocessing provenance** are recorded in the individual `data_provenance.json` files for reproducibility.

## 3. Quantitative Results (`mean ± sample std`, 3 seeds `{2026, 2027, 2028}`)

All values below are calculated from the three completed canonical runs for each dataset and horizon. Standard deviations use the sample standard deviation (`ddof=1`).

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds |
| ------- | -- | --- | ---------------- | ---------------- | ----- |
| `etth1` | 96 | 96 | 0.384890 ± 0.002366 | 0.402397 ± 0.001023 | `3/3` |
| `etth1` | 96 | 336 | 0.481375 ± 0.003889 | 0.454631 ± 0.001084 | `3/3` |
| `etth1` | 96 | 720 | 0.504333 ± 0.010389 | 0.489446 ± 0.006258 | `3/3` |
| `etth2` | 96 | 96 | 0.301503 ± 0.002985 | 0.351075 ± 0.001360 | `3/3` |
| `etth2` | 96 | 336 | 0.417421 ± 0.003799 | 0.428670 ± 0.001437 | `3/3` |
| `etth2` | 96 | 720 | 0.426708 ± 0.004169 | 0.445512 ± 0.003092 | `3/3` |
| `ettm1` | 96 | 96 | 0.343306 ± 0.002244 | 0.375367 ± 0.001660 | `3/3` |
| `ettm1` | 96 | 336 | 0.425829 ± 0.010923 | 0.418486 ± 0.003903 | `3/3` |
| `ettm1` | 96 | 720 | 0.496522 ± 0.001322 | 0.458654 ± 0.001205 | `3/3` |
| `ettm2` | 96 | 96 | 0.183465 ± 0.000784 | 0.266394 ± 0.000763 | `3/3` |
| `ettm2` | 96 | 336 | 0.317809 ± 0.004645 | 0.352709 ± 0.001992 | `3/3` |
| `ettm2` | 96 | 720 | 0.417341 ± 0.005490 | 0.408366 ± 0.003515 | `3/3` |
| `weather` | 96 | 96 | 0.179461 ± 0.001012 | 0.219622 ± 0.001575 | `3/3` |
| `weather` | 96 | 336 | 0.282849 ± 0.000968 | 0.300419 ± 0.000565 | `3/3` |
| `weather` | 96 | 720 | 0.359961 ± 0.001339 | 0.351435 ± 0.002154 | `3/3` |
| `electricity` | 96 | 96 | 0.149580 ± 0.001165 | 0.241347 ± 0.001541 | `3/3` |
| `electricity` | 96 | 336 | 0.177249 ± 0.000783 | 0.269905 ± 0.000266 | `3/3` |
| `electricity` | 96 | 720 | 0.210986 ± 0.000824 | 0.300436 ± 0.001300 | `3/3` |
| `metropt3` | 96 | 96 | 0.738893 ± 0.003693 | 0.655486 ± 0.003354 | `3/3` |
| `metropt3` | 96 | 336 | 0.764401 ± 0.002430 | 0.678092 ± 0.000800 | `3/3` |
| `metropt3` | 96 | 720 | 0.788795 ± 0.001639 | 0.697227 ± 0.001298 | `3/3` |
| `solar` | 96 | 96 | 0.208679 ± 0.004115 | 0.241957 ± 0.005965 | `3/3` |
| `solar` | 96 | 336 | 0.255377 ± 0.003519 | 0.280800 ± 0.002061 | `3/3` |
| `solar` | 96 | 720 | 0.257263 ± 0.003144 | 0.279831 ± 0.002220 | `3/3` |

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

## 5. Implementation Notes and Failure Cases

- **Upstream adaptation:** the upstream iTransformer implementation is pinned to the specified commit and wrapped by the student model adapter to provide the benchmark interface and map input tensors `[B, L, C]` to forecast tensors `[B, H, C]`. The upstream architecture is not replaced with a different model.
- **Training and checkpoint handling:** MSE loss, FP32, AdamW, gradient clipping, sample-weighted validation selection, early stopping, and in-memory restoration of the best model state are implemented. No `.pt` checkpoint files are written.
- **Other adaptations:** `SAM` and `fuse_bn` are not used. `patch_len` is not applicable to iTransformer. Training uses `drop_last=true`; validation and test use `drop_last=false`, as recorded in data provenance.
- **Runtime recovery:** during the Solar batch execution, a Colab runtime reset interrupted the environment. The benchmark repository and pinned upstream source were restored, and the missing `reformer-pytorch==1.4.4` dependency was installed before rerunning the affected experiment. The incomplete Solar attempt was retained separately as a backup and excluded from canonical aggregation. The replacement run completed successfully and is the canonical run used in the reported results.
- **Run provenance:** the upstream model source remained pinned to commit `c2426e68ca13f74aaec08045c5c724d8ad328124`. Run-level benchmark repository commit and environment details are preserved in each run's provenance. The recovered Solar run records local benchmark repository commit `4cbbf9f`; therefore, the report does not assume that every run used an identical local benchmark repository commit.
- **Duplicate directory:** an additional `electricity/itransformer/L96_H96_s2027 (1)` directory was found with `status=running`. It is not an exact canonical run directory and is excluded from all 72-run audits and result aggregation. The canonical `L96_H96_s2027` run has `status=completed`.
- **Official run status:** all 72 canonical M2 runs completed successfully. The final canonical audit reported 72 completed runs and zero issues.
- **Comparison with the iTransformer paper:** the original paper reports ETTh1 results with lookback `L=96` of MSE/MAE `0.386/0.405` for H=96 and `0.487/0.458` for H=336 (Table 10, fixed lookback length 96). The present benchmark reports `0.384890/0.402397` and `0.481375/0.454631`, respectively. These results are close to the paper's reported values. This comparison is indicative only because implementation, environment, and run protocol may differ. The comparison uses the paper's `L=96` setting, not its separate longer-lookback experiments.
  - Paper: [iTransformer — Inverted Transformers Are Effective for Time Series Forecasting](https://proceedings.iclr.cc/paper_files/paper/2024/file/2ea18fdc667e0ef2ad82b2b4d65147ad-Paper-Conference.pdf).
