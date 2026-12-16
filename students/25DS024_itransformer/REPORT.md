---
id: STU-002
title: "iTransformer Baseline Benchmark Report (M1_smoke)"
category: student_report
status: submitted
student_id: "25DS024"
student_name: "Nguyễn Trần Thu Sang"
model: "itransformer"
exp_group: "baseline_v1"
milestone: "M1_smoke"
baseline_repo_url: "https://github.com/thuml/iTransformer"
baseline_repo_commit: "c2426e68ca13f74aaec08045c5c724d8ad328124"
updated: 2026-12-15
---

# iTransformer Baseline Benchmark Report (`STU-002`)

## 1. Setup and Source Code

- **Upstream repository:** [thuml/iTransformer](https://github.com/thuml/iTransformer) pinned at commit `c2426e68ca13f74aaec08045c5c724d8ad328124`, entry file `model/iTransformer.py`.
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
  - Batch size: 64; workers: 0.
  - Best checkpoint selection: minimum sample-weighted validation MSE.
  - Best model weights are restored in CPU memory; checkpoint files are not saved.
- **iTransformer architecture:**
  - `d_model=512`, `n_heads=8`, `e_layers=2`, `d_ff=2048`.
  - `factor=1`, `dropout=0.1`.
  - `embed=timeF`, `freq=h`, `activation=gelu`.
  - `use_norm=true` (normalization enabled).
  - `class_strategy=projection`.
  - `patch_len`: not applicable to the original iTransformer architecture.

## 2. Dataset Implementation

- Dataset: ETTh1, 17,420 raw rows and 7 input variables (`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`).
- Dataset SHA-256: `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`; verified against the dataset manifest.
- Chronological split:
  - Train: rows `[0, 8640)`.
  - Validation: rows `[8640, 11520)`.
  - Test: rows `[11520, 14400)`.
  - The dataset loader uses the benchmark's ETT split boundaries and lookback overlap.
- Missing-value handling:
  - Training: forward fill, then backward fill within the training split only, then zero fallback.
  - Validation/test: causal forward fill seeded from the final training observation; no backward filling from future observations.
  - No missing values were present in the raw ETTh1 file.
- Scaling: StandardScaler fitted only on the training slice `[0, 8640)`, using population standard deviation (`ddof=0`); the fitted parameters are reused for validation and test.
- Windowing: lookback `L=96`; prediction horizons `H=96` and `H=336`.
- `drop_last`: training `true`; validation and test `false`.
- Recorded window counts:
  - H=96: train 8,449; validation 2,785; test 2,785.
  - H=336: train 8,209; validation 2,545; test 2,545.
- Dataset pipeline and manifest checks passed during the implementation tests. The official run provenance records `manifest_verified=true` for all six runs.

## 3. Quantitative Results (`mean ± sample std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L  | H   | MSE (mean ± std)  | MAE (mean ± std)  | Seeds | Data SHA-256 (12) |
| ------- | -- | --- | ----------------- | ----------------- | ----- | ----------------- |
| `etth1` | 96 | 96 | 0.3849 ± 0.0024 | 0.4024 ± 0.0010 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4814 ± 0.0039 | 0.4546 ± 0.0011 | `3/3` | `f18de3ad269c` |

All six official runs completed and passed the strict experiment validator.

**Quantile diagnostics:**

- H=96: exact quantiles were computed (`quantiles_exact=true`) for all three seeds.
- H=336: reservoir-sampled quantiles were used (`quantiles_exact=false`) for all three seeds because the number of evaluated elements exceeded the exact-quantile threshold.
- Both horizons contain the required P50/P90/P95/P99 absolute-error and squared-error quantile fields.
- `per_channel`, `horizon_profile`, and `window_error_stats` are present in all six metrics files.

## 4. Measured Compute Cost (1x Tesla T4)

Values below are means across the three official seeds.

| Dataset | L  | H   | Params    | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| ------- | -- | --- | --------- | -------------- | ----------------- | ------------------ |
| `etth1` | 96 | 96  | 6,404,704 | 140.07         | 2.0870            | 2.6929 |
| `etth1` | 96 | 336 | 6,527,824 | 143.52         | 2.1267            | 2.8311 |

MACs were not reported because the available THOP profiling did not cover all operations in the iTransformer model. No MAC value is inferred or fabricated.

## 5. Implementation Notes and Failure Cases

- **Upstream adaptation:** the upstream iTransformer implementation is pinned to the specified commit and wrapped by the student model adapter to provide the benchmark interface and map input tensors `[B, L, C]` to forecast tensors `[B, H, C]`. The upstream architecture is not replaced with a different model.
- **Training and checkpoint handling:** MSE loss, FP32, AdamW, gradient clipping, sample-weighted validation selection, early stopping, and in-memory restoration of the best model state are implemented. No `.pt` checkpoint files are written.
- **Other adaptations:** `SAM` and `fuse_bn` are not used. `patch_len` is not applicable to iTransformer. Training uses `drop_last=true`; validation and test use `drop_last=false`, as recorded in data provenance.
- **Failed or OOM official runs:** None among the six official M1 runs; all six have `status=completed`.
- **Comparison with the iTransformer paper:** the original paper reports ETTh1 results with lookback `L=96` of MSE/MAE `0.386/0.405` for H=96 and `0.487/0.458` for H=336 (Table 10, fixed lookback length 96). The present benchmark reports `0.3849/0.4024` and `0.4814/0.4546`, respectively. These results are close to the paper's reported values and slightly lower in this experiment. This comparison is indicative only because implementation, environment, and run protocol may differ. The comparison uses the paper's `L=96` setting, not its separate longer-lookback experiments.
  - Paper: [iTransformer — Inverted Transformers Are Effective for Time Series Forecasting](https://proceedings.iclr.cc/paper_files/paper/2024/file/2ea18fdc667e0ef2ad82b2b4d65147ad-Paper-Conference.pdf).
