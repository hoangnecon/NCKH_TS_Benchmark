---
id: STU-003
title: "ModernTCN Baseline Benchmark Report (M2_full)"
category: student_report
status: submitted
student_id: "25DS026"
student_name: "Huỳnh Thanh Sơn"
model: "moderntcn"
exp_group: "baseline_v1"
milestone: "M2_full"
baseline_repo_url: "https://github.com/luodhhh/ModernTCN"
baseline_repo_commit: "56a9a2c018385cd5acef015378cae7f084d1b11c"
updated: 2026-12-15
---

# ModernTCN Baseline Benchmark Report (`STU-003`)

## 1. Setup and Source Code
- Upstream repository: `https://github.com/luodhhh/ModernTCN` @ `56a9a2c018385cd5acef015378cae7f084d1b11c` (`ModernTCN-Long-term-forecasting/models/ModernTCN.py`)
- Hardware: Tesla T4 (14912.7 MB), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0.
- Training & architecture hyperparameters: `batch_size=64` (Solar=32 and Electricity=16 for M2), `lr=0.0001`, `optimizer=AdamW`, `weight_decay=0.01`, `scheduler=None`, `max_epochs=20`, `patience=5`, `grad_clip=1.0`, `precision=FP32`, `loss=MSELoss`, `num_workers=0`, `revin=True`, `patch_size=8`, `patch_stride=4`, `stem_ratio=6`, `downsample_ratio=2`, `ffn_ratio=1`, `num_blocks=[1]`, `large_size=[51]`, `small_size=[5]`, `dims=[64,64,64,64]`, `dw_dims=[256,256,256,256]`, `backbone_dropout=0.3`, `head_dropout=0.0`, `affine=False`, `subtract_last=False`, `freq=h`, `individual=False`, `use_multi_scale=False`, `small_kernel_merged=False`, `call_structural_reparam=False`.


### M2 Environment and Provenance

- Benchmark commit: `614a48a0ce12d89a638050d104a14eea363f4b70`.
- ModernTCN commit: `56a9a2c018385cd5acef015378cae7f084d1b11c`.
- Approved historical M1 runs: 6.
- Newly executed M2 runs with clean Git: 66.

## 2. Dataset Implementation

### 2.1. Chronological Splits and Dataset Integrity

All eight canonical datasets were verified against the
locked SHA-256 checksums in `data/data_manifest.json`.

ETTh1 and ETTh2 use the official hourly ETT split:
12 months for training, 4 months for validation, and
4 months for testing.

ETTm1 and ETTm2 use the corresponding 15-minute ETT
split with four observations per hour.

MetroPT-3, Weather, Electricity, and Solar use the
chronological `custom_70_10_20` policy.

For custom datasets, the training and test lengths are
obtained from the integer portions of 70% and 20% of
the total observations, respectively. The remaining
observations form the validation partition.

Validation and test input windows may include the
preceding 96 observations as historical context.
Forecast targets remain inside their assigned partitions.

| Dataset | Split policy | Rows | Channels | border1s | border2s | Scaler fit slice | Raw NaNs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `etth1` | ett_hour | 17,420 | 7 | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `[0, 8640]` | 0 |
| `etth2` | ett_hour | 17,420 | 7 | `[0, 8544, 11424]` | `[8640, 11520, 14400]` | `[0, 8640]` | 0 |
| `ettm1` | ett_minute | 69,680 | 7 | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `[0, 34560]` | 0 |
| `ettm2` | ett_minute | 69,680 | 7 | `[0, 34464, 45984]` | `[34560, 46080, 57600]` | `[0, 34560]` | 0 |
| `metropt3` | custom_70_10_20 | 17,809 | 6 | `[0, 12370, 14152]` | `[12466, 14248, 17809]` | `[0, 12466]` | 18,282 |
| `weather` | custom_70_10_20 | 52,696 | 21 | `[0, 36791, 42061]` | `[36887, 42157, 52696]` | `[0, 36887]` | 0 |
| `electricity` | custom_70_10_20 | 26,304 | 321 | `[0, 18316, 20948]` | `[18412, 21044, 26304]` | `[0, 18412]` | 0 |
| `solar` | custom_70_10_20 | 52,560 | 137 | `[0, 36696, 41952]` | `[36792, 42048, 52560]` | `[0, 36792]` | 0 |

The boundaries are reported for the fixed look-back
length L=96. The StandardScaler is fitted exclusively
on the training slice with population standard
deviation (ddof=0).

### 2.2. Missing Values and Input Processing

Solar is read from `solar_AL.txt` without a header,
with the 137 feature columns named `ch_0` through
`ch_136`.

MetroPT-3 contains 18,282 missing feature cells out of
106,854 cells before imputation.

| Partition | Rows | Feature cells | NaNs | Missing rate |
| --- | --- | --- | --- | --- |
| Full dataset | 17,809 | 106,854 | 18,282 | 17.1093% |
| Train | 12,466 | 74,796 | 12,558 | 16.7897% |
| Validation | 1,782 | 10,692 | 1,338 | 12.5140% |
| Test | 3,561 | 21,366 | 4,386 | 20.5279% |

All six MetroPT-3 channels contain 3,047 missing values
each. In the non-overlapping test partition, each channel
contains 731 missing values.

The missing-value policy is isolated at `train_end`:

- Training data: forward fill, backward fill within
  training only, followed by zero filling if necessary.
- Post-training data: causal forward filling initialized
  from the last processed training observation.
- No rows are removed using `dropna()`.
- No backward filling is performed across the training
  boundary or within validation/test data.

The test missing-value rate of 20.5279% exceeds the
training rate of 16.7897%. This is a relevant difference
in data quality between partitions, but does not by
itself establish the cause of forecasting errors.

### 2.3. DataLoader and Adapter Verification

Training uses seeded random sampling and the official
dataset-specific batch size. Validation and testing use
`shuffle=False` and `drop_last=False`.

The M1 adapter diagnostic checks covered ETTh1 and
Electricity at H=96 and H=336 using synthetic FP32
inputs on Tesla T4. All four forward/backward checks
passed with correct output shapes and finite losses
and gradients.

The maximum diagnostic peak allocated memory was
581.34 MB. These synthetic checks are distinct from
the official benchmark efficiency measurements.

### 2.4. Final Dataset and Artifact Verification

- Dataset SHA-256 verification: 8/8 PASS.
- Dataset pipeline pre-flight: 8/8 PASS.
- Model compatibility pre-flight: 24/24 PASS.
- Final strict artifact validation: 72/72 PASS.
- Required artifact sets: 72/72.
- Available official checkpoints: 72/72.
- Public SSOT unit tests: 2/2 PASS.
- M2 backup consistency: 66/66 PASS.
- Approved M1 artifact comparison: 30/30 identical.

The six approved M1 runs retain their historical
`git_dirty=True` metadata. All 66 newly executed M2
runs recorded `git_dirty=False`. The historical
artifacts were not modified.

The advisor's review dated 2026-12-15 confirmed that
all 24 configurations matched the required window
counts and that no data leakage was detected.

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3881 ± 0.0027 | 0.3964 ± 0.0025 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4803 ± 0.0022 | 0.4456 ± 0.0015 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 720 | 0.4787 ± 0.0021 | 0.4642 ± 0.0015 | `3/3` | `f18de3ad269c` |
| `etth2` | 96 | 96 | 0.2928 ± 0.0020 | 0.3409 ± 0.0010 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 336 | 0.4223 ± 0.0078 | 0.4297 ± 0.0049 | `3/3` | `a3dc2c597b92` |
| `etth2` | 96 | 720 | 0.4339 ± 0.0191 | 0.4468 ± 0.0119 | `3/3` | `a3dc2c597b92` |
| `ettm1` | 96 | 96 | 0.3133 ± 0.0020 | 0.3560 ± 0.0021 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 336 | 0.4069 ± 0.0005 | 0.4108 ± 0.0014 | `3/3` | `6ce1759b1a18` |
| `ettm1` | 96 | 720 | 0.4725 ± 0.0008 | 0.4493 ± 0.0018 | `3/3` | `6ce1759b1a18` |
| `ettm2` | 96 | 96 | 0.1712 ± 0.0008 | 0.2532 ± 0.0008 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 336 | 0.2994 ± 0.0009 | 0.3375 ± 0.0010 | `3/3` | `db973ca252c6` |
| `ettm2` | 96 | 720 | 0.4045 ± 0.0050 | 0.3990 ± 0.0035 | `3/3` | `db973ca252c6` |
| `metropt3` | 96 | 96 | 0.7240 ± 0.0067 | 0.6506 ± 0.0046 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 336 | 0.7543 ± 0.0146 | 0.6684 ± 0.0059 | `3/3` | `fc65fdaeac4f` |
| `metropt3` | 96 | 720 | 0.7723 ± 0.0022 | 0.6893 ± 0.0037 | `3/3` | `fc65fdaeac4f` |
| `weather` | 96 | 96 | 0.1550 ± 0.0007 | 0.2026 ± 0.0010 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 336 | 0.2612 ± 0.0008 | 0.2899 ± 0.0005 | `3/3` | `34ee981d0731` |
| `weather` | 96 | 720 | 0.3422 ± 0.0006 | 0.3421 ± 0.0006 | `3/3` | `34ee981d0731` |
| `electricity` | 96 | 96 | 0.1511 ± 0.0025 | 0.2515 ± 0.0028 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 336 | 0.1815 ± 0.0006 | 0.2785 ± 0.0009 | `3/3` | `7e45845d54c5` |
| `electricity` | 96 | 720 | 0.2082 ± 0.0007 | 0.3035 ± 0.0027 | `3/3` | `7e45845d54c5` |
| `solar` | 96 | 96 | 0.2218 ± 0.0026 | 0.2835 ± 0.0035 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 336 | 0.2772 ± 0.0015 | 0.3186 ± 0.0033 | `3/3` | `230327ef72d2` |
| `solar` | 96 | 720 | 0.2809 ± 0.0040 | 0.3207 ± 0.0044 | `3/3` | `230327ef72d2` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Batch Size | Params | MACs | Peak VRAM (MB) | Train (s/epoch) | Infer (ms/batch) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `etth1` | 96 | 96 | 64 | 291,204 | 3,247,104 | 60.01 | 1.92 | 2.76 |
| `etth1` | 96 | 336 | 64 | 660,084 | 5,827,584 | 67.19 | 2.00 | 2.65 |
| `etth1` | 96 | 720 | 64 | 1,250,292 | 9,956,352 | 79.61 | 2.12 | 3.11 |
| `etth2` | 96 | 96 | 64 | 291,204 | 3,247,104 | 60.01 | 2.01 | 2.49 |
| `etth2` | 96 | 336 | 64 | 660,084 | 5,827,584 | 67.19 | 2.03 | 2.44 |
| `etth2` | 96 | 720 | 64 | 1,250,292 | 9,956,352 | 78.64 | 2.08 | 2.82 |
| `ettm1` | 96 | 96 | 64 | 291,204 | 3,247,104 | 60.01 | 8.42 | 2.49 |
| `ettm1` | 96 | 336 | 64 | 660,084 | 5,827,584 | 67.19 | 8.89 | 2.71 |
| `ettm1` | 96 | 720 | 64 | 1,250,292 | 9,956,352 | 78.64 | 9.69 | 3.20 |
| `ettm2` | 96 | 96 | 64 | 291,204 | 3,247,104 | 60.01 | 8.32 | 2.78 |
| `ettm2` | 96 | 336 | 64 | 660,084 | 5,827,584 | 67.19 | 8.88 | 2.47 |
| `ettm2` | 96 | 720 | 64 | 1,250,292 | 9,956,352 | 78.64 | 9.65 | 3.08 |
| `metropt3` | 96 | 96 | 64 | 277,252 | 2,764,800 | 55.35 | 2.54 | 2.88 |
| `metropt3` | 96 | 336 | 64 | 646,132 | 4,976,640 | 62.31 | 2.57 | 2.65 |
| `metropt3` | 96 | 720 | 64 | 1,236,340 | 8,515,584 | 73.61 | 2.55 | 2.93 |
| `weather` | 96 | 96 | 64 | 513,412 | 10,644,480 | 143.12 | 23.33 | 3.18 |
| `weather` | 96 | 336 | 64 | 882,292 | 18,385,920 | 154.05 | 24.31 | 4.32 |
| `weather` | 96 | 720 | 64 | 1,472,500 | 30,772,224 | 172.16 | 26.24 | 5.97 |
| `electricity` | 96 | 96 | 16 | 17,332,612 | 458,542,080 | 697.73 | 161.49 | 12.48 |
| `electricity` | 96 | 336 | 16 | 17,701,492 | 576,875,520 | 719.21 | 170.90 | 19.32 |
| `electricity` | 96 | 720 | 16 | 18,291,700 | 766,209,024 | 750.29 | 184.54 | 22.08 |
| `solar` | 96 | 96 | 32 | 4,284,804 | 118,262,784 | 466.89 | 119.67 | 9.03 |
| `solar` | 96 | 336 | 32 | 4,653,684 | 168,766,464 | 483.06 | 127.67 | 16.11 |
| `solar` | 96 | 720 | 32 | 5,243,892 | 249,572,352 | 516.71 | 141.55 | 18.57 |

### 4.1. Efficiency Measurement Method

The measurements follow the approved implementation in
`students/25DS026_moderntcn/run_benchmark.py`.

- **Batch Size:** 64 for ETT, Weather and MetroPT-3;
  32 for Solar; 16 for Electricity.
- **Params:** Total number of elements returned by
  `model.parameters()`. This includes registered
  upstream modules that are inactive in the configured
  forward graph, such as unused multi-scale, downsampling
  and temporal-patch components. The advisor identified
  approximately 51,364 inactive parameters as a relevant
  source of parameter-count inflation; the exact inactive
  count is not assumed identical for every configuration.
- **MACs:** Estimated active Conv1d and Linear multiply-
  accumulate operations from a single forward pass with
  batch size one. Inactive layers and operations outside
  the counting hooks are not included.
- **Peak VRAM:** Maximum PyTorch allocated CUDA memory,
  calculated using bytes divided by 1024 squared and
  reported as MB in the benchmark schema. The maximum
  across the three seeds is used.
- **Train (s/epoch):** Synchronized wall-clock epoch
  duration, including training, validation through
  `evaluate()`, and copying the best `state_dict` to CPU
  when validation MSE improves. This is not pure
  training-only time. Each run reports the median epoch
  duration after excluding its first epoch, and the
  three run-level values are averaged.
- **Infer (ms/batch):** Mean synchronized model-forward
  latency across all test batches, including the first
  batch and any smaller final batch. The model remains
  unfused (`small_kernel_merged=False`). Input transfers
  and metric accumulation are outside the timed forward
  interval. Run-level means are averaged across seeds.

Comparisons with other baselines should account for
batch size, inactive parameters, MAC-counting scope,
and differences in measurement methodology.

## 5. Implementation Notes and Failure Cases

### 5.1. Upstream Compatibility and Structural Reparameterization

The adapter directly instantiates the upstream ModernTCN
core to avoid the tuple-valued `c_in` compatibility issue.
Tensor dimensions are adapted to the benchmark interface,
and RevIN remains enabled.

The pinned upstream `ModernTCN.py` implementation contains
two compatibility problems in `PaddingTwoEdge1d`
(lines 87–98):

1. `torch.cat` is called using `dims=-1` rather than
   the supported `dim=-1` argument.
2. Padding tensors are constructed without preserving
   the input tensor's device, which can create CPU
   tensors when the input is on CUDA.

This function is used by the equivalent-kernel fusion
path during structural reparameterization.

Consequently, the benchmark retains
`small_kernel_merged=False` and
`call_structural_reparam=False` to avoid the incompatible
fusion path without modifying the pinned upstream source.

Source:
https://github.com/luodhhh/ModernTCN/blob/56a9a2c018385cd5acef015378cae7f084d1b11c/ModernTCN-Long-term-forecasting/models/ModernTCN.py#L87-L110

### 5.2. Comparison with Published ModernTCN Results

The primary reference is:

Donghao Luo and Xue Wang. *ModernTCN: A Modern Pure
Convolution Structure for General Time Series Analysis.*
International Conference on Learning Representations
(ICLR), 2024.

https://openreview.net/forum?id=vpJMJerXHU

The H=96 and H=336 reference values below are retained
from the approved M1 comparison, which attributed them
to the authors' response to Reviewer kELp, Part 2/2,
Q4, for the ModernTCN(conv) configuration.

| Horizon | Reference MSE | Benchmark MSE (mean ± std) | Relative MSE difference | Reference MAE | Benchmark MAE (mean ± std) | Relative MAE difference |
| --- | --- | --- | --- | --- | --- | --- |
| 96 | 0.3680 | 0.3881 ± 0.0027 | +5.47% | 0.3940 | 0.3964 ± 0.0025 | +0.61% |
| 336 | 0.3910 | 0.4803 ± 0.0022 | +22.84% | 0.4120 | 0.4456 ± 0.0015 | +8.15% |
| 720 | N/A | 0.4787 ± 0.0021 | N/A | N/A | 0.4642 ± 0.0015 | N/A |

The corresponding H=720 value for this particular
reference configuration has not been independently
verified and is therefore reported as N/A.

The upstream ETTh1 script uses L=336, whereas this
benchmark fixes L=96. The exact look-back length of
the referenced author-response table is not established
here.

Differences in look-back length, hyperparameters,
training budgets and evaluation protocols prevent
these numbers from being interpreted as a strictly
controlled reproduction comparison.

### 5.3. Convergence Analysis

| Dataset | Runs | Best epoch (min/median/max) | Epochs ran (min/median/max) | Best epoch = 20 | Epochs ran = 20 |
| --- | --- | --- | --- | --- | --- |
| `etth1` | 9 | 2 / 5 / 14 | 7 / 10 / 19 | 0/9 | 0/9 |
| `etth2` | 9 | 1 / 3 / 9 | 6 / 8 / 14 | 0/9 | 0/9 |
| `ettm1` | 9 | 12 / 14 / 17 | 17 / 19 / 20 | 0/9 | 4/9 |
| `ettm2` | 9 | 3 / 8 / 16 | 8 / 13 / 20 | 0/9 | 1/9 |
| `metropt3` | 9 | 6 / 18 / 20 | 11 / 20 / 20 | 3/9 | 5/9 |
| `weather` | 9 | 12 / 14 / 18 | 17 / 19 / 20 | 0/9 | 3/9 |
| `electricity` | 9 | 2 / 3 / 5 | 7 / 8 / 10 | 0/9 | 0/9 |
| `solar` | 9 | 2 / 2 / 3 | 7 / 7 / 8 | 0/9 | 0/9 |

MetroPT-3 exhibits comparatively late validation
improvements under the fixed 20-epoch training budget.
Three of its nine runs achieved their best validation
MSE at epoch 20, while five runs reached the epoch limit.

The three epoch-20 best cases were:

- H=96, seed 2026.
- H=336, seed 2026.
- H=336, seed 2028.

Their final epochs continued to improve validation MSE.
This suggests that the fixed training budget may limit
convergence in some configurations, but no additional
training is performed under the official protocol.

For ETTh2 at H=720, seed 2026 achieved its best validation
MSE at epoch 1 and stopped after epoch 6. The other
two seeds achieved their best results at epochs 2 and 7.

This variation in validation convergence accompanies
the relatively large test MSE standard deviation of
0.0191. The data do not establish a unique causal
explanation for the seed variability.

Electricity achieved best epochs between 2 and 5
(median 3), while Solar achieved best epochs between
2 and 3 (median 2).

Although these datasets converge in fewer epochs,
their smaller batch sizes result in many optimizer
updates per epoch:

- Electricity: 1,099–1,138 steps per epoch.
- Solar: 1,124–1,143 steps per epoch.

Their large channel counts also increase the
channel-mixing ConvFFN2 parameter and computation
requirements. These observations provide context for
their convergence behavior and high epoch durations,
rather than demonstrating a causal mechanism.

### 5.4. Forecast Error Diagnostics

The diagnostics are derived from the official
`per_channel`, `horizon_profile`, and `error_quantiles`
fields in the completed experiment artifacts.

**Per-channel errors.** Motor_current is the channel
with the highest MSE in all nine MetroPT-3 runs.
Its mean worst-channel MSE across seeds increases
from 1.0378 at H=96 to 1.1537 at H=336 and 1.1960
at H=720. This demonstrates persistent channel-level
error heterogeneity.

**Within-horizon degradation.** The mean fourth-quartile
MSE exceeds the mean first-quartile MSE in all 24
configurations. Weather at H=336 has a mean per-seed
Q4/Q1 MSE ratio of approximately 2.29, indicating
larger errors toward the end of its forecast window.

**Error quantiles.** For Weather, mean per-seed absolute
error P95 increases from 0.6971 at H=96 to 1.2089 at
H=720. For MetroPT-3, the corresponding values are
1.6447 and 1.6899.

Quantile summaries are averages of run-level quantile
estimates, not quantiles recomputed over pooled
predictions from all three seeds.

These diagnostics identify patterns of forecasting
difficulty without establishing superiority over
other baseline architectures.

### 5.5. Overall Experimental Findings

- MAE increases with forecast horizon across all
  eight datasets.
- MSE increases monotonically across seven datasets.
- ETTh1 MSE changes from 0.4803 at H=336 to 0.4787
  at H=720, an absolute difference of approximately
  0.0016. This is small relative to the observed
  across-seed standard deviations of approximately
  0.0022 and 0.0021, respectively, and is not evidence
  of a statistically established improvement.
- High-dimensional Electricity and Solar incur
  substantially higher parameter counts and
  computational costs.
- Electricity and Solar account for approximately
  73.15% of completed official run duration.

### 5.6. Operational Issues and Recovery

During M1, initial debug validation failed because
`save_checkpoint=True` conflicted with the benchmark
checkpoint storage policy.

The issue was resolved by using `save_checkpoint=False`
in the experiment configuration while retaining
external checkpoint storage.

Debug log:
`backups/dev_25ds026/etth1/moderntcn/L96_H336_s2026/run.log`.

During M2, the following operational interruptions
were observed:

- Electricity, H=336: Colab runtime interruption.
- Solar, H=336, seed 2028: Google Drive I/O error
  during a temporary-file rename operation.
- Generated Python bytecode was removed, and subsequent
  benchmark invocations used Python's `-B` flag.

The pinned environment was restored after interruptions.
Completed runs were preserved and incomplete runs were
executed again from the beginning.

All 72 final official runs completed successfully.
Earlier interrupted attempts are distinct from the
final validated experiment matrix.

Additional recovery details are recorded in
`DEBUG_NOTES.md` in the shared Drive submission folder.

### 5.7. Experiment Duration

- Total completed official run duration: 8.0474 hours.
- Newly executed M2 run duration: 8.0091 hours.
- M2 wall-clock span including interruptions:
  approximately 11.66 hours, as confirmed by the advisor.

Completed run duration is the sum of logged
`elapsed_sec`. It does not represent total GPU allocation
time or active contributor working hours.

### 5.8. Limitations

Results are conditional on the fixed benchmark protocol,
three predefined seeds, and a maximum of 20 epochs.

Cross-dataset error magnitudes should not be interpreted
as direct rankings of model quality.

No claim of superiority over other architectures is
made without matched experimental comparisons.

The checkpoint audit confirmed file availability,
unique official run identifiers and non-zero file sizes.
Checkpoint deserialization was not part of that audit.

### 5.9. Final Verification

Public submission oracle:

- workspace_and_ast: PASS.
- loader_contract: PASS.
- experiment_logs: PASS.
- report_alignment: PASS.

The advisor's review dated 2026-12-15 confirmed:

- Private advisor oracle: 4/4 PASS.
- Strict log validation: 72/72 PASS, 0 FAIL.
- Dataset SHA-256 verification: 8/8 PASS.
- Window-count verification: 24/24 PASS.
- No detected data leakage.

The advisor requested documentation, Tracker and Drive
corrections without requiring source-code changes
or additional model training.
