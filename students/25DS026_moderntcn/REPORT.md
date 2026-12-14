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
updated: 2026-12-14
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

- Environment: Tesla T4; Python 3.13.18; PyTorch 2.14.1+cu130; CUDA 13.0.

## 2. Dataset Implementation
- Chronological split boundaries: `border1s=[0,8544,11424]`, `border2s=[8640,11520,14400]`. Missing values are handled using train-only forward/backward filling and zero filling, followed by causal forward filling for post-training data. StandardScaler (`ddof=0`) is fitted exclusively on the training partition. Validation and test loaders use `shuffle=False` and `drop_last=False`. Dataset SHA-256 is verified against the manifest. Historical M1 log validation: `6/6 PASS, 0 FAIL`. Loader contract self-check: PASS (no errors).

- **Public SSOT Unit Test (`T-S3-01`):** Executed on 2026-12-13 using `python -m unittest discover -s tests -p "test_public_ssot.py" -v`. Both tests passed (`2/2 PASS, 0 FAIL`) in 2.619 seconds.
- **Canonical Dataset Verification (`T-S3-03`):** All eight canonical datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, MetroPT-3, and Solar) were successfully downloaded and verified against the locked `data/data_manifest.json`. SHA-256 verification: `8/8 PASS, 0 FAIL, 0 MISSING`. The complete data directory was backed up to Google Drive.
- **Model Adapter Verification (`T-S3-05`):** Forward and backward diagnostic checks were performed on Tesla T4 using FP32, seed 2026, synthetic tensors, and the official ModernTCN adapter hyperparameters. All four configurations passed with correct output shapes, finite losses, and zero NaN/Inf in predictions and computed gradients.

| Dataset | L | H | C | Batch size | Forward NaN/Inf | Backward NaN/Inf | Peak VRAM (MB) | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 96 | 7 | 64 | 0 | 0 | 58.17 | PASS |
| `etth1` | 96 | 336 | 7 | 64 | 0 | 0 | 62.21 | PASS |
| `electricity` | 96 | 96 | 321 | 16 | 0 | 0 | 565.00 | PASS |
| `electricity` | 96 | 336 | 321 | 16 | 0 | 0 | 581.34 | PASS |

All four adapter checks passed (`4/4 PASS`) without CUDA out-of-memory errors. The maximum observed peak allocated VRAM was 581.34 MB, and the minimum observed free VRAM after backward was 14131.81 MB out of 14912.69 MB total GPU memory, demonstrating substantial T4 VRAM headroom. These diagnostic checks used synthetic tensors and excluded optimizer updates and full-epoch training; therefore, their memory measurements are not official benchmark efficiency results.



### M2 Dataset Verification

- ETTh1 and ETTh2: official hourly ETT split.
- ETTm1 and ETTm2: official minute-level ETT split.
- Weather, Electricity, MetroPT-3, and Solar:
  chronological 70/10/20 split.
- Dataset SHA-256 verification: 8/8 PASS.
- Dataset pipeline pre-flight: 8/8 PASS.
- Model compatibility pre-flight: 24/24 PASS.
- Final strict artifact validation: 72/72 PASS.
- Experiment matrix coverage: 72/72.
- Required artifact sets: 72/72.
- Available checkpoints: 72/72.
- Public SSOT unit tests: 2/2 PASS.
- M2 backup consistency: 66/66 PASS.
- Approved M1 artifact comparison: 30/30 identical.

The six approved M1 runs retain their original
git_dirty=True metadata. All 66 newly executed
M2 runs have git_dirty=False.

The historical metadata and artifacts were not modified.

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

| Dataset | L | H | Params | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 291204 | 60.0132 | 1.9219 | 2.7616 |
| `etth1` | 96 | 336 | 660084 | 67.1851 | 1.9965 | 2.6462 |
| `etth1` | 96 | 720 | 1250292 | 79.6128 | 2.1242 | 3.1108 |
| `etth2` | 96 | 96 | 291204 | 60.0132 | 2.0074 | 2.4898 |
| `etth2` | 96 | 336 | 660084 | 67.1851 | 2.0252 | 2.4393 |
| `etth2` | 96 | 720 | 1250292 | 78.6362 | 2.0817 | 2.8163 |
| `ettm1` | 96 | 96 | 291204 | 60.0132 | 8.4207 | 2.4905 |
| `ettm1` | 96 | 336 | 660084 | 67.1851 | 8.8936 | 2.7122 |
| `ettm1` | 96 | 720 | 1250292 | 78.6362 | 9.6880 | 3.2034 |
| `ettm2` | 96 | 96 | 291204 | 60.0132 | 8.3195 | 2.7846 |
| `ettm2` | 96 | 336 | 660084 | 67.1851 | 8.8791 | 2.4671 |
| `ettm2` | 96 | 720 | 1250292 | 78.6362 | 9.6502 | 3.0764 |
| `metropt3` | 96 | 96 | 277252 | 55.3467 | 2.5402 | 2.8835 |
| `metropt3` | 96 | 336 | 646132 | 62.3115 | 2.5742 | 2.6541 |
| `metropt3` | 96 | 720 | 1236340 | 73.6064 | 2.5489 | 2.9287 |
| `weather` | 96 | 96 | 513412 | 143.1196 | 23.3288 | 3.1825 |
| `weather` | 96 | 336 | 882292 | 154.0493 | 24.3090 | 4.3153 |
| `weather` | 96 | 720 | 1472500 | 172.1611 | 26.2362 | 5.9749 |
| `electricity` | 96 | 96 | 17332612 | 697.7256 | 161.4925 | 12.4783 |
| `electricity` | 96 | 336 | 17701492 | 719.2124 | 170.9014 | 19.3243 |
| `electricity` | 96 | 720 | 18291700 | 750.2915 | 184.5350 | 22.0811 |
| `solar` | 96 | 96 | 4284804 | 466.8906 | 119.6691 | 9.0337 |
| `solar` | 96 | 336 | 4653684 | 483.0576 | 127.6678 | 16.1138 |
| `solar` | 96 | 720 | 5243892 | 516.7056 | 141.5486 | 18.5696 |

## 5. Implementation Notes and Failure Cases
- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): Direct upstream core instantiation avoids the tuple-valued `c_in` issue. Tensor dimensions are adapted to the benchmark interface. RevIN is enabled. Structural reparameterization is disabled, and its fusion path remains unverified. Unused upstream layers are retained. MACs are estimated from active Conv1d and Linear operations. Peak VRAM is the maximum across seeds, while training and inference times are averaged across seeds. The inspected run recorded `git_dirty=true`; its original metadata is preserved.
- Failed or OOM runs (logged under `dev_25DS026` with `run.log` paths, or state "None"): No official M1 failures. Initial debug validation failed due to incorrect checkpoint metadata, resolved by setting `save_checkpoint=False` and storing checkpoints separately on Google Drive. Debug log: `experiments/dev_25ds026/etth1/moderntcn/L96_H336_s2026/run.log`.
- Comparison with published `ETTh1` numbers in the original ModernTCN study: The reference results are obtained from the authors' official OpenReview response, "Response to Reviewer kELp (Part 2/2)", Q4, dated November 18, 2023, for *ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis* (ICLR 2024). The `ModernTCN(conv)` configuration reports MSE/MAE of 0.368/0.394 at H=96 and 0.391/0.412 at H=336.

| Horizon | Reference MSE | Benchmark MSE (mean ± std) | Relative MSE difference | Reference MAE | Benchmark MAE (mean ± std) | Relative MAE difference |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 0.3680 | 0.3881 ± 0.0027 | +5.46% | 0.3940 | 0.3964 ± 0.0025 | +0.61% |
| 336 | 0.3910 | 0.4803 ± 0.0022 | +22.84% | 0.4120 | 0.4456 ± 0.0015 | +8.16% |

The benchmark results are relatively close to the author-reported results at H=96, particularly for MAE, while larger deviations are observed at H=336. The upstream ETTh1 experiment script uses a look-back length of L=336, whereas this benchmark fixes L=96 for all models. However, the exact look-back length associated with the referenced OpenReview ablation results is not explicitly stated in that table. Furthermore, the authors state in their response to Reviewer exNa that their original evaluation selects the best results from multiple input lengths based on test performance, whereas this benchmark follows a fixed experimental protocol and reports mean ± standard deviation across three predefined seeds (2026, 2027, and 2028), with a maximum training budget of 20 epochs.

Consequently, these numerical differences should be interpreted in the context of potentially different look-back lengths, hyperparameter settings, training budgets, and evaluation protocols. This comparison is provided as an external reference rather than a claim of exact reproduction under identical experimental conditions.

Reference: https://openreview.net/forum?id=vpJMJerXHU

Author response: https://openreview.net/revisions?id=OqB5rEdqMw


### M2 Experimental Findings

- Test MAE increases with forecasting horizon across
  all eight datasets.
- Test MSE increases monotonically across seven of
  the eight datasets.
- ETTh1 exhibits a small non-monotonic MSE difference
  between horizons 336 and 720.
- ETTh2 at H=720 exhibits the largest observed MSE
  standard deviation across the three seeds.
- High-dimensional datasets substantially increase
  the parameter count and computational cost.
- Electricity and Solar account for approximately
  73.15% of completed run duration.
- All official dataset-specific batch sizes were
  preserved on Tesla T4.

### Experiment Duration

- Total completed run duration: 8.0474 hours.
- Newly executed M2 run duration: 8.0091 hours.

These measurements represent the sum of elapsed_sec
from completed experiment artifacts. They do not include
all runtime setup, interruptions, incomplete attempts,
or idle GPU allocation.

### M2 Operational Issues

- Colab runtime interruptions occurred during the
  Electricity experiments.
- Runtime restoration was used to recover the pinned
  source code and persistent experiment workspace.
- Untracked Python bytecode files were removed and
  subsequent runner invocations used Python's -B option.
- A Google Drive temporary-file rename error occurred
  during a Solar experiment attempt.
- Completed runs were preserved and incomplete
  experiments were subsequently completed.

The final validated matrix contains 72 completed runs
and zero failed runs. Earlier interrupted or failed
attempts are distinct from the final validated results.

### Limitations

Results are reported under the fixed benchmark protocol
using three official seeds.

Cross-dataset error magnitudes should not be interpreted
as direct rankings of model quality because dataset
properties differ.

No claim of superiority over other baseline architectures
is made without matched experimental comparisons.

Recorded peak VRAM represents allocated tensor memory,
not necessarily total process-level GPU memory.


### Final M2 Submission Verification

All four public submission oracle gates passed:

- workspace_and_ast: PASS.
- loader_contract (ETTh1): PASS.
- experiment_logs: PASS.
- report_alignment: PASS.

Final strict artifact validation: 72/72 PASS.

The advisor's private numerical-equivalence and
data-leakage evaluation remains separate from these
public self-checks.


### Efficiency Measurement Method

- Parameters: total model parameter count.
- MACs: estimated active Conv1d and Linear operations.
- Peak VRAM: maximum allocated GPU memory across
  the three official seeds.
- Training time: median epoch duration after excluding
  the first warm-up epoch, averaged across three seeds.
- Inference latency: mean test-batch latency,
  averaged across three seeds.
- Completed run duration is not equivalent to total
  GPU allocation time.
