---
id: STU-003
title: "ModernTCN Baseline Benchmark Report (M1_smoke)"
category: student_report
status: submitted
student_id: "25DS026"
student_name: "Huỳnh Thanh Sơn"
model: "moderntcn"
exp_group: "baseline_v1"
milestone: "M1_smoke"
baseline_repo_url: "https://github.com/luodhhh/ModernTCN"
baseline_repo_commit: "56a9a2c018385cd5acef015378cae7f084d1b11c"
updated: 2026-12-12
---

# ModernTCN Baseline Benchmark Report (`STU-003`)

## 1. Setup and Source Code
- Upstream repository: `https://github.com/luodhhh/ModernTCN` @ `56a9a2c018385cd5acef015378cae7f084d1b11c` (`ModernTCN-Long-term-forecasting/models/ModernTCN.py`)
- Hardware: Tesla T4 (14912.7 MB), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0.
- Training & architecture hyperparameters: `batch_size=64` (Solar=32 and Electricity=16 for M2), `lr=0.0001`, `optimizer=AdamW`, `weight_decay=0.01`, `scheduler=None`, `max_epochs=20`, `patience=5`, `grad_clip=1.0`, `precision=FP32`, `loss=MSELoss`, `num_workers=0`, `revin=True`, `patch_size=8`, `patch_stride=4`, `stem_ratio=6`, `downsample_ratio=2`, `ffn_ratio=1`, `num_blocks=[1]`, `large_size=[51]`, `small_size=[5]`, `dims=[64,64,64,64]`, `dw_dims=[256,256,256,256]`, `backbone_dropout=0.3`, `head_dropout=0.0`, `affine=False`, `subtract_last=False`, `freq=h`, `individual=False`, `use_multi_scale=False`, `small_kernel_merged=False`, `call_structural_reparam=False`.

## 2. Dataset Implementation
- Chronological split boundaries: `border1s=[0,8544,11424]`, `border2s=[8640,11520,14400]`. Missing values are handled using train-only forward/backward filling and zero filling, followed by causal forward filling for post-training data. StandardScaler (`ddof=0`) is fitted exclusively on the training partition. Validation and test loaders use `shuffle=False` and `drop_last=False`. Dataset SHA-256 is verified against the manifest. Official log validation: `6/6 PASS, 0 FAIL`. Loader contract self-check: PASS (no errors).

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

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3881 ± 0.0027 | 0.3964 ± 0.0025 | `3/3` | `f18de3ad269c` |
| `etth1` | 96 | 336 | 0.4803 ± 0.0022 | 0.4456 ± 0.0015 | `3/3` | `f18de3ad269c` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Params | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 291204 | 60.0132 | 1.9219 | 2.7616 |
| `etth1` | 96 | 336 | 660084 | 67.1851 | 1.9965 | 2.6462 |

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
