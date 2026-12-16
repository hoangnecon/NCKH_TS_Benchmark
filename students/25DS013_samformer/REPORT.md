---
id: STU-004
title: "SAMformer Baseline Benchmark Report (M1_smoke)"
category: student_report
status: submitted
student_id: 25DS013
student_name: "Phan Ngọc Anh Khôi"
model: samformer
exp_group: baseline_v1
milestone: M1_smoke
baseline_repo_url: https://github.com/romilbert/samformer
baseline_repo_commit: 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
updated: "2026-12-15"
---

# SAMformer Baseline Benchmark Report (M1_smoke)

## 1. Setup and Source Code

- Upstream repository: `https://github.com/romilbert/samformer` at commit `71f10eaa696f2a098798779ee14b6ecd6b69bcd9` (full clone, `git rev-parse HEAD` verified before every session by `run_benchmark.py`).
- Upstream components used: `SAMFormerArchitecture` (`samformer_pytorch/samformer/samformer.py`) and the two-step `SAM` wrapper (`samformer_pytorch/samformer/utils/sam.py`), imported directly from `baselines/SAMformer`.
- Hardware and software: Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18.
- Hyperparameters: batch_size=64, optimizer=AdamW (base) wrapped by SAM with rho=0.5 (non-adaptive), lr=0.001, weight_decay=1e-05, scheduler=none, max epochs=20, patience=5 on sample-weighted val_mse, grad_clip=1.0, loss=MSE (z-scored targets), precision=fp32, revin=True, hid_dim=16; architecture: RevIN, one channel-wise attention layer, residual connection and one linear forecaster.
- Seeds: 2026, 2027, 2028. Look-back L=96; horizons H in (96, 336) on ETTh1.

## 2. Dataset Implementation

- `dataset_pipeline.py` was written independently of `src/datasets`; only `src.datasets.registry` and `src.utils.seed` are imported.
- ETTh1 (`ett_hour` split): border1s=[0, 8544, 11424], border2s=[8640, 11520, 14400]; windows (train/val/test) = 8449/2785/2785 at H=96 and 8209/2545/2545 at H=336, matching the reference table in `data/README.md`.
- Missing values: `nan_count_before_fill` = 0. The pipeline still implements the causal, split-isolated policy (train: ffill, bounded bfill, 0.0; post-train: ffill seeded from the last training row; no dropna, no bfill across splits).
- Scaling: `StandardScaler` (ddof=0) fitted only on rows [0:8640], zero-variance guard, float32 output.
- Loaders: train `shuffle=True` with `torch.Generator(seed)` and `drop_last=(len(train_ds) >= batch_size)`; val/test `shuffle=False`, `drop_last=False`; `num_workers=0`. The file SHA-256 (f18de3ad269c...) was verified against `data/data_manifest.json`.
- Self-check: `scripts/validate_and_aggregate.py --strict` reports 6/6 runs passed, and `scripts/check_submission_format.py --strict` (including the loader contract on `etth1`) was run before opening the pull request.

## 3. Quantitative Results (mean ± std over 3 seeds)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| etth1 | 96 | 96 | 0.3874 ± 0.0005 | 0.3966 ± 0.0008 | 3/3 | f18de3ad269c |
| etth1 | 96 | 336 | 0.4765 ± 0.0009 | 0.4450 ± 0.0005 | 3/3 | f18de3ad269c |

Standard deviation is the sample standard deviation (n-1) over the three seeds, as computed by the repository aggregator.

## 4. Measured Compute Cost

Measured on a single Tesla T4; values are averaged over the three seeds. `Peak VRAM` is `torch.cuda.max_memory_allocated`, `Train` is the median epoch time after one warm-up epoch (one SAM epoch performs two forward/backward passes per batch), `Infer` is the mean test-batch latency after one warm-up batch.

| Dataset | L | H | Params | MACs (batch of 1) | Peak VRAM (MB) | Train (s/epoch) | Infer (ms/batch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| etth1 | 96 | 96 | 21,742 | 156,016 | 19.9 | 1.11 | 0.95 |
| etth1 | 96 | 336 | 45,022 | 317,296 | 23.6 | 1.06 | 0.82 |

## 5. Implementation Notes and Failure Cases

- Adaptation to the benchmark protocol: the upstream demo trains with Adam as the SAM base optimizer, 100 epochs, batch size 256 and look-back 512 on its own ETTh1 split. This benchmark prescribes AdamW as the base optimizer, at most 20 epochs with early stopping (patience 5), a locked batch size of 64 and look-back 96, so absolute numbers are not directly comparable to the upstream demo. The SAM wrapper (rho=0.5, upstream default of the demo) is kept as required by SPEC-009.
- Gradient clipping (max-norm 1.0) is applied after the backward pass of both SAM steps; the logged `train_loss` is the loss of the first (unperturbed) pass and `grad_norm` is the mean pre-clip norm of the first pass.
- The adapter only transposes between the benchmark layout [B, L, C] and the upstream channel-first layout [B, C, L]; no upstream source file was modified. The upstream `requirements.txt` (TensorFlow pins for the paper's Keras code) was not installed; only `tqdm` was added.
- Early stopping: triggered in every run (patience 5, before the 20-epoch cap). Epochs run = [18, 14, 12] at H=96 and [11, 11, 12] at H=336 (one entry per seed); best epochs = [13, 9, 7] and [6, 6, 7] respectively.
- Validation MSE is considerably higher than test MSE for every run (for example about 0.70 vs 0.39 at H=96), consistent with the train-to-validation shift audited in `data/data_manifest.json`; model selection uses validation only.
- Failed or OOM runs: none. One exploratory 1-epoch smoke run was executed under `dev_25ds013` (not part of this submission).
- Comparison with published ETTh1 numbers: the SAMformer paper (Ilbert et al., ICML 2024, arXiv:2402.10198; Table 1 for Test MSE and Appendix B.1 Table 6 for Test MAE, evaluated with look-back L=512 over 5 seeds) reports MSE 0.381±0.003 / MAE 0.402±0.001 at H=96 and MSE 0.423±0.001 / MAE 0.425±0.000 at H=336. Our results use a shorter look-back window L=96 (3 seeds), achieving MSE 0.3874±0.0005 / MAE 0.3966±0.0008 at H=96 and MSE 0.4765±0.0009 / MAE 0.4450±0.0005 at H=336.
