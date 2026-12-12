---
id: STU-004
title: "SAMformer Baseline Benchmark Report (M1_smoke)"
category: student_report
status: draft
student_id: "25DS013"
student_name: "Phan Ngọc Anh Khôi"
model: "samformer"
exp_group: "baseline_v1"
milestone: "M1_smoke"
baseline_repo_url: "https://github.com/romilbert/samformer"
baseline_repo_commit: "71f10eaa696f2a098798779ee14b6ecd6b69bcd9"
updated: 2026-12-12
---

# SAMformer Baseline Benchmark Report (`STU-004`)

## 1. Setup and Source Code
- Upstream repository: `https://github.com/romilbert/samformer` @ `71f10eaa696f2a098798779ee14b6ecd6b69bcd9` (`samformer_pytorch/samformer/samformer.py`)
- Hardware: `<fill gpu_name (Tesla T4), torch_version, cuda_version>`
- Training & architecture hyperparameters: `<fill batch_size (default/high-dim), lr, optimizer, weight_decay, scheduler, epochs, patience, grad_clip, precision, revin, d_model/e_layers/patch_len/dropout>`

## 2. Dataset Implementation
- `<fill summary of chronological split borders, causal NaN handling, train-only StandardScaler (ddof=0), drop_last=False, and self-check verification output>`

## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | `<fill 0.0000 ± 0.0000>` | `<fill 0.0000 ± 0.0000>` | `3/3` | `<fill 12-char sha256>` |
| `etth1` | 96 | 336 | `<fill 0.0000 ± 0.0000>` | `<fill 0.0000 ± 0.0000>` | `3/3` | `<fill 12-char sha256>` |

## 4. Measured Compute Cost (1x Tesla T4)

| Dataset | L | H | Params | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `etth1` | 96 | 96 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| `etth1` | 96 | 336 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |

## 5. Implementation Notes and Failure Cases
- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): `<fill>`
- Failed or OOM runs (logged under `dev_25DS013` with `run.log` paths, or state "None"): `<fill>`
- Comparison with published `ETTh1` numbers in `SAMformer_Sharpness_Aware_Transformer.pdf` (explicitly note lookback $L$ difference if the paper headlines $L=336$ or $L=512$): `<fill>`
