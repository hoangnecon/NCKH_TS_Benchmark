---
id: SPEC-010
title: "Baseline Benchmark Assignment, Submission Structure, and Verification"
category: spec
status: active
version: "2.2"
created: 2026-12-12
updated: 2026-12-12
tags: [students, benchmark, submission, yaml-id, verification]
related: [SPEC-009]
---

# Baseline Benchmark Assignment, Submission Structure, and Verification

This specification defines the benchmark assignments, workspace layout, reporting format, and verification criteria for the four K25 baseline contributors.

Each contributor clones their assigned upstream repository at its exact pinned commit, implements their own data pipeline and model adapter, runs the benchmark on **1x NVIDIA Tesla T4**, and logs standardized outputs following [`DATA_AND_EXPERIMENT_CONTRACT.md`](DATA_AND_EXPERIMENT_CONTRACT.md) (`SPEC-009`).

---

## 1. Assignments, Report IDs, and Branches

| Report ID | Student ID | Contributor | Model | Workspace Directory | Git Branch | Pinned Upstream Repository |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `STU-001` | `25DS010` | Phan Khánh Hưng | `patchtst` | `students/25DS010_patchtst/` | `bench/25DS010-patchtst` | `https://github.com/yuqinie98/PatchTST` @ `204c21efe0b39603ad6e2ca640ef5896646ab1a9` |
| `STU-002` | `25DS024` | Nguyễn Trần Thu Sang | `itransformer` | `students/25DS024_itransformer/` | `bench/25DS024-itransformer` | `https://github.com/thuml/iTransformer` @ `c2426e68ca13f74aaec08045c5c724d8ad328124` |
| `STU-003` | `25DS026` | Huỳnh Thanh Sơn | `moderntcn` | `students/25DS026_moderntcn/` | `bench/25DS026-moderntcn` | `https://github.com/luodhhh/ModernTCN` @ `56a9a2c018385cd5acef015378cae7f084d1b11c` |
| `STU-004` | `25DS013` | Phan Ngọc Anh Khôi | `samformer` | `students/25DS013_samformer/` | `bench/25DS013-samformer` | `https://github.com/romilbert/samformer` @ `71f10eaa696f2a098798779ee14b6ecd6b69bcd9` |

---

## 2. Benchmark Scope and Milestones

- `exp_group`: `baseline_v1` (use `dev_<student_id>` with `is_official=False` for debugging or failed/OOM triage).
- Lookback $L = 96$, horizons $H \in \{96, 336, 720\}$, seeds `{2026, 2027, 2028}`.
- Follow the shared T4 training defaults in `SPEC-009 §2` (`MSELoss`, `FP32`, `patience=5`, locked `batch_size`: `64` on ETT/Weather/MetroPT-3, `32` on `solar`, `16` on `electricity`).
- Save best `.pt` checkpoints and Colab notebooks to your shared Google Drive folder if desired for inspection; **never** commit `.pt`/`.pth` checkpoints or plot/figure files into GitHub `experiments/` run directories.

| Milestone | Datasets | Horizons ($H$) | Runs / Model | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `M1_smoke` | `etth1` | `{96, 336}` | 6 | Verify dataset pipeline, model wrapper, and log format before scaling up. |
| `M2_full` | `etth1, etth2, ettm1, ettm2, weather, electricity, metropt3, solar` | `{96, 336, 720}` | 72 | Full 8-dataset multi-domain benchmark results. |

---

## 3. Workspace Structure and Required Files

Contributors submit via **Fork & Pull Request** into `hoangnecon/NCKH_TS_Benchmark` (`main`) from their assigned branch (`bench/<student_id>-<model>`). Modify only `students/<student_id>_<model>/` and write logs under `experiments/baseline_v1/<dataset>/<model>/`. Do not modify `src/`, `scripts/`, `docs/`, `data/data_manifest.json`, or peer contributor directories. Clone upstream repositories under `baselines/<Model>` (gitignored).

Required files under `students/<student_id>_<model>/` (add `requirements.txt` only if extra packages are needed):

```text
students/<student_id>_<model>/
├── README.md            # Setup, upstream checkout commands, and M1/M2 run commands
├── dataset_pipeline.py  # Independent CSV/TXT/NPZ split, causal imputation, scaling, and DataLoaders
├── model_adapter.py     # Wrapper around the upstream model ([B, L, C] -> [B, H, C])
├── run_benchmark.py     # Training/evaluation entry point logging via RunManager
└── REPORT.md            # Summary report with YAML frontmatter and validated result table
```

---

## 4. Implementation Requirements

1. **`dataset_pipeline.py`**: implement `build_student_dataloaders(data_dir, dataset_name, seq_len=96, pred_len=96, batch_size=64, seed=2026, manifest_path=None) -> (train_loader, val_loader, test_loader, info)`.
   - Must follow `SPEC-009 §1` exactly: chronological split borders, causal train-isolated NaN imputation, train-only `StandardScaler` (`ddof=0`), `shuffle=False` and `drop_last=False` on `val_loader`/`test_loader`, `RandomSampler` with `torch.Generator(seed)` on `train_loader`, and dynamic `batch_size`.
   - Only `src.datasets.registry` and `src.utils.seed` may be imported from `src/` inside `dataset_pipeline.py`.
   - If `manifest_path` is provided and exists, verify the file SHA-256 against the manifest and record `manifest_verified` in `info`.
2. **`model_adapter.py` and `run_benchmark.py`**:
   - Load the baseline model directly from `baselines/<Model>` checked out at the exact 40-char pinned commit.
   - Log each run via `RunConfig` and `RunManager` (`src/experiment/`), setting `baseline_repo_url` and `baseline_repo_commit`.
   - Restore the best validation state in CPU memory before test evaluation, and compute all test diagnostics (`error_quantiles`, `per_channel`, `horizon_profile`, `window_error_stats`) with `WeightedMetricAccumulator` (`src/utils/metrics.py`).

---

## 5. `REPORT.md` Format

`REPORT.md` follows [`students/_TEMPLATE/REPORT.md`](../../students/_TEMPLATE/REPORT.md). Before submission, update YAML frontmatter `status: submitted` (and when progressing from `M1_smoke` to `M2_full`, update `REPORT.md` in place with `milestone: "M2_full"` and all 24 `(dataset, H)` rows).

Required YAML keys: `id` (`STU-001`..`STU-004`), `title`, `category: student_report`, `status`, `student_id`, `student_name`, `model`, `exp_group`, `milestone`, `baseline_repo_url`, `baseline_repo_commit`, `updated`.

Body sections:
1. **Setup and Source Code**: upstream repository, 40-char commit, T4 GPU/PyTorch/CUDA versions, and full hyperparameters (`batch_size`, `lr`, `optimizer`, `scheduler`, `epochs`, `patience`, `grad_clip`, `revin`, architectural params).
2. **Dataset Implementation**: brief description of split borders, causal NaN handling, train-only scaling, and self-check verification output.
3. **Quantitative Results (`mean ± std`, 3 seeds)**: Markdown table with columns `Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12)` matching validated logs.
4. **Measured Compute Cost**: `Params`, `Peak VRAM (MB)`, `Train (s/epoch)`, `Infer (ms/batch)`.
5. **Implementation Notes and Failure Cases**: upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, Python/PyTorch/NumPy compatibility fixes), any failed/OOM runs logged under `dev_<id>` with `run.log` paths, and a comparison against published `ETTh1` numbers (noting lookback differences when the paper headlines $L=336$ or $L=512$).

---

## 6. Self-Check and Evaluation

Run the repository self-checks before opening a pull request:

```powershell
# 1. Validate run logs and schemas (bare Python stdlib)
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <model> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict

# 2. Check workspace layout, REPORT.md alignment, and optional loader contract
python scripts/check_submission_format.py --student_dir students/<student_id>_<model> --exp_dir experiments/baseline_v1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

*(During advisor evaluation, `dataset_pipeline.py` is additionally tested against a private reference pipeline for exact numerical equivalence across splits and zero Val/Test-to-Train leakage.)*
