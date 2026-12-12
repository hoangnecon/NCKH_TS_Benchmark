# K25 Time Series Forecasting Baseline Benchmark (`nckh-ts-benchmark`)

Standardized experimental contract, shared logging/metric utilities, and contributor workspaces for benchmarking multivariate long-term time series forecasting baselines on **1x NVIDIA Tesla T4 (16 GB VRAM)**.

## Specifications

Read both specifications and the dataset guide before writing code:

1. [`docs/01_specs/DATA_AND_EXPERIMENT_CONTRACT.md`](docs/01_specs/DATA_AND_EXPERIMENT_CONTRACT.md) (`SPEC-009`) — canonical dataset registry, chronological splitting, causal NaN imputation, train-only standardization, shared 1x T4 training defaults, random seeds, storage hierarchy, and 5-file output schema.
2. [`docs/01_specs/STUDENT_SUBMISSION_AND_GRADING_SPEC.md`](docs/01_specs/STUDENT_SUBMISSION_AND_GRADING_SPEC.md) (`SPEC-010`) — contributor assignments, pinned upstream repositories, workspace layout, milestones (`M1_smoke`, `M2_full`), `REPORT.md` schema, and submission verification.
3. [`data/README.md`](data/README.md) — official direct download URLs, verified 8/8 SHA-256 checksums, exact split borders, reference window counts, and loader notes.

## Repository Layout

```text
.
├── docs/01_specs/
│   ├── DATA_AND_EXPERIMENT_CONTRACT.md         # SPEC-009
│   └── STUDENT_SUBMISSION_AND_GRADING_SPEC.md  # SPEC-010
├── src/
│   ├── datasets/registry.py                    # Canonical 8-dataset core registry
│   ├── experiment/                             # RunConfig, RunManager, validator (SSOT)
│   └── utils/                                  # Official seeds, WeightedMetricAccumulator, logger
├── scripts/
│   ├── validate_and_aggregate.py               # Validate 5-file run logs & aggregate summary
│   └── check_submission_format.py              # Self-check workspace files, loader contract, logs & REPORT.md
├── students/                                   # Assigned contributor workspaces & _TEMPLATE
├── data/                                       # Place raw datasets here (gitignored); see data/README.md
└── experiments/                                # Structured run outputs (baseline_v1/ & dev_<id>/)
```

## Git Workflow (Fork & Pull Request — Step-by-Step)

Contributors do **not** push directly to `hoangnecon/NCKH_TS_Benchmark`. Use the standard **Fork & Pull Request** workflow:

1. **Fork on GitHub:** Open [`https://github.com/hoangnecon/NCKH_TS_Benchmark`](https://github.com/hoangnecon/NCKH_TS_Benchmark) and click **Fork** (top right) to create a copy under your own GitHub account (`<your-github-username>/NCKH_TS_Benchmark`).
2. **Clone your fork and register `upstream`:**
   ```bash
   git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
   cd NCKH_TS_Benchmark
   git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
   ```
3. **Create and verify your assigned branch** (never commit directly on `main`; see [`students/README.md`](students/README.md)):
   ```bash
   git checkout -b bench/<student_id>-<model>
   git branch --show-current
   # Expected output: bench/<student_id>-<model>
   ```
4. **Sync updates from upstream `main`** whenever the maintainer updates specs or manifests:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```
5. **Stage ONLY your allowed directories, commit, and push to your fork:**
   ```bash
   # Check modified/untracked files first — verify NO raw data, baselines/, .pt, or plots appear
   git status

   # Stage only your workspace and your experiment logs
   git add students/<student_id>_<model>/ experiments/baseline_v1/
   git commit -m "feat(<model>): complete M1_smoke benchmark and REPORT.md"
   git push -u origin bench/<student_id>-<model>
   ```
6. **Open a Pull Request:** On GitHub (`https://github.com/<your-github-username>/NCKH_TS_Benchmark`), click **Compare & pull request**, confirm:
   - Base repository: `hoangnecon/NCKH_TS_Benchmark` | Base branch: `main`
   - Head repository: `<your-github-username>/NCKH_TS_Benchmark` | Compare branch: `bench/<student_id>-<model>`
   - Paste the PR link into the shared Google Sheet Tracker (`02_MASTER_TASKS`).

## Quick Start (Environment, Data, Code & Self-Check)

1. **Install dependencies** (Python >= 3.11; GPU runtime recommended for training):
   ```bash
   # On Google Colab T4 (keeps Colab's pre-installed CUDA PyTorch intact):
   pip install -e .

   # On a bare local/cloud machine without PyTorch:
   pip install -e ".[train]"
   # or with uv:
   uv sync --extra train
   ```
   *(Colab tip: you may keep your working clone and downloaded `data/` on your **personal** Google Drive so they persist across Colab runtime resets; submit code and JSON/text run logs only via GitHub Pull Request.)*
2. **Clone your assigned upstream baseline repository at its exact 40-char commit** into `baselines/<Model>` (gitignored; full clone without `--depth 1`). See `students/<student_id>_<model>/README.md`.
3. **Download and verify the 8 canonical datasets** under `data/` using the exact upstream URLs, SHA-256 checksums, and preprocessing notes in [`data/README.md`](data/README.md) (all 8/8 checksums are locked in [`data/data_manifest.json`](data/data_manifest.json); start with `ETTh1.csv` for `M1_smoke`).
4. **Implement your workspace** (`students/<student_id>_<model>/`):
   - `dataset_pipeline.py` — independent data loader matching `SPEC-009 §1`
   - `model_adapter.py` — thin `[B, L, C] -> [B, H, C]` wrapper around your pinned upstream repo
   - `run_benchmark.py` — T4 training/evaluation loop using `RunConfig`, `RunManager`, and `WeightedMetricAccumulator`
   - `REPORT.md` — YAML frontmatter (`status: submitted`) and verified result tables
5. **Self-check before committing and opening a Pull Request**:
   ```bash
   python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <model> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
   python scripts/check_submission_format.py --student_dir students/<student_id>_<model> --exp_dir experiments/baseline_v1 --manifest data/data_manifest.json --milestone M1_smoke --strict
   ```

## Scope Rules

- Modify **only** your assigned directory under `students/<student_id>_<model>/` and write run logs under `experiments/baseline_v1/<dataset>/<model>/` (or `experiments/dev_<student_id>/` for debugging).
- Do **not** modify `src/`, `scripts/`, `docs/`, `data/data_manifest.json`, or peer contributor directories.
- Do **not** commit raw datasets, upstream `baselines/` clones, `.pt`/`.pth` checkpoints, or figure files (`.png`, `.pdf`, `.jpg`, `.svg`).
