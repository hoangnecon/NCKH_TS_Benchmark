# ModernTCN Benchmark Workspace (`STU-003`)

- Contributor: `Huỳnh Thanh Sơn` (`25DS026`)
- Model: `moderntcn`
- Upstream repository (`SPEC-010`): `https://github.com/luodhhh/ModernTCN` @ `56a9a2c018385cd5acef015378cae7f084d1b11c`
- Assigned Git branch (on your fork): `bench/25DS026-moderntcn`

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b bench/25DS026-moderntcn
git branch --show-current   # must print: bench/25DS026-moderntcn
```

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone https://github.com/luodhhh/ModernTCN baselines/ModernTCN
git -C baselines/ModernTCN checkout 56a9a2c018385cd5acef015378cae7f084d1b11c
git -C baselines/ModernTCN rev-parse HEAD
```
### Dataset Preparation and Verification

Download the eight canonical datasets following `data/README.md` and verify their SHA-256 checksums against the locked `data/data_manifest.json`.

- `M1_smoke`: ETTh1.
- `M2_full`: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, MetroPT-3, and Solar.
- Raw dataset files must remain gitignored and must never be committed.
- All eight canonical datasets have been verified successfully (`8/8 PASS`).

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```bash
# Google Drive workspace
# Set DRIVE_ROOT to your mounted benchmark workspace.
: "${DRIVE_ROOT:?Set DRIVE_ROOT before running benchmarks}"

# M1_smoke: 6 official runs
python -B students/25DS026_moderntcn/run_benchmark.py \
    --data_dir data \
    --manifest data/data_manifest.json \
    --exp_group baseline_v1 \
    --milestone M1_smoke \
    --device cuda \
    --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
    --backup_root "$DRIVE_ROOT/backups"

# M2_full: 72 official runs
python -B students/25DS026_moderntcn/run_benchmark.py \
    --data_dir data \
    --manifest data/data_manifest.json \
    --exp_group baseline_v1 \
    --milestone M2_full \
    --device cuda \
    --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
    --backup_root "$DRIVE_ROOT/backups"
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```bash
python -B scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model moderntcn --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python -B scripts/check_submission_format.py --student_dir students/25DS026_moderntcn --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M2_full --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS026_moderntcn/ and experiments/baseline_v1/ are touched
git add -- students/25DS026_moderntcn/README.md students/25DS026_moderntcn/REPORT.md experiments/baseline_v1/*/moderntcn/
git commit -m "feat(moderntcn): submit M2_full benchmark and REPORT.md"
git push -u origin bench/25DS026-moderntcn
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS026-moderntcn` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.


## M2_full Completion

- Canonical datasets: 8/8.
- Official experiment coverage: 72/72.
- Newly executed M2 runs: 66/66.
- Forecasting configurations: 24.
- Seed coverage: 3/3 for every configuration.
- Dataset integrity verification: 8/8 PASS.
- Data pipeline pre-flight: 8/8 PASS.
- Model pre-flight: 24/24 PASS.
- Strict artifact validation: 72/72 PASS.
- Artifact and checkpoint audit: 72/72 PASS.
- Public SSOT unit tests: 2/2 PASS.

The six approved M1 runs are preserved without modifying
their original artifacts or historical Git metadata.

All 66 new M2 runs were executed with clean Git metadata.

Checkpoints, raw datasets, notebooks, and research figures
are stored separately in Google Drive.

Use the official M2_full self-check before submission.


### Resuming from Approved M1 Results

When extending an approved M1 submission, preserve the six
existing ETTh1 runs at horizons 96 and 336.

Run ETTh1 at horizon 720 and the remaining seven datasets
at all three official horizons.

Use the existing runner's dataset, horizon, and seed
selection arguments to avoid unnecessary retraining.

Completed runs can be skipped when the runner's
completion checks are satisfied.

## Final Submission Verification

- Final public submission oracle gates: 4/4 PASS.
- Final strict artifact validation: 72/72 PASS.

## Shared Google Drive Submission

The official advisor submission folder is
`03_25DS026_ModernTCN`.

Shared Drive: https://drive.google.com/drive/folders/1XPEMN1yBhrgCP2lmSV9--aQXoLNHFvqR

The submission includes:

- 72 official checkpoints and one debug checkpoint.
- Backups of all 72 official experiment runs.
- Updated `25DS026_ModernTCN_Benchmark.ipynb`.
- Updated `DEBUG_NOTES.md`.

Set `DRIVE_ROOT` to the appropriate mounted workspace
when reproducing experiments. The Colab mount path
depends on the user's Drive configuration.

Historical M1 artifacts remain unchanged.
