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
DRIVE_ROOT="/content/drive/MyDrive/NCKH_K25/25DS026_ModernTCN"

# M1_smoke: 6 official runs
python students/25DS026_moderntcn/run_benchmark.py \
    --data_dir data \
    --manifest data/data_manifest.json \
    --exp_group baseline_v1 \
    --milestone M1_smoke \
    --device cuda \
    --checkpoint_dir "$DRIVE_ROOT/checkpoints" \
    --backup_root "$DRIVE_ROOT/backups"

# M2_full: 72 official runs
python students/25DS026_moderntcn/run_benchmark.py \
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
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model moderntcn --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS026_moderntcn --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS026_moderntcn/ and experiments/baseline_v1/ are touched
git add students/25DS026_moderntcn/ experiments/baseline_v1/
git commit -m "feat(moderntcn): submit M1_smoke benchmark and REPORT.md"
git push -u origin bench/25DS026-moderntcn
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS026-moderntcn` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.
