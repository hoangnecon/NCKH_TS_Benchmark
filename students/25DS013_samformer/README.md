# SAMformer Benchmark Workspace (`STU-004`)

- Contributor: `Phan Ngọc Anh Khôi` (`25DS013`)
- Model: `samformer`
- Upstream repository (`SPEC-010`): `https://github.com/romilbert/samformer` @ `71f10eaa696f2a098798779ee14b6ecd6b69bcd9`
- Assigned Git branch (on your fork): `bench/25DS013-samformer`

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b bench/25DS013-samformer
git branch --show-current   # must print: bench/25DS013-samformer
```

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone https://github.com/romilbert/samformer baselines/SAMformer
git -C baselines/SAMformer checkout 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
git -C baselines/SAMformer rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```bash
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```bash
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model samformer --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS013_samformer --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS013_samformer/ and experiments/baseline_v1/ are touched
git add students/25DS013_samformer/ experiments/baseline_v1/
git commit -m "feat(samformer): submit M1_smoke benchmark and REPORT.md"
git push -u origin bench/25DS013-samformer
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS013-samformer` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.
