# iTransformer Benchmark Workspace (`STU-002`)

- Contributor: `Nguyễn Trần Thu Sang` (`25DS024`)
- Model: `itransformer`
- Upstream repository (`SPEC-010`): `https://github.com/thuml/iTransformer` @ `c2426e68ca13f74aaec08045c5c724d8ad328124`
- Assigned Git branch (on your fork): `bench/25DS024-itransformer`

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b bench/25DS024-itransformer
git branch --show-current   # must print: bench/25DS024-itransformer
```

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone https://github.com/thuml/iTransformer baselines/iTransformer
git -C baselines/iTransformer checkout c2426e68ca13f74aaec08045c5c724d8ad328124
git -C baselines/iTransformer rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```bash
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```bash
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model itransformer --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS024_itransformer --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/25DS024_itransformer/ and experiments/baseline_v1/ are touched
git add students/25DS024_itransformer/ experiments/baseline_v1/
git commit -m "feat(itransformer): submit M1_smoke benchmark and REPORT.md"
git push -u origin bench/25DS024-itransformer
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:bench/25DS024-itransformer` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.
