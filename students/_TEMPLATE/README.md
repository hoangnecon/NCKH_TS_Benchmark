# <MODEL_UPPER> Benchmark Workspace (`<STU_ID>`)

- Contributor: `<STUDENT_NAME>` (`<STUDENT_ID>`)
- Model: `<MODEL>`
- Upstream repository (`SPEC-010`): `<REPO_URL>` @ `<REPO_COMMIT>`
- Assigned Git branch (on your fork): `<GIT_BRANCH>`

## 0. Fork, Clone & Create Branch (Do Not Work on `main`)

1. Click **Fork** at `https://github.com/hoangnecon/NCKH_TS_Benchmark` to create your personal copy.
2. Clone your fork and create your assigned branch:
```bash
git clone https://github.com/<your-github-username>/NCKH_TS_Benchmark.git
cd NCKH_TS_Benchmark
git remote add upstream https://github.com/hoangnecon/NCKH_TS_Benchmark.git
git checkout -b <GIT_BRANCH>
git branch --show-current   # must print: <GIT_BRANCH>
```

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```bash
git clone <REPO_URL> baselines/<MODEL_UPPER>
git -C baselines/<MODEL_UPPER> checkout <REPO_COMMIT>
git -C baselines/<MODEL_UPPER> rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```bash
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```bash
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <MODEL> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/<DIR_NAME> --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```

## 4. Commit, Push & Open Pull Request

```bash
git status   # verify only students/<DIR_NAME>/ and experiments/baseline_v1/ are touched
git add students/<DIR_NAME>/ experiments/baseline_v1/
git commit -m "feat(<MODEL>): submit M1_smoke benchmark and REPORT.md"
git push -u origin <GIT_BRANCH>
```

Then open a Pull Request on GitHub from `<your-github-username>/NCKH_TS_Benchmark:<GIT_BRANCH>` into `hoangnecon/NCKH_TS_Benchmark:main`, and paste the PR URL into the shared Google Sheet Tracker.
