# <MODEL_UPPER> Benchmark Workspace (`<STU_ID>`)

- Contributor: `<STUDENT_NAME>` (`<STUDENT_ID>`)
- Model: `<MODEL>`
- Upstream repository (`SPEC-010`): `<REPO_URL>` @ `<REPO_COMMIT>`
- Git branch: `<GIT_BRANCH>`

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```powershell
git clone <REPO_URL> baselines/<MODEL_UPPER>
git -C baselines/<MODEL_UPPER> checkout <REPO_COMMIT>
git -C baselines/<MODEL_UPPER> rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```powershell
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <MODEL> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/<DIR_NAME> --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
