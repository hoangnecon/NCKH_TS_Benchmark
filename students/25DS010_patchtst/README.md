# PatchTST Benchmark Workspace (`STU-001`)

- Contributor: `Phan Khánh Hưng` (`25DS010`)
- Model: `patchtst`
- Upstream repository (`SPEC-010`): `https://github.com/yuqinie98/PatchTST` @ `204c21efe0b39603ad6e2ca640ef5896646ab1a9`
- Git branch: `bench/25DS010-patchtst`

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```powershell
git clone https://github.com/yuqinie98/PatchTST baselines/PatchTST
git -C baselines/PatchTST checkout 204c21efe0b39603ad6e2ca640ef5896646ab1a9
git -C baselines/PatchTST rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```powershell
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model patchtst --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS010_patchtst --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
