# ModernTCN Benchmark Workspace (`STU-003`)

- Contributor: `Huỳnh Thanh Sơn` (`25DS026`)
- Model: `moderntcn`
- Upstream repository (`SPEC-010`): `https://github.com/luodhhh/ModernTCN` @ `56a9a2c018385cd5acef015378cae7f084d1b11c`
- Git branch: `bench/25DS026-moderntcn`

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```powershell
git clone https://github.com/luodhhh/ModernTCN baselines/ModernTCN
git -C baselines/ModernTCN checkout 56a9a2c018385cd5acef015378cae7f084d1b11c
git -C baselines/ModernTCN rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```powershell
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model moderntcn --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS026_moderntcn --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
