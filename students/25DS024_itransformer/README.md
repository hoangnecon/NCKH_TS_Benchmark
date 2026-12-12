# iTransformer Benchmark Workspace (`STU-002`)

- Contributor: `Nguyễn Trần Thu Sang` (`25DS024`)
- Model: `itransformer`
- Upstream repository (`SPEC-010`): `https://github.com/thuml/iTransformer` @ `c2426e68ca13f74aaec08045c5c724d8ad328124`
- Git branch: `bench/25DS024-itransformer`

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```powershell
git clone https://github.com/thuml/iTransformer baselines/iTransformer
git -C baselines/iTransformer checkout c2426e68ca13f74aaec08045c5c724d8ad328124
git -C baselines/iTransformer rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```powershell
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model itransformer --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS024_itransformer --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
