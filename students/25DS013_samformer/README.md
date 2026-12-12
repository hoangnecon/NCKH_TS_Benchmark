# SAMformer Benchmark Workspace (`STU-004`)

- Contributor: `Phan Ngọc Anh Khôi` (`25DS013`)
- Model: `samformer`
- Upstream repository (`SPEC-010`): `https://github.com/romilbert/samformer` @ `71f10eaa696f2a098798779ee14b6ecd6b69bcd9`
- Git branch: `bench/25DS013-samformer`

## 1. Checkout Upstream Repository (Full History, No `--depth 1`)

```powershell
git clone https://github.com/romilbert/samformer baselines/SAMformer
git -C baselines/SAMformer checkout 71f10eaa696f2a098798779ee14b6ecd6b69bcd9
git -C baselines/SAMformer rev-parse HEAD
```

## 2. Run Benchmarks on 1x Tesla T4 (`M1_smoke` and `M2_full`)

```powershell
# Add exact run_benchmark.py commands for M1_smoke and M2_full here
```

## 3. Self-Check Logs and Submission (Set `status: submitted` in `REPORT.md` First)

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model samformer --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/25DS013_samformer --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
