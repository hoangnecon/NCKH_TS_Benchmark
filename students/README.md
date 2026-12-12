# K25 Baseline Benchmark Workspaces (`SPEC-010`)

See [`../docs/01_specs/DATA_AND_EXPERIMENT_CONTRACT.md`](../docs/01_specs/DATA_AND_EXPERIMENT_CONTRACT.md) (`SPEC-009`) and [`../docs/01_specs/STUDENT_SUBMISSION_AND_GRADING_SPEC.md`](../docs/01_specs/STUDENT_SUBMISSION_AND_GRADING_SPEC.md) (`SPEC-010`) for full specifications.

## Assigned Workspaces

| Report ID | Directory | Contributor (`ID`) | Model | Git Branch |
| :---: | :--- | :--- | :--- | :--- |
| `STU-001` | [`25DS010_patchtst/`](25DS010_patchtst/README.md) | Phan Khánh Hưng (`25DS010`) | `patchtst` | `bench/25DS010-patchtst` |
| `STU-002` | [`25DS024_itransformer/`](25DS024_itransformer/README.md) | Nguyễn Trần Thu Sang (`25DS024`) | `itransformer` | `bench/25DS024-itransformer` |
| `STU-003` | [`25DS026_moderntcn/`](25DS026_moderntcn/README.md) | Huỳnh Thanh Sơn (`25DS026`) | `moderntcn` | `bench/25DS026-moderntcn` |
| `STU-004` | [`25DS013_samformer/`](25DS013_samformer/README.md) | Phan Ngọc Anh Khôi (`25DS013`) | `samformer` | `bench/25DS013-samformer` |

## Self-Check Commands

```powershell
python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --model <model> --manifest data/data_manifest.json --require_official --require_quantiles --require_diagnostics --require_baseline_provenance --no_write --strict
python scripts/check_submission_format.py --student_dir students/<student_id>_<model> --exp_dir experiments/baseline_v1 --manifest data/data_manifest.json --milestone M1_smoke --strict
```
