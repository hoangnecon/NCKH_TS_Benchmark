"""Standalone verification tests for the public benchmark SSOT package."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.registry import DATASET_REGISTRY, canonicalize_dataset_key, list_registered_datasets
from src.experiment.run_manager import RunManager
from src.experiment.schema import (
    MILESTONE_SPECS,
    OFFICIAL_SEEDS,
    PINNED_BASELINE_REPOS,
    STUDENT_ROSTER,
    RunConfig,
)
from src.experiment.validator import validate_and_aggregate


class TestPublicBenchmarkSSOT(unittest.TestCase):
    def test_01_registry_and_schema_core_panel(self) -> None:
        core = list_registered_datasets(tier="core")
        self.assertEqual(
            core,
            ["etth1", "etth2", "ettm1", "ettm2", "weather", "electricity", "metropt3", "solar"],
        )
        self.assertEqual(MILESTONE_SPECS["M2_full"]["datasets"], tuple(core))
        self.assertEqual(canonicalize_dataset_key("data/MetroPT3(AirCompressor).csv"), "metropt3")
        self.assertEqual(canonicalize_dataset_key("solar_AL.txt"), "solar")
        self.assertEqual(len(STUDENT_ROSTER), 4)
        self.assertIn("etth1", DATASET_REGISTRY)

    def test_02_run_manager_validator_and_selfcheck_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exp_root = tmp_path / "experiments"
            student_dir = tmp_path / "25DS010_patchtst"
            student_dir.mkdir(parents=True)

            # Minimal valid student scaffold files (no forbidden imports)
            (student_dir / "README.md").write_text("# PatchTST\n", encoding="utf-8")
            (student_dir / "dataset_pipeline.py").write_text(
                "from src.datasets.registry import DATASET_REGISTRY\n"
                "def build_student_dataloaders(*args, **kwargs): raise NotImplementedError\n",
                encoding="utf-8",
            )
            (student_dir / "model_adapter.py").write_text(
                "def build_student_model(*args, **kwargs): raise NotImplementedError\n",
                encoding="utf-8",
            )
            (student_dir / "run_benchmark.py").write_text(
                "if __name__ == '__main__': pass\n",
                encoding="utf-8",
            )

            pinned = PINNED_BASELINE_REPOS["patchtst"]
            sha = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
            for h in (96, 336):
                for seed in OFFICIAL_SEEDS:
                    cfg = RunConfig(
                        exp_group="baseline_v1",
                        dataset="etth1",
                        model="patchtst",
                        seq_len=96,
                        pred_len=h,
                        seed=seed,
                        owner="25DS010",
                        is_official=True,
                        save_checkpoint=False,
                        baseline_repo_url=pinned["repo_url"],
                        baseline_repo_commit=pinned["commit"],
                        hyperparams={"batch_size": 64, "lr": 1e-4},
                    )
                    with RunManager(cfg, out_root=exp_root) as rm:
                        rm.record_data_provenance(
                            {
                                "dataset_key": "etth1",
                                "file_name": "ETTh1.csv",
                                "sha256": sha,
                                "split_type": "ett_hour",
                                "total_rows": 17420,
                                "c_in": 7,
                                "columns": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
                                "nan_count_before_fill": 0,
                                "nan_policy": "causal_ffill_train_isolated",
                                "border1s": [0, 8544, 11424],
                                "border2s": [8640, 11520, 14400],
                                "scaler_fit_slice": [0, 8640],
                                "train_windows": 8449,
                                "val_windows": 2785,
                                "test_windows": 2785,
                                "val_drop_last": False,
                                "test_drop_last": False,
                            }
                        )
                        rm.log_epoch(1, 0.42, 0.40, 0.41, 1e-4, 1.0, is_best=True)
                        rm.finish(
                            test_metrics={
                                "test_mse": 0.3800,
                                "test_mae": 0.4000,
                                "test_rmse": 0.6164,
                                "n_samples": 2785,
                                "error_quantiles": {
                                    "abs_p50": 0.30,
                                    "abs_p90": 0.80,
                                    "abs_p95": 1.00,
                                    "abs_p99": 1.40,
                                    "sq_p50": 0.09,
                                    "sq_p90": 0.64,
                                    "sq_p95": 1.00,
                                    "sq_p99": 1.96,
                                },
                                "quantiles_exact": True,
                                "per_channel": {
                                    "n_channels": 7,
                                    "mse_summary": {"mean": 0.38, "std": 0.01, "min": 0.36, "p50": 0.38, "max": 0.40},
                                    "mae_summary": {"mean": 0.40, "std": 0.01, "min": 0.38, "p50": 0.40, "max": 0.42},
                                    "mse_by_channel": {c: 0.38 for c in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")},
                                    "mae_by_channel": {c: 0.40 for c in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")},
                                    "worst_5": [{"channel": "OT", "mse": 0.40, "mae": 0.42}],
                                    "best_5": [{"channel": "HUFL", "mse": 0.36, "mae": 0.38}],
                                },
                                "horizon_profile": {
                                    "n_segments": 4,
                                    "q1_mse": 0.35,
                                    "q2_mse": 0.37,
                                    "q3_mse": 0.39,
                                    "q4_mse": 0.41,
                                    "q1_mae": 0.38,
                                    "q2_mae": 0.39,
                                    "q3_mae": 0.41,
                                    "q4_mae": 0.42,
                                    "degradation_q4_over_q1": 1.1714,
                                },
                                "window_error_stats": {
                                    "n_windows": 2785,
                                    "mse_summary": {
                                        "min": 0.20,
                                        "p10": 0.28,
                                        "p25": 0.33,
                                        "p50": 0.37,
                                        "p75": 0.42,
                                        "p90": 0.46,
                                        "p95": 0.48,
                                        "p99": 0.55,
                                        "max": 0.60,
                                        "mean": 0.38,
                                        "std": 0.05,
                                    },
                                    "worst_5_windows": [{"window_idx": 10, "mse": 0.60, "mae": 0.55}],
                                },
                            },
                            best_epoch=1,
                            best_val_mse=0.40,
                            efficiency={"params": 100000, "peak_vram_mb": 250.0, "sec_per_epoch": 1.2, "ms_per_batch": 2.0},
                        )

            report_md = f"""---
id: STU-001
title: "PatchTST Baseline Benchmark Report (M1_smoke)"
category: student_report
status: submitted
student_id: "25DS010"
student_name: "Phan Khánh Hưng"
model: "patchtst"
exp_group: "baseline_v1"
milestone: "M1_smoke"
baseline_repo_url: "{pinned['repo_url']}"
baseline_repo_commit: "{pinned['commit']}"
updated: 2026-12-12
---

# PatchTST Report

## 3. Quantitative Results

| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `etth1` | 96 | 96 | 0.3800 ± 0.0000 | 0.4000 ± 0.0000 | 3/3 | `{sha[:12]}` |
| `etth1` | 96 | 336 | 0.3800 ± 0.0000 | 0.4000 ± 0.0000 | 3/3 | `{sha[:12]}` |
"""
            (student_dir / "REPORT.md").write_text(report_md, encoding="utf-8-sig")

            exp_dir = exp_root / "baseline_v1"
            res = validate_and_aggregate(
                exp_dir=exp_dir,
                manifest_path=REPO_ROOT / "data" / "data_manifest.json",
                require_official=True,
                require_quantiles=True,
                require_diagnostics=True,
                require_baseline_provenance=True,
                filter_model="patchtst",
                write_outputs=False,
            )
            self.assertEqual(res["report"]["passed_runs"], 6, msg=json.dumps(res["report"], indent=2))
            self.assertEqual(res["report"]["failed_runs"], 0, msg=json.dumps(res["report"], indent=2))
            self.assertTrue(res["report"]["all_passed"], msg=json.dumps(res["report"], indent=2))

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "check_submission_format.py"),
                    "--student_dir",
                    str(student_dir),
                    "--exp_dir",
                    str(exp_dir),
                    "--manifest",
                    str(REPO_ROOT / "data" / "data_manifest.json"),
                    "--milestone",
                    "M1_smoke",
                    "--strict",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["overall_passed"])


if __name__ == "__main__":
    unittest.main()
