#!/usr/bin/env python3
"""
Benchmark runner for iTransformer (STU-002, SPEC-009 & SPEC-010).

Requirements:
  - Load data via build_student_dataloaders() and model via build_student_model().
  - Follow SPEC-009 §2 T4 training defaults (MSELoss, FP32, patience=5 on sample-weighted
    val_mse; locked batch_size: 64 on ETT/Weather/MetroPT-3, 32 on solar, 16 on electricity).
  - Manage runs with RunConfig and RunManager (src.experiment), recording
    baseline_repo_url and baseline_repo_commit.
  - Evaluate test batches with WeightedMetricAccumulator (src.utils.metrics) to
    populate error_quantiles, per_channel, horizon_profile, and window_error_stats.
  - Save best .pt checkpoints to your Google Drive folder if desired; never commit
    .pt/.pth checkpoints or plot files into Git experiments/ run directories.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run itransformer benchmark (STU-002).")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_root", type=str, default="experiments")
    parser.add_argument("--exp_group", type=str, default="baseline_v1")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--milestone", type=str, choices=["M1_smoke", "M2_full"], default="M1_smoke")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--horizons", nargs="*", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dev", action="store_true", help="Run as non-official debug group (dev_<student_id>).")
    parser.add_argument("--device", type=str, default="cuda")
    _ = parser.parse_args()
    raise NotImplementedError("Implement training and evaluation loop here.")


if __name__ == "__main__":
    raise SystemExit(main())
