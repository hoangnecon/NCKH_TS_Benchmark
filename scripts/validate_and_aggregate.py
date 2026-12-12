#!/usr/bin/env python3
"""
Validate all run directories under an experiment group and aggregate passing runs
into summary.csv, summary_grouped.json, and validation_report.json (SPEC-009).

Usage:
  python scripts/validate_and_aggregate.py --exp_dir experiments/baseline_v1 --manifest data/data_manifest.json --strict
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiment.validator import validate_and_aggregate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and aggregate benchmark runs (SPEC-009).")
    parser.add_argument("--exp_dir", type=str, required=True, help="Experiment group directory (e.g. experiments/baseline_v1).")
    parser.add_argument("--manifest", type=str, default=None, help="Optional path to data/data_manifest.json.")
    parser.add_argument("--require_official", action="store_true", help="Fail runs with is_official=False.")
    parser.add_argument("--require_quantiles", action="store_true", help="Fail runs missing P50/P90/P95/P99 error quantiles.")
    parser.add_argument("--require_diagnostics", action="store_true", help="Fail runs missing per_channel, horizon_profile, window_error_stats.")
    parser.add_argument("--require_baseline_provenance", action="store_true", help="Require pinned baseline_repo_url & 40-char commit.")
    parser.add_argument("--model", type=str, default=None, help="Optional filter to validate a single model only.")
    parser.add_argument("--no_write", action="store_true", help="Validate only without writing summary files.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any run fails or zero runs are found.")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.exists():
        print(f"[ERROR] exp_dir not found: {exp_dir}", file=sys.stderr)
        return 1

    out = validate_and_aggregate(
        exp_dir=exp_dir,
        manifest_path=args.manifest,
        require_official=args.require_official,
        require_quantiles=args.require_quantiles,
        require_diagnostics=args.require_diagnostics,
        require_baseline_provenance=args.require_baseline_provenance,
        filter_model=args.model,
        write_outputs=not args.no_write,
    )
    rep = out["report"]
    grouped = out["grouped"]

    print(
        f"Validation summary for {exp_dir}: "
        f"{rep['passed_runs']}/{rep['total_runs']} PASS, {rep['failed_runs']} FAIL"
    )
    for item in rep["runs"]:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"  [{status}] {item['run_id']}")
        for err in item["errors"]:
            print(f"         ERROR: {err}")
        for warn in item["warnings"]:
            print(f"         WARN:  {warn}")

    if grouped:
        print("\nGrouped summary (valid runs only):")
        for g in grouped:
            seed_flag = "3/3" if g["seed_complete_3"] else f"{g['n_seeds']} seed(s): {g['seeds']}"
            print(
                f"  {g['dataset']:10s} | {g['model']:18s} | L={g['seq_len']:3d} H={g['pred_len']:3d} "
                f"| MSE={g['test_mse_mean']:.4f}+/-{g['test_mse_std']:.4f} "
                f"| MAE={g['test_mae_mean']:.4f}+/-{g['test_mae_std']:.4f} "
                f"| {seed_flag}"
            )

    if args.strict and not rep["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
