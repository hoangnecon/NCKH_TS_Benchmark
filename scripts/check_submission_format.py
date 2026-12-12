#!/usr/bin/env python3
"""
Contributor self-check script for K25 baseline benchmark submissions (SPEC-010).

Verifies:
  1. Required workspace files and AST/import rules (all *.py files in student_dir).
  2. Optional dataset_pipeline.py contract check (when --data_dir is provided and torch is installed).
  3. Run log compliance under --exp_dir via src.experiment.validator (read-only; never overwrites shared summaries).
  4. REPORT.md YAML frontmatter, placeholder absence, and Section 3 numeric alignment against validated metrics.json.

Usage:
  python scripts/check_submission_format.py --student_dir students/25DS010_patchtst --exp_dir experiments/baseline_v1 --milestone M1_smoke --strict
  python scripts/check_submission_format.py --student_dir students/25DS010_patchtst --exp_dir experiments/baseline_v1 --data_dir data --dataset etth1 --milestone M1_smoke --strict
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.registry import canonicalize_dataset_key  # noqa: E402
from src.experiment.schema import (  # noqa: E402
    MILESTONE_SPECS,
    OFFICIAL_SEEDS,
    PINNED_BASELINE_REPOS,
    REQUIRED_STUDENT_FILES,
    STUDENT_ROSTER,
)
from src.experiment.validator import validate_and_aggregate  # noqa: E402


REQUIRED_REPORT_YAML_KEYS = (
    "id",
    "title",
    "category",
    "status",
    "student_id",
    "student_name",
    "model",
    "exp_group",
    "milestone",
    "baseline_repo_url",
    "baseline_repo_commit",
    "updated",
)

REQUIRED_PROVENANCE_KEYS = (
    "dataset_key",
    "file_name",
    "sha256",
    "split_type",
    "total_rows",
    "c_in",
    "columns",
    "nan_count_before_fill",
    "nan_policy",
    "border1s",
    "border2s",
    "scaler_fit_slice",
    "train_windows",
    "val_windows",
    "test_windows",
    "val_drop_last",
    "test_drop_last",
)

FORBIDDEN_DYNAMIC_CALLS = {"__import__", "import_module", "exec", "eval", "compile"}


def _parse_frontmatter(md_text: str) -> Tuple[Optional[Dict[str, str]], str, List[str]]:
    errors: List[str] = []
    if not md_text.startswith("---"):
        return None, md_text, ["REPORT.md must start with YAML frontmatter ('---')."]
    m = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", md_text, flags=re.DOTALL)
    if not m:
        return None, md_text, ["REPORT.md YAML frontmatter closing '---' not found."]
    raw_yaml, body = m.group(1), m.group(2)
    meta: Dict[str, str] = {}
    for line in raw_yaml.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        meta[k.strip()] = val
    return meta, body, errors


def check_workspace_and_ast(student_dir: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    for fname in REQUIRED_STUDENT_FILES:
        fpath = student_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required file: {fname}")
        elif fpath.stat().st_size == 0:
            errors.append(f"Empty required file: {fname}")

    for py_file in sorted(student_dir.rglob("*.py")):
        rel = py_file.relative_to(student_dir).as_posix()
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {rel}: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "src.models" or name.startswith("src.models."):
                        errors.append(f"{rel}: forbidden import '{name}'.")
                    if name == "src.datasets" or (name.startswith("src.datasets.") and name != "src.datasets.registry"):
                        errors.append(f"{rel}: forbidden dataset import '{name}' (only src.datasets.registry allowed).")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "src.models" or mod.startswith("src.models."):
                    errors.append(f"{rel}: forbidden import from '{mod}'.")
                if mod == "src":
                    for alias in node.names:
                        if alias.name in ("models", "datasets"):
                            errors.append(f"{rel}: forbidden 'from src import {alias.name}'.")
                elif mod == "src.datasets":
                    for alias in node.names:
                        if alias.name != "registry":
                            errors.append(
                                f"{rel}: forbidden 'from src.datasets import {alias.name}' (only src.datasets.registry allowed)."
                            )
                elif mod.startswith("src.datasets.") and mod != "src.datasets.registry":
                    errors.append(f"{rel}: forbidden import from '{mod}'.")
            elif isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                if fn_name in FORBIDDEN_DYNAMIC_CALLS and py_file.name == "dataset_pipeline.py":
                    errors.append(f"{rel}: dynamic call '{fn_name}' is not allowed in dataset_pipeline.py.")

    return len(errors) == 0, errors


def check_loader_contract(
    student_dir: Path,
    data_dir: Path,
    dataset_name: str,
    manifest_path: Optional[Path] = None,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    pipe_path = student_dir / "dataset_pipeline.py"
    if not pipe_path.is_file():
        return False, ["Missing dataset_pipeline.py"]

    try:
        import torch  # noqa: F401
        from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
    except ImportError as exc:
        return False, [f"PyTorch required for --data_dir loader check: {exc}"]

    mod_name = f"student_selfcheck_{student_dir.name}"
    spec = importlib.util.spec_from_file_location(mod_name, str(pipe_path))
    if spec is None or spec.loader is None:
        return False, [f"Cannot load module spec from {pipe_path}"]
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        return False, [f"Error importing dataset_pipeline.py: {type(exc).__name__}: {exc}"]

    fn = getattr(module, "build_student_dataloaders", None)
    if not callable(fn):
        return False, ["dataset_pipeline.py must define build_student_dataloaders(...)."]

    try:
        tr1, va1, te1, info1 = fn(
            data_dir=data_dir,
            dataset_name=dataset_name,
            seq_len=96,
            pred_len=96,
            batch_size=32,
            seed=2026,
            manifest_path=manifest_path,
        )
        tr2, _, _, _ = fn(
            data_dir=data_dir,
            dataset_name=dataset_name,
            seq_len=96,
            pred_len=96,
            batch_size=32,
            seed=2026,
            manifest_path=manifest_path,
        )
    except Exception as exc:
        return False, [f"build_student_dataloaders() failed: {type(exc).__name__}: {exc}"]

    for name, loader in (("train_loader", tr1), ("val_loader", va1), ("test_loader", te1)):
        if not isinstance(loader, DataLoader):
            errors.append(f"{name} is not a torch.utils.data.DataLoader.")
    if errors:
        return False, errors

    if not isinstance(tr1.sampler, RandomSampler):
        errors.append(f"train_loader must shuffle via RandomSampler (got {type(tr1.sampler).__name__}).")
    if va1.drop_last:
        errors.append("val_loader must set drop_last=False.")
    if te1.drop_last:
        errors.append("test_loader must set drop_last=False.")
    if not isinstance(va1.sampler, SequentialSampler):
        errors.append("val_loader must set shuffle=False (SequentialSampler).")
    if not isinstance(te1.sampler, SequentialSampler):
        errors.append("test_loader must set shuffle=False (SequentialSampler).")

    if not isinstance(info1, dict):
        errors.append("provenance_info must be a dict.")
    else:
        missing_keys = [k for k in REQUIRED_PROVENANCE_KEYS if k not in info1]
        if missing_keys:
            errors.append(f"provenance_info missing keys: {missing_keys}")
        if info1.get("val_drop_last") is not False or info1.get("test_drop_last") is not False:
            errors.append("provenance_info must set val_drop_last=False and test_drop_last=False.")
        b1, b2, sfit = info1.get("border1s"), info1.get("border2s"), info1.get("scaler_fit_slice")
        if isinstance(b1, list) and isinstance(b2, list) and len(b1) == 3 and len(b2) == 3:
            if sfit != [b1[0], b2[0]]:
                errors.append(f"scaler_fit_slice={sfit} != [border1s[0], border2s[0]]={[b1[0], b2[0]]}.")

    import torch as _torch

    bx1, by1 = next(iter(tr1))
    bx2, by2 = next(iter(tr2))
    if not _torch.equal(bx1, bx2) or not _torch.equal(by1, by2):
        errors.append("train_loader is not deterministic for identical seed=2026.")
    if bx1.dtype != _torch.float32 or by1.dtype != _torch.float32:
        errors.append(f"Expected float32 batches, got x={bx1.dtype}, y={by1.dtype}.")
    if bx1.ndim != 3 or by1.ndim != 3 or bx1.shape[1] != 96 or by1.shape[1] != 96:
        errors.append(f"Unexpected batch shapes: x={tuple(bx1.shape)}, y={tuple(by1.shape)}.")
    if not bool(_torch.isfinite(bx1).all()) or not bool(_torch.isfinite(by1).all()):
        errors.append("Non-finite (NaN/Inf) values found in training batch.")

    vx, vy = next(iter(va1))
    tx, ty = next(iter(te1))
    for tag, x_t, y_t in (("val", vx, vy), ("test", tx, ty)):
        if x_t.dtype != _torch.float32 or y_t.dtype != _torch.float32:
            errors.append(f"{tag} batch must be float32.")
        if not bool(_torch.isfinite(x_t).all()) or not bool(_torch.isfinite(y_t).all()):
            errors.append(f"Non-finite (NaN/Inf) values found in {tag} batch.")

    return len(errors) == 0, errors


def check_report_alignment(
    student_dir: Path,
    roster: Dict[str, str],
    milestone: str,
    grouped_rows: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    report_path = student_dir / "REPORT.md"
    if not report_path.is_file():
        return False, ["Missing REPORT.md"]

    text = report_path.read_text(encoding="utf-8-sig")
    meta, body, fm_errs = _parse_frontmatter(text)
    errors.extend(fm_errs)
    if meta is None:
        return False, errors

    for key in REQUIRED_REPORT_YAML_KEYS:
        if not meta.get(key):
            errors.append(f"REPORT.md YAML missing or empty key: '{key}'.")

    if meta.get("id") != roster["stu_id"]:
        errors.append(f"REPORT.md id={meta.get('id')!r} != expected {roster['stu_id']!r}.")
    if meta.get("student_id") != roster["student_id"]:
        errors.append(f"REPORT.md student_id={meta.get('student_id')!r} != expected {roster['student_id']!r}.")
    if meta.get("model", "").lower() != roster["model"]:
        errors.append(f"REPORT.md model={meta.get('model')!r} != expected {roster['model']!r}.")
    if meta.get("category") != "student_report":
        errors.append(f"REPORT.md category={meta.get('category')!r} != 'student_report'.")
    if meta.get("status") not in ("submitted", "verified"):
        errors.append(f"REPORT.md status={meta.get('status')!r} (set status: submitted before submission).")
    if meta.get("milestone") != milestone:
        errors.append(f"REPORT.md milestone={meta.get('milestone')!r} != checked milestone {milestone!r}.")

    pinned = PINNED_BASELINE_REPOS[roster["model"]]
    if meta.get("baseline_repo_url", "").rstrip("/") != pinned["repo_url"].rstrip("/"):
        errors.append("REPORT.md baseline_repo_url does not match SPEC-010 pinned URL.")
    if meta.get("baseline_repo_commit", "").lower() != pinned["commit"].lower():
        errors.append("REPORT.md baseline_repo_commit does not match SPEC-010 40-char commit.")

    if "<fill" in body:
        errors.append("REPORT.md still contains unfilled '<fill ...>' placeholders.")

    row_re = re.compile(
        r"^\|\s*`?([A-Za-z0-9_\-.]+)`?\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)\s*([0-9]+(?:\.[0-9]+)?)\s*\|"
    )
    reported: Dict[Tuple[str, int, int], Tuple[float, float]] = {}
    for line in body.splitlines():
        m = row_re.match(line.strip())
        if m:
            ds_key = canonicalize_dataset_key(m.group(1))
            reported[(ds_key, int(m.group(2)), int(m.group(3)))] = (float(m.group(4)), float(m.group(6)))

    mspec = MILESTONE_SPECS[milestone]
    expected_keys = {
        (ds, int(mspec["seq_len"]), int(h))
        for ds in mspec["datasets"]
        for h in mspec["horizons"]
    }
    valid_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {
        (g["dataset"], int(g["seq_len"]), int(g["pred_len"])): g
        for g in grouped_rows
        if g.get("model") == roster["model"]
        and (g["dataset"], int(g["seq_len"]), int(g["pred_len"])) in expected_keys
    }

    if not valid_map:
        errors.append(f"No validated {milestone} runs found in exp_dir to cross-check REPORT.md.")
    else:
        for key, g in sorted(valid_map.items()):
            if key not in reported:
                errors.append(f"REPORT.md table missing row for {key}.")
                continue
            rep_mse, rep_mae = reported[key]
            if abs(rep_mse - float(g["test_mse_mean"])) > 1e-3:
                errors.append(
                    f"REPORT.md MSE mismatch for {key}: reported={rep_mse:.4f} vs log={g['test_mse_mean']:.4f}."
                )
            if abs(rep_mae - float(g["test_mae_mean"])) > 1e-3:
                errors.append(
                    f"REPORT.md MAE mismatch for {key}: reported={rep_mae:.4f} vs log={g['test_mae_mean']:.4f}."
                )
        for rkey in sorted(reported.keys()):
            if rkey not in valid_map:
                errors.append(f"REPORT.md contains row {rkey} without matching validated {milestone} logs.")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Contributor self-check for K25 benchmark submissions (SPEC-010).")
    parser.add_argument("--student_dir", type=str, required=True, help="Path to students/<student_id>_<model>.")
    parser.add_argument("--exp_dir", type=str, default="experiments/baseline_v1", help="Path to experiments/baseline_v1.")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional data dir to run loader contract self-check.")
    parser.add_argument("--dataset", type=str, default="etth1", help="Dataset key for --data_dir loader check.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional path to data/data_manifest.json.")
    parser.add_argument("--milestone", type=str, choices=sorted(MILESTONE_SPECS.keys()), default="M1_smoke")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any check fails.")
    args = parser.parse_args()

    student_dir = Path(args.student_dir).resolve()
    roster = STUDENT_ROSTER.get(student_dir.name)
    if roster is None:
        print(f"[FAIL] Unknown student workspace '{student_dir.name}'. Expected one of: {sorted(STUDENT_ROSTER.keys())}")
        return 1

    manifest_path = Path(args.manifest).resolve() if args.manifest else None
    if manifest_path is not None and not manifest_path.is_file():
        print(f"[FAIL] Manifest path not found: {manifest_path}")
        return 1

    all_ok = True
    checks: Dict[str, Any] = {}

    ok1, err1 = check_workspace_and_ast(student_dir)
    checks["workspace_and_ast"] = {"passed": ok1, "errors": err1}
    all_ok = all_ok and ok1

    if args.data_dir:
        ok2, err2 = check_loader_contract(student_dir, Path(args.data_dir).resolve(), args.dataset, manifest_path)
        checks["loader_contract"] = {"passed": ok2, "errors": err2}
        all_ok = all_ok and ok2
    else:
        checks["loader_contract"] = {"passed": True, "skipped": True, "errors": []}

    exp_dir = Path(args.exp_dir).resolve()
    val_errors: List[str] = []
    grouped_rows: List[Dict[str, Any]] = []
    if not exp_dir.is_dir():
        val_errors.append(f"Experiment directory not found: {exp_dir}")
        ok3 = False
    else:
        res = validate_and_aggregate(
            exp_dir=exp_dir,
            manifest_path=manifest_path,
            require_official=True,
            require_quantiles=True,
            require_diagnostics=True,
            require_baseline_provenance=True,
            filter_model=roster["model"],
            write_outputs=False,
        )
        grouped_rows = res["grouped"]
        report_obj = res["report"]
        for rep in report_obj["runs"]:
            if not rep["passed"]:
                val_errors.append(f"{rep['run_dir']}: {rep['errors']}")
        for gerr in report_obj.get("group_errors", []):
            val_errors.append(f"Group error: {gerr}")

        mspec = MILESTONE_SPECS[args.milestone]
        found_runs = {
            (r["dataset"], int(r["seq_len"]), int(r["pred_len"]), int(r["seed"]))
            for r in res["records"]
            if r.get("model") == roster["model"]
        }
        for ds in mspec["datasets"]:
            for h in mspec["horizons"]:
                for s in OFFICIAL_SEEDS:
                    key = (ds, int(mspec["seq_len"]), int(h), int(s))
                    if key not in found_runs:
                        val_errors.append(f"Missing {args.milestone} run: dataset={ds}, L={mspec['seq_len']}, H={h}, seed={s}")
        ok3 = len(val_errors) == 0
    checks["experiment_logs"] = {"passed": ok3, "errors": val_errors}
    all_ok = all_ok and ok3

    ok4, err4 = check_report_alignment(student_dir, roster, args.milestone, grouped_rows)
    checks["report_alignment"] = {"passed": ok4, "errors": err4}
    all_ok = all_ok and ok4

    summary = {
        "student_dir": student_dir.name,
        "stu_id": roster["stu_id"],
        "model": roster["model"],
        "milestone": args.milestone,
        "overall_passed": all_ok,
        "checks": checks,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (all_ok or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
