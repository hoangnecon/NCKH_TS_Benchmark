"""
Run Validator & Aggregator for NCKH_TS (SPEC-009, SPEC-010).

Pure Python stdlib (zero torch/pandas/numpy required) so validation runs on any machine.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.datasets.registry import DATASET_REGISTRY, canonicalize_dataset_key
from src.experiment.schema import (
    PINNED_BASELINE_REPOS,
    REQUIRED_RUN_FILES,
    SCHEMA_VERSION,
    atomic_write_json,
    build_run_id,
    normalize_repo_url,
)
from src.utils.seed import OFFICIAL_SEEDS

_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")
_DISALLOWED_CKPT_EXTS = frozenset({".pt", ".pth", ".ckpt"})
_DISALLOWED_PLOT_EXTS = frozenset({".png", ".pdf", ".jpg", ".jpeg", ".svg"})

QUANTILE_KEYS: Tuple[str, ...] = (
    "abs_p50",
    "abs_p90",
    "abs_p95",
    "abs_p99",
    "sq_p50",
    "sq_p90",
    "sq_p95",
    "sq_p99",
)

REQUIRED_PROVENANCE_KEYS: Tuple[str, ...] = (
    "dataset_key",
    "file_name",
    "sha256",
    "split_type",
    "total_rows",
    "c_in",
    "border1s",
    "border2s",
    "train_windows",
    "val_windows",
    "test_windows",
)

SUMMARY_CSV_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "exp_group",
    "dataset",
    "model",
    "seq_len",
    "pred_len",
    "seed",
    "is_official",
    "owner",
    "baseline_repo_url",
    "baseline_repo_commit",
    "test_mse",
    "test_mae",
    "test_rmse",
    "abs_p50",
    "abs_p90",
    "abs_p95",
    "abs_p99",
    "ch_mse_min",
    "ch_mse_p50",
    "ch_mse_max",
    "h_q1_mse",
    "h_q4_mse",
    "h_deg_q4_q1",
    "win_mse_p50",
    "win_mse_p95",
    "best_epoch",
    "best_val_mse",
    "epochs_ran",
    "params",
    "macs",
    "peak_vram_mb",
    "sec_per_epoch",
    "ms_per_batch",
    "data_sha256",
    "git_commit",
)


def _is_finite_number(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    try:
        return math.isfinite(float(v))
    except Exception:
        return False


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _load_json_dict(path: Path, label: str, errors: List[str]) -> Dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid JSON in {label}: {exc}")
        return {}
    if not isinstance(obj, dict):
        errors.append(f"{label} root must be a JSON object, got {type(obj).__name__}.")
        return {}
    return obj


def _load_manifest_hashes(manifest_path: Optional[str | Path]) -> Dict[str, str]:
    if manifest_path is None:
        return {}
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    ds_map = raw.get("datasets", raw) if isinstance(raw, dict) else {}
    out: Dict[str, str] = {}
    for k, v in ds_map.items():
        if isinstance(v, dict) and v.get("sha256"):
            out[canonicalize_dataset_key(str(k))] = str(v["sha256"]).strip().lower()
            out[str(k).lower()] = str(v["sha256"]).strip().lower()
            if v.get("file_name"):
                out[str(v["file_name"]).lower()] = str(v["sha256"]).strip().lower()
    return out


def discover_run_dirs(exp_dir: str | Path, filter_model: Optional[str] = None) -> List[Path]:
    """Recursively locate candidate run directories under exp_dir (optionally filtered by model)."""
    root = Path(exp_dir)
    if not root.exists():
        return []
    candidates: set[Path] = set()
    for fname in ("config.json", "metrics.json"):
        for fp in root.rglob(fname):
            if fp.parent != root:
                if filter_model is not None:
                    if fp.parent.parent.name.lower() != filter_model.lower():
                        cfg_p = fp.parent / "config.json"
                        try:
                            c = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
                        except Exception:
                            c = {}
                        if not isinstance(c, dict) or str(c.get("model", "")).lower() != filter_model.lower():
                            continue
                candidates.add(fp.parent)
    return sorted(candidates)


def validate_run_dir(
    run_dir: str | Path,
    manifest_hashes: Optional[Dict[str, str]] = None,
    require_official: bool = False,
    require_quantiles: bool = False,
    require_diagnostics: bool = False,
    require_baseline_provenance: bool = False,
    allow_checkpoints: bool = False,
) -> Dict[str, Any]:
    """Validate a single run directory against SPEC-009 & SPEC-010."""
    rdir = Path(run_dir)
    errors: List[str] = []
    warnings: List[str] = []

    for fname in REQUIRED_RUN_FILES:
        fp = rdir / fname
        if not fp.is_file():
            errors.append(f"Missing required file: {fname}")
        elif fp.stat().st_size == 0:
            errors.append(f"Required file is empty: {fname}")

    if errors:
        return {
            "run_dir": str(rdir),
            "run_id": rdir.name,
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "record": None,
        }

    cfg = _load_json_dict(rdir / "config.json", "config.json", errors)
    prov = _load_json_dict(rdir / "data_provenance.json", "data_provenance.json", errors)
    met = _load_json_dict(rdir / "metrics.json", "metrics.json", errors)

    epoch_rows: List[Dict[str, Any]] = []
    try:
        lines = [ln.strip() for ln in (rdir / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            errors.append("epoch_history.jsonl contains zero epoch records.")
        for idx, ln in enumerate(lines, 1):
            row = json.loads(ln)
            if not isinstance(row, dict):
                errors.append(f"epoch_history.jsonl line {idx}: expected JSON object.")
                continue
            if not (_is_finite_number(row.get("train_loss")) and _is_finite_number(row.get("val_mse"))):
                errors.append(f"epoch_history.jsonl line {idx}: non-finite train_loss/val_mse.")
            epoch_rows.append(row)
    except Exception as exc:
        errors.append(f"Invalid JSONL in epoch_history.jsonl: {exc}")

    # Config validation
    run_id = cfg.get("run_id")
    exp_group = cfg.get("exp_group")
    dataset = cfg.get("dataset")
    model_raw = cfg.get("model")
    seq_len = cfg.get("seq_len")
    pred_len = cfg.get("pred_len")
    seed = cfg.get("seed")
    is_official = cfg.get("is_official")
    b_url = cfg.get("baseline_repo_url")
    b_commit = cfg.get("baseline_repo_commit")

    if cfg.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported config schema_version={cfg.get('schema_version')!r} (expected {SCHEMA_VERSION!r}).")

    model = str(model_raw).lower() if isinstance(model_raw, str) and model_raw.strip() else ""
    ds_canon = canonicalize_dataset_key(dataset) if isinstance(dataset, str) and dataset.strip() else ""

    if (
        isinstance(exp_group, str)
        and exp_group.strip()
        and ds_canon
        and model
        and _is_strict_int(seq_len)
        and seq_len > 0
        and _is_strict_int(pred_len)
        and pred_len > 0
        and _is_strict_int(seed)
        and seed >= 0
    ):
        expected_id = build_run_id(exp_group, ds_canon, model, seq_len, pred_len, seed)
        if run_id != expected_id:
            errors.append(f"run_id mismatch: got {run_id!r}, expected {expected_id!r}.")
        expected_leaf = f"L{seq_len}_H{pred_len}_s{seed}"
        if rdir.name != expected_leaf:
            errors.append(f"Directory leaf name mismatch: got {rdir.name!r}, expected {expected_leaf!r}.")
    else:
        errors.append(
            "config.json missing or invalid required fields: exp_group, dataset, model, seq_len, pred_len, seed."
        )

    if not isinstance(is_official, bool):
        errors.append(f"config.json is_official must be a boolean, got {is_official!r}.")
    else:
        if isinstance(exp_group, str) and exp_group.startswith("dev_") and is_official:
            errors.append(f"exp_group={exp_group!r} starts with 'dev_' but has is_official=True.")
        if not is_official and isinstance(exp_group, str) and not exp_group.startswith("dev_"):
            errors.append(f"Non-official run must use 'dev_' exp_group prefix (got {exp_group!r}).")
        if require_official and is_official is not True:
            errors.append("Run has is_official=False while require_official=True.")
        if is_official is True:
            if seed not in OFFICIAL_SEEDS:
                errors.append(f"Official run uses non-standard seed={seed!r} (allowed: {OFFICIAL_SEEDS}).")
            if ds_canon not in DATASET_REGISTRY:
                errors.append(f"Official run uses unregistered dataset={dataset!r}.")

    # Baseline repo provenance check
    if require_baseline_provenance:
        if not b_url or not b_commit:
            errors.append("config.json missing required baseline_repo_url or baseline_repo_commit.")
        else:
            norm_sha = str(b_commit).strip().lower()
            if not _SHA1_40_RE.match(norm_sha):
                errors.append(f"baseline_repo_commit must be 40-char hex SHA-1, got {b_commit!r}.")
            pinned = PINNED_BASELINE_REPOS.get(model)
            if pinned is not None:
                if normalize_repo_url(str(b_url)).lower() != normalize_repo_url(pinned["repo_url"]).lower():
                    errors.append(
                        f"baseline_repo_url mismatch for {model!r}: got {b_url!r}, expected {pinned['repo_url']!r}."
                    )
                if norm_sha != pinned["commit"]:
                    errors.append(
                        f"baseline_repo_commit mismatch for {model!r}: got {norm_sha!r}, expected {pinned['commit']!r}."
                    )

    # Storage policy: recursive scan for disallowed checkpoints and figure files
    all_files = [p for p in rdir.rglob("*") if p.is_file()]
    if not allow_checkpoints:
        if cfg.get("save_checkpoint") is True:
            errors.append("config.json has save_checkpoint=True while allow_checkpoints=False.")
        stray_ckpts = sorted(str(p.relative_to(rdir)) for p in all_files if p.suffix.lower() in _DISALLOWED_CKPT_EXTS)
        if stray_ckpts:
            errors.append(f"Disallowed checkpoint file(s) found under allow_checkpoints=False: {stray_ckpts}.")

    stray_plots = sorted(str(p.relative_to(rdir)) for p in all_files if p.suffix.lower() in _DISALLOWED_PLOT_EXTS)
    if stray_plots:
        errors.append(f"Disallowed plot/figure file(s) found in run directory (SPEC-009 §3): {stray_plots}.")

    # Data provenance cross-validation against config.json & manifest
    if prov.get("val_drop_last") is not False:
        errors.append(f"data_provenance.json violates drop_last=False on val (got {prov.get('val_drop_last')!r}).")
    if prov.get("test_drop_last") is not False:
        errors.append(f"data_provenance.json violates drop_last=False on test (got {prov.get('test_drop_last')!r}).")

    if prov.get("run_id") != run_id:
        errors.append(f"data_provenance.json run_id={prov.get('run_id')!r} != config run_id={run_id!r}.")

    for pk in REQUIRED_PROVENANCE_KEYS:
        if pk not in prov or prov.get(pk) is None:
            errors.append(f"data_provenance.json missing required key '{pk}'.")

    prov_ds_raw = prov.get("dataset_key")
    if isinstance(prov_ds_raw, str) and prov_ds_raw.strip() and ds_canon:
        if canonicalize_dataset_key(prov_ds_raw) != ds_canon:
            errors.append(
                f"data_provenance.json dataset_key={prov_ds_raw!r} does not match config dataset={ds_canon!r}."
            )

    b1s = prov.get("border1s")
    b2s = prov.get("border2s")
    sfit = prov.get("scaler_fit_slice")
    if isinstance(b1s, list) and isinstance(b2s, list) and len(b1s) == 3 and len(b2s) == 3:
        if sfit is not None and sfit != [b1s[0], b2s[0]]:
            errors.append(
                f"data_provenance.json scaler_fit_slice={sfit!r} != train slice {[b1s[0], b2s[0]]!r}."
            )

    sha = str(prov.get("sha256", "")).strip().lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        errors.append(f"data_provenance.json has invalid sha256={sha!r}.")
    elif manifest_hashes and ds_canon:
        expected_sha = manifest_hashes.get(ds_canon)
        if expected_sha is None:
            warnings.append(f"Dataset {ds_canon!r} not found in provided data_manifest.json.")
        elif sha != expected_sha:
            errors.append(
                f"Data SHA-256 mismatch vs manifest for {ds_canon!r}: run={sha[:12]}... vs manifest={expected_sha[:12]}...."
            )

    # Metrics validation
    if met.get("status") != "completed":
        errors.append(f"metrics.json status={met.get('status')!r} (expected 'completed').")
    if met.get("run_id") != run_id:
        errors.append(f"metrics.json run_id={met.get('run_id')!r} != config run_id={run_id!r}.")

    for mk in ("test_mse", "test_mae", "test_rmse"):
        mv = met.get(mk)
        if not _is_finite_number(mv) or float(mv) < 0.0:
            errors.append(f"metrics.json invalid {mk}={mv!r}.")

    eq = met.get("error_quantiles")
    if require_quantiles:
        if not isinstance(eq, dict):
            errors.append("metrics.json missing required error_quantiles block.")
        else:
            for qk in QUANTILE_KEYS:
                if not _is_finite_number(eq.get(qk)):
                    errors.append(f"metrics.json error_quantiles missing/invalid key {qk!r}.")

    pc = met.get("per_channel")
    hp = met.get("horizon_profile")
    ws = met.get("window_error_stats")
    if require_diagnostics:
        if not isinstance(pc, dict):
            errors.append("metrics.json missing required per_channel block.")
        else:
            for sname in ("mse_summary", "mae_summary"):
                sdict = pc.get(sname)
                if not isinstance(sdict, dict) or not all(_is_finite_number(sdict.get(k)) for k in ("min", "p50", "max", "mean")):
                    errors.append(f"metrics.json per_channel.{sname} missing required finite stats (min, p50, max, mean).")
            if not isinstance(pc.get("worst_5"), list) or len(pc["worst_5"]) == 0:
                errors.append("metrics.json per_channel.worst_5 must be a non-empty list.")
            if not isinstance(pc.get("best_5"), list) or len(pc["best_5"]) == 0:
                errors.append("metrics.json per_channel.best_5 must be a non-empty list.")
            n_ch = pc.get("n_channels")
            if _is_strict_int(n_ch) and 0 < n_ch <= 32:
                if not isinstance(pc.get("mse_by_channel"), dict) or not isinstance(pc.get("mae_by_channel"), dict):
                    errors.append("metrics.json per_channel must include mse_by_channel/mae_by_channel when n_channels <= 32.")

        if not isinstance(hp, dict) or not all(
            _is_finite_number(hp.get(k))
            for k in ("q1_mse", "q2_mse", "q3_mse", "q4_mse", "q1_mae", "q2_mae", "q3_mae", "q4_mae")
        ):
            errors.append("metrics.json missing required horizon_profile (q1..q4 mse and mae).")

        if not isinstance(ws, dict):
            errors.append("metrics.json missing required window_error_stats block.")
        else:
            ws_sum = ws.get("mse_summary")
            if not isinstance(ws_sum, dict) or not all(_is_finite_number(ws_sum.get(k)) for k in ("min", "p50", "p95", "max")):
                errors.append("metrics.json window_error_stats.mse_summary missing required finite stats.")
            if not isinstance(ws.get("worst_5_windows"), list) or len(ws["worst_5_windows"]) == 0:
                errors.append("metrics.json window_error_stats.worst_5_windows must be a non-empty list.")

    passed = len(errors) == 0
    record: Optional[Dict[str, Any]] = None
    if passed:
        eff = met.get("efficiency") if isinstance(met.get("efficiency"), dict) else {}
        eq_map = eq if isinstance(eq, dict) else {}
        pc_sum = (pc.get("mse_summary") or {}) if isinstance(pc, dict) else {}
        hp_map = hp if isinstance(hp, dict) else {}
        ws_sum = (ws.get("mse_summary") or {}) if isinstance(ws, dict) else {}
        env = cfg.get("environment") if isinstance(cfg.get("environment"), dict) else {}
        record = {
            "run_id": run_id,
            "exp_group": exp_group,
            "dataset": ds_canon,
            "model": model,
            "seq_len": int(seq_len),
            "pred_len": int(pred_len),
            "seed": int(seed),
            "is_official": bool(is_official),
            "owner": cfg.get("owner", ""),
            "baseline_repo_url": b_url,
            "baseline_repo_commit": b_commit,
            "test_mse": float(met["test_mse"]),
            "test_mae": float(met["test_mae"]),
            "test_rmse": float(met["test_rmse"]),
            "abs_p50": eq_map.get("abs_p50"),
            "abs_p90": eq_map.get("abs_p90"),
            "abs_p95": eq_map.get("abs_p95"),
            "abs_p99": eq_map.get("abs_p99"),
            "ch_mse_min": pc_sum.get("min"),
            "ch_mse_p50": pc_sum.get("p50"),
            "ch_mse_max": pc_sum.get("max"),
            "h_q1_mse": hp_map.get("q1_mse"),
            "h_q4_mse": hp_map.get("q4_mse"),
            "h_deg_q4_q1": hp_map.get("degradation_q4_over_q1"),
            "win_mse_p50": ws_sum.get("p50"),
            "win_mse_p95": ws_sum.get("p95"),
            "best_epoch": met.get("best_epoch"),
            "best_val_mse": met.get("best_val_mse"),
            "epochs_ran": met.get("epochs_ran", len(epoch_rows)),
            "params": eff.get("params"),
            "macs": eff.get("macs"),
            "peak_vram_mb": eff.get("peak_vram_mb"),
            "sec_per_epoch": eff.get("sec_per_epoch"),
            "ms_per_batch": eff.get("ms_per_batch"),
            "data_sha256": sha,
            "git_commit": env.get("git_commit"),
        }

    return {
        "run_dir": str(rdir),
        "run_id": run_id or rdir.name,
        "passed": passed,
        "errors": errors,
        "warnings": warnings,
        "record": record,
    }


def check_matrix_coverage(
    records: Sequence[Dict[str, Any]],
    model: str,
    datasets: Sequence[str],
    horizons: Sequence[int],
    seq_len: int = 96,
    seeds: Sequence[int] = OFFICIAL_SEEDS,
) -> Dict[str, Any]:
    """Verify complete (dataset x horizon x seed) coverage for a given model."""
    present = {
        (canonicalize_dataset_key(str(r["dataset"])), int(r["seq_len"]), int(r["pred_len"]), int(r["seed"]))
        for r in records
        if str(r["model"]).lower() == model.lower()
    }
    expected_total = len(datasets) * len(horizons) * len(seeds)
    missing: List[str] = []
    for ds in datasets:
        ds_k = canonicalize_dataset_key(ds)
        for h in horizons:
            for s in seeds:
                if (ds_k, int(seq_len), int(h), int(s)) not in present:
                    missing.append(f"{ds_k}/L{seq_len}_H{h}_s{s}")
    return {
        "model": model,
        "expected_runs": expected_total,
        "found_runs": expected_total - len(missing),
        "complete": len(missing) == 0,
        "missing": missing,
    }


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=list(fieldnames))
            writer.writeheader()
            for rec in rows:
                writer.writerow({k: rec.get(k) for k in fieldnames})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def validate_and_aggregate(
    exp_dir: str | Path,
    manifest_path: Optional[str | Path] = None,
    require_official: bool = False,
    require_quantiles: bool = False,
    require_diagnostics: bool = False,
    require_baseline_provenance: bool = False,
    allow_checkpoints: bool = False,
    filter_model: Optional[str] = None,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """
    Validate runs under exp_dir and aggregate passing runs.
    When `filter_model` is set, writes model-scoped files (`summary_<model>.csv`, etc.)
    so shared top-level `summary.*` files are never clobbered.
    """
    root = Path(exp_dir)
    manifest_hashes = _load_manifest_hashes(manifest_path) if manifest_path else {}
    run_dirs = discover_run_dirs(root, filter_model=filter_model)

    results: List[Dict[str, Any]] = []
    valid_records: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for rdir in run_dirs:
        res = validate_run_dir(
            rdir,
            manifest_hashes=manifest_hashes,
            require_official=require_official,
            require_quantiles=require_quantiles,
            require_diagnostics=require_diagnostics,
            require_baseline_provenance=require_baseline_provenance,
            allow_checkpoints=allow_checkpoints,
        )
        if res["passed"] and res["record"] is not None:
            rid = res["record"]["run_id"]
            if rid in seen_ids:
                res["passed"] = False
                res["errors"].append(f"Duplicate run_id detected: {rid}")
                res["record"] = None
            else:
                seen_ids.add(rid)
                valid_records.append(res["record"])
        results.append(res)

    groups: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for rec in valid_records:
        key = (rec["dataset"], rec["model"], int(rec["seq_len"]), int(rec["pred_len"]))
        groups[key].append(rec)

    grouped_list: List[Dict[str, Any]] = []
    group_errors: List[str] = []
    for (ds, mdl, slen, plen), recs in sorted(groups.items()):
        seeds = sorted(int(r["seed"]) for r in recs)
        mses = [float(r["test_mse"]) for r in recs]
        maes = [float(r["test_mae"]) for r in recs]
        rmses = [float(r["test_rmse"]) for r in recs]

        def _mean_std(vals: List[float]) -> Tuple[float, float]:
            m = statistics.fmean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return m, s

        mse_m, mse_s = _mean_std(mses)
        mae_m, mae_s = _mean_std(maes)
        rmse_m, rmse_s = _mean_std(rmses)

        p95s = [float(r["abs_p95"]) for r in recs if _is_finite_number(r.get("abs_p95"))]
        p99s = [float(r["abs_p99"]) for r in recs if _is_finite_number(r.get("abs_p99"))]
        shas = sorted({str(r["data_sha256"]) for r in recs if r.get("data_sha256")})
        if len(shas) > 1:
            group_errors.append(
                f"Inconsistent data_sha256 across seeds in group ({ds}, {mdl}, L={slen}, H={plen}): {shas}."
            )

        grouped_list.append(
            {
                "dataset": ds,
                "model": mdl,
                "seq_len": slen,
                "pred_len": plen,
                "n_seeds": len(recs),
                "seeds": seeds,
                "seed_complete_3": set(seeds) == set(OFFICIAL_SEEDS),
                "data_sha256": shas[0] if len(shas) == 1 else shas,
                "data_sha256_consistent": len(shas) <= 1,
                "test_mse_mean": round(mse_m, 6),
                "test_mse_std": round(mse_s, 6),
                "test_mae_mean": round(mae_m, 6),
                "test_mae_std": round(mae_s, 6),
                "test_rmse_mean": round(rmse_m, 6),
                "test_rmse_std": round(rmse_s, 6),
                "abs_p95_mean": round(statistics.fmean(p95s), 6) if p95s else None,
                "abs_p99_mean": round(statistics.fmean(p99s), 6) if p99s else None,
            }
        )

    n_total = len(results)
    n_passed = sum(1 for r in results if r["passed"])
    n_failed = n_total - n_passed

    report = {
        "schema_version": SCHEMA_VERSION,
        "exp_dir": str(root),
        "filter_model": filter_model,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "require_official": bool(require_official),
        "require_quantiles": bool(require_quantiles),
        "require_diagnostics": bool(require_diagnostics),
        "require_baseline_provenance": bool(require_baseline_provenance),
        "total_runs": n_total,
        "passed_runs": n_passed,
        "failed_runs": n_failed,
        "group_errors": group_errors,
        "all_passed": n_failed == 0 and len(group_errors) == 0 and n_total > 0,
        "runs": [
            {
                "run_id": r["run_id"],
                "run_dir": r["run_dir"],
                "passed": r["passed"],
                "errors": r["errors"],
                "warnings": r["warnings"],
            }
            for r in results
        ],
    }

    if write_outputs and root.exists():
        suffix = f"_{filter_model.lower()}" if filter_model else ""
        atomic_write_json(root / f"validation_report{suffix}.json", report)
        atomic_write_json(
            root / f"summary_grouped{suffix}.json",
            {
                "schema_version": SCHEMA_VERSION,
                "exp_dir": str(root),
                "filter_model": filter_model,
                "n_valid_runs": len(valid_records),
                "groups": grouped_list,
            },
        )
        _atomic_write_csv(
            root / f"summary{suffix}.csv",
            SUMMARY_CSV_COLUMNS,
            sorted(valid_records, key=lambda x: x["run_id"]),
        )

    return {
        "report": report,
        "records": valid_records,
        "grouped": grouped_list,
    }
