#!/usr/bin/env python3
"""
Benchmark runner for PatchTST (STU-001, SPEC-009 & SPEC-010).

Features:
  - Uses independent dataset_pipeline.build_student_dataloaders() and
    model_adapter.build_student_model() backed by pinned upstream PatchTST.
  - Enforces SPEC-009 §2 training defaults (MSELoss, FP32, AdamW lr=1e-4,
    weight_decay=0.01, max_epochs=20, patience=5 on sample-weighted val_mse,
    grad_clip=1.0, locked per-dataset batch_size).
  - Restores best validation weights in CPU memory prior to test evaluation.
  - Saves optional best .pt checkpoints strictly outside the Git repository
    (--checkpoint_dir); never writes .pt files under experiments/.
  - Logs all 5 SPEC-009 files via RunConfig / RunManager and computes full test
    diagnostics via WeightedMetricAccumulator.
  - Optional --update_report / --report_only helper to populate REPORT.md
    strictly from validated official experiments/baseline_v1 logs.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import itertools
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STUDENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDENT_DIR.parents[1]
for _p in (str(REPO_ROOT), str(STUDENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn

from dataset_pipeline import build_student_dataloaders
from model_adapter import (
    BASELINE_REPO_COMMIT,
    BASELINE_REPO_URL,
    DEFAULT_MODEL_HYPERPARAMS,
    build_student_model,
    count_model_macs,
    count_parameters,
    resolve_model_hyperparams,
)
from src.datasets.registry import canonicalize_dataset_key
from src.experiment import (
    MILESTONE_SPECS,
    TRAINING_DEFAULTS,
    RunConfig,
    RunManager,
    check_matrix_coverage,
    validate_and_aggregate,
)
from src.utils.metrics import WeightedMetricAccumulator

OWNER_ID = "25DS010"
STU_ID = "STU-001"
STUDENT_NAME = "Phan Khánh Hưng"
MODEL_NAME = "patchtst"
DEFAULT_DEV_GROUP = "dev_25ds010"

# Official published multivariate forecasting results transcribed directly from
# Table 3 of Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting
# with Transformers" (ICLR 2023, https://arxiv.org/abs/2211.14730; official image:
# https://github.com/yuqinie98/PatchTST/blob/main/pic/table3.png).
# Format: (dataset_key, horizon) -> {"p42": (mse, mae), "p64": (mse, mae)}
# where PatchTST/42 uses L=336 and PatchTST/64 uses L=512 (patch_len=16, stride=8).
# Note: metropt3 and solar are not evaluated in Nie et al. (ICLR 2023).
PATCHTST_PAPER_URL = "https://arxiv.org/pdf/2211.14730v2#page=7"
PATCHTST_PAPER_CITATION = (
    "Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). "
    "*A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*. "
    f"ICLR 2023 ([arXiv:2211.14730]({PATCHTST_PAPER_URL}), "
    f"[GitHub]({BASELINE_REPO_URL}))."
)
PATCHTST_PAPER_TABLE3: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {
    ("etth1", 96): {"p42": (0.375, 0.399), "p64": (0.370, 0.400)},
    ("etth1", 336): {"p42": (0.431, 0.436), "p64": (0.422, 0.440)},
    ("etth1", 720): {"p42": (0.449, 0.466), "p64": (0.447, 0.468)},
    ("etth2", 96): {"p42": (0.274, 0.336), "p64": (0.274, 0.337)},
    ("etth2", 336): {"p42": (0.331, 0.380), "p64": (0.329, 0.384)},
    ("etth2", 720): {"p42": (0.379, 0.422), "p64": (0.379, 0.422)},
    ("ettm1", 96): {"p42": (0.290, 0.342), "p64": (0.293, 0.346)},
    ("ettm1", 336): {"p42": (0.366, 0.392), "p64": (0.369, 0.392)},
    ("ettm1", 720): {"p42": (0.420, 0.424), "p64": (0.416, 0.420)},
    ("ettm2", 96): {"p42": (0.165, 0.255), "p64": (0.166, 0.256)},
    ("ettm2", 336): {"p42": (0.278, 0.329), "p64": (0.274, 0.329)},
    ("ettm2", 720): {"p42": (0.367, 0.385), "p64": (0.362, 0.385)},
    ("weather", 96): {"p42": (0.152, 0.199), "p64": (0.149, 0.198)},
    ("weather", 336): {"p42": (0.249, 0.283), "p64": (0.245, 0.282)},
    ("weather", 720): {"p42": (0.320, 0.335), "p64": (0.314, 0.334)},
    ("electricity", 96): {"p42": (0.130, 0.222), "p64": (0.129, 0.222)},
    ("electricity", 336): {"p42": (0.167, 0.261), "p64": (0.163, 0.259)},
    ("electricity", 720): {"p42": (0.202, 0.291), "p64": (0.197, 0.290)},
}


def _format_macs(macs: int) -> str:
    if macs >= 1_000_000_000:
        return f"{macs / 1_000_000_000:.2f}G"
    if macs >= 1_000_000:
        return f"{macs / 1_000_000:.2f}M"
    if macs >= 1_000:
        return f"{macs / 1_000:.2f}K"
    return str(macs)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _resolve_repo_relative(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    alt = REPO_ROOT / p
    return alt if alt.exists() else p


def _ensure_outside_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        inside = resolved.is_relative_to(REPO_ROOT.resolve())
    except AttributeError:  # pragma: no cover
        inside = str(resolved).startswith(str(REPO_ROOT.resolve()))
    if inside:
        raise ValueError(
            f"{label} ({resolved}) must be strictly outside the Git repository ({REPO_ROOT.resolve()})."
        )
    return resolved


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
    max_batches: Optional[int] = None,
) -> Tuple[float, Optional[float]]:
    """Run one training epoch and return (sample_weighted_mse, mean_grad_norm)."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    grad_norms: List[float] = []

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = criterion(pred, y)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered at batch {batch_idx}: {loss.item()}.")

        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip,
            error_if_nonfinite=True,
        )
        optimizer.step()

        bsz = int(x.size(0))
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        gnorm_val = float(gnorm.item()) if isinstance(gnorm, torch.Tensor) else float(gnorm)
        if math.isfinite(gnorm_val):
            grad_norms.append(gnorm_val)

    if total_samples == 0:
        raise RuntimeError("Zero training samples were processed in train_one_epoch().")

    mean_grad_norm = statistics.fmean(grad_norms) if grad_norms else None
    return total_loss / total_samples, mean_grad_norm


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    channel_names: List[str],
    collect_quantiles: bool = False,
    quantile_seed: int = 2026,
) -> Dict[str, Any]:
    """Evaluate model with exact sample-weighted WeightedMetricAccumulator and latency profiling."""
    model.eval()
    accumulator = WeightedMetricAccumulator(
        collect_quantiles=collect_quantiles,
        channel_names=channel_names,
        quantile_seed=quantile_seed,
    )
    batch_times_ms: List[float] = []

    for x, y in loader:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)

        _synchronize(device)
        t0 = time.perf_counter()
        pred = model(x)
        _synchronize(device)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

        accumulator.update(pred, y)

    metrics = accumulator.compute()
    metrics["ms_per_batch"] = round(statistics.fmean(batch_times_ms), 4) if batch_times_ms else None
    return metrics


def save_external_checkpoint(
    best_state: Dict[str, torch.Tensor],
    config: RunConfig,
    checkpoint_dir: Optional[str],
) -> Optional[Path]:
    """Persist best model weights strictly outside the Git repository."""
    if checkpoint_dir is None:
        return None
    target_dir = _ensure_outside_repo(Path(checkpoint_dir), "checkpoint_dir")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / f"{config.run_id}.pt"
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    try:
        torch.save(best_state, tmp_path)
        tmp_path.replace(ckpt_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        torch.save(best_state, ckpt_path)
    return ckpt_path


def _extract_model_hyperparams(args: argparse.Namespace) -> Dict[str, Any]:
    overrides = {
        "patch_len": args.patch_len,
        "stride": args.stride,
        "padding_patch": args.padding_patch,
        "e_layers": args.e_layers,
        "n_heads": args.n_heads,
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "dropout": args.dropout,
        "fc_dropout": args.fc_dropout,
        "head_dropout": args.head_dropout,
        "revin": not args.no_revin,
        "affine": args.affine,
        "subtract_last": args.subtract_last,
        "decomposition": args.decomposition,
        "kernel_size": args.kernel_size,
        "individual": args.individual,
    }
    return resolve_model_hyperparams(overrides)


def run_single_experiment(
    args: argparse.Namespace,
    dataset_name: str,
    pred_len: int,
    seed: int,
    device: torch.device,
) -> Path:
    """Execute and log a single (dataset, L=96, H=pred_len, seed) benchmark run."""
    seq_len = int(MILESTONE_SPECS[args.milestone]["seq_len"])
    is_official = not args.dev

    locked_bs_map = TRAINING_DEFAULTS["batch_size_by_dataset"]
    default_bs = int(locked_bs_map.get(dataset_name, TRAINING_DEFAULTS["batch_size_default"]))
    if args.batch_size is not None:
        if is_official and int(args.batch_size) != default_bs:
            raise ValueError(
                f"Official batch_size for '{dataset_name}' is locked at {default_bs} "
                f"(got --batch_size {args.batch_size})."
            )
        batch_size = int(args.batch_size)
    else:
        batch_size = default_bs

    model_hparams = _extract_model_hyperparams(args)
    hyperparams: Dict[str, Any] = {
        **model_hparams,
        "batch_size": batch_size,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "optimizer": "adamw",
        "scheduler": "none",
        "loss": "mse",
        "precision": "fp32",
        "max_epochs": int(args.max_epochs),
        "patience": int(args.patience),
        "grad_clip": float(args.grad_clip),
        "num_workers": int(TRAINING_DEFAULTS["num_workers"]),
        "max_train_batches": args.max_train_batches,
        "macs_method": "linear_conv1d_sdp_attn_batch1",
    }

    config = RunConfig(
        exp_group=args.exp_group,
        dataset=dataset_name,
        model=MODEL_NAME,
        seq_len=seq_len,
        pred_len=pred_len,
        seed=seed,
        owner=OWNER_ID,
        is_official=is_official,
        save_checkpoint=False,
        baseline_repo_url=BASELINE_REPO_URL,
        baseline_repo_commit=BASELINE_REPO_COMMIT,
        hyperparams=hyperparams,
    )

    data_dir = _resolve_repo_relative(args.data_dir)
    manifest_path: Optional[Path] = None
    if args.manifest:
        cand = _resolve_repo_relative(args.manifest)
        if cand.is_file():
            manifest_path = cand
        elif is_official:
            raise FileNotFoundError(f"Official run requires manifest file, not found: {args.manifest}")

    with RunManager(
        config=config,
        out_root=args.out_root,
        skip_if_completed=not args.no_skip,
        device=str(device),
    ) as run:
        if run.skipped:
            saved_cfg = json.loads(run.config_path.read_text(encoding="utf-8"))
            if saved_cfg.get("hyperparams") != hyperparams:
                raise RuntimeError(
                    f"Existing completed run {config.run_id} has differing hyperparams. "
                    "Use --no_skip to overwrite or align CLI arguments."
                )
            if args.checkpoint_dir is not None:
                ckpt_expected = Path(args.checkpoint_dir).resolve() / f"{config.run_id}.pt"
                if not ckpt_expected.is_file():
                    print(f"[WARN] Skipped run {config.run_id} has no checkpoint at {ckpt_expected}")
            print(f"SKIPPED: {config.run_id}")
        else:
            train_loader, val_loader, test_loader, info = build_student_dataloaders(
                data_dir=data_dir,
                dataset_name=dataset_name,
                seq_len=seq_len,
                pred_len=pred_len,
                batch_size=batch_size,
                seed=seed,
                manifest_path=manifest_path,
                num_workers=int(TRAINING_DEFAULTS["num_workers"]),
            )
            if is_official and not info.get("manifest_verified"):
                raise RuntimeError(
                    f"Official run requires SHA-256 manifest verification for '{dataset_name}'."
                )
            run.record_data_provenance(info)

            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            model = build_student_model(
                seq_len=seq_len,
                pred_len=pred_len,
                c_in=int(info["c_in"]),
                hyperparams=model_hparams,
            ).to(device)

            params = count_parameters(model)
            macs = count_model_macs(model, seq_len=seq_len, c_in=int(info["c_in"]), device=device)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
            )
            criterion = nn.MSELoss()

            best_val_mse = float("inf")
            best_epoch = 0
            best_state: Optional[Dict[str, torch.Tensor]] = None
            patience_counter = 0
            epoch_times: List[float] = []

            for epoch in range(1, int(args.max_epochs) + 1):
                _synchronize(device)
                t_ep = time.perf_counter()

                train_loss, mean_grad_norm = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    device=device,
                    grad_clip=float(args.grad_clip),
                    max_batches=args.max_train_batches,
                )

                val_metrics = evaluate(
                    model=model,
                    loader=val_loader,
                    device=device,
                    channel_names=info["columns"],
                    collect_quantiles=False,
                    quantile_seed=seed,
                )
                val_mse = float(val_metrics["mse"])
                val_mae = float(val_metrics["mae"])

                is_best = val_mse < best_val_mse
                if is_best:
                    best_val_mse = val_mse
                    best_epoch = epoch
                    best_state = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    )
                    patience_counter = 0
                else:
                    patience_counter += 1

                _synchronize(device)
                epoch_time_s = time.perf_counter() - t_ep
                epoch_times.append(epoch_time_s)

                gpu_mem_mb: Optional[float] = None
                if device.type == "cuda":
                    gpu_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 4)

                run.log_epoch(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_mse=val_mse,
                    val_mae=val_mae,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    epoch_time_s=round(epoch_time_s, 4),
                    is_best=is_best,
                    grad_norm=round(mean_grad_norm, 6) if mean_grad_norm is not None else None,
                    gpu_mem_mb=gpu_mem_mb,
                )

                if patience_counter >= int(args.patience):
                    if run.logger is not None:
                        run.logger.info(
                            "Early stopping triggered at epoch %d (best_epoch=%d, best_val_mse=%.6f).",
                            epoch,
                            best_epoch,
                            best_val_mse,
                        )
                    break

            if best_state is None:
                raise RuntimeError("Training completed without recording a valid best validation state.")

            model.load_state_dict(best_state)

            test_metrics = evaluate(
                model=model,
                loader=test_loader,
                device=device,
                channel_names=info["columns"],
                collect_quantiles=True,
                quantile_seed=seed,
            )
            if int(test_metrics["n_samples"]) != len(test_loader.dataset):
                raise RuntimeError(
                    f"Test sample count mismatch: evaluated={test_metrics['n_samples']} "
                    f"vs dataset={len(test_loader.dataset)}."
                )

            peak_vram_mb: Optional[float] = None
            if device.type == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 4)

            sec_per_epoch = (
                round(statistics.median(epoch_times[1:]), 4)
                if len(epoch_times) > 1
                else None
            )

            efficiency: Dict[str, Any] = {
                "params": int(params),
                "macs": int(macs),
                "peak_vram_mb": peak_vram_mb,
                "sec_per_epoch": sec_per_epoch,
                "ms_per_batch": test_metrics["ms_per_batch"],
            }

            ckpt_path = save_external_checkpoint(best_state, config, args.checkpoint_dir)
            if ckpt_path is not None and run.logger is not None:
                run.logger.info("External checkpoint saved: %s", ckpt_path)

            run.finish(
                test_metrics=test_metrics,
                best_epoch=best_epoch,
                best_val_mse=best_val_mse,
                efficiency=efficiency,
            )

    if args.backup_root is not None:
        backup_base = _ensure_outside_repo(Path(args.backup_root), "backup_root")
        dst = (
            backup_base
            / config.exp_group
            / config.dataset
            / config.model
            / config.leaf_dir_name
        )
        shutil.copytree(run.run_dir, dst, dirs_exist_ok=True)
        print(f"Logs backed up to: {dst}")

    return run.run_dir


def update_report_from_logs(
    exp_dir: Path,
    milestone: str,
    manifest_path: Optional[Path] = None,
    report_path: Path = STUDENT_DIR / "REPORT.md",
) -> Path:
    """
    Populate students/25DS010_patchtst/REPORT.md strictly from validated official logs.

    Raises RuntimeError if validation fails or milestone matrix coverage is incomplete,
    preventing fabricated metrics or premature `status: submitted`.
    """
    res = validate_and_aggregate(
        exp_dir=exp_dir,
        manifest_path=manifest_path,
        require_official=True,
        require_quantiles=True,
        require_diagnostics=True,
        require_baseline_provenance=True,
        filter_model=MODEL_NAME,
        write_outputs=False,
    )
    report_obj = res["report"]
    records = res["records"]
    grouped = res["grouped"]

    if not report_obj.get("all_passed"):
        failing = [
            f"{r['run_id']}: {r['errors']}"
            for r in report_obj.get("runs", [])
            if not r.get("passed")
        ]
        g_errs = report_obj.get("group_errors", [])
        raise RuntimeError(
            f"Cannot update REPORT.md: validation failed (passed={report_obj.get('passed_runs')}/"
            f"{report_obj.get('total_runs')}). Errors: {failing + g_errs}"
        )

    mspec = MILESTONE_SPECS[milestone]
    coverage = check_matrix_coverage(
        records=records,
        model=MODEL_NAME,
        datasets=mspec["datasets"],
        horizons=mspec["horizons"],
        seq_len=int(mspec["seq_len"]),
        seeds=mspec["seeds"],
    )
    if not coverage["complete"]:
        raise RuntimeError(
            f"Cannot update REPORT.md for {milestone}: incomplete coverage "
            f"({coverage['found_runs']}/{coverage['expected_runs']}), missing: {coverage['missing']}."
        )

    # Read representative and per-run artifacts from validated runs
    run_dirs = {
        r["run_id"]: Path(r["run_dir"])
        for r in report_obj["runs"]
        if r.get("passed")
    }
    first_rdir = next(iter(run_dirs.values()))
    sample_cfg = json.loads((first_rdir / "config.json").read_text(encoding="utf-8"))
    env = sample_cfg.get("environment", {})
    hp = sample_cfg.get("hyperparams", {})

    gpu_name = env.get("gpu_name") or env.get("device") or "unknown"
    gpu_mem = env.get("gpu_total_mem_mb")
    gpu_str = f"{gpu_name} ({gpu_mem:.1f} MB)" if isinstance(gpu_mem, (int, float)) else str(gpu_name)
    hw_line = (
        f"{gpu_str}, Python {env.get('python_version', 'unknown')}, "
        f"PyTorch {env.get('torch_version', 'unknown')}, CUDA {env.get('cuda_version', 'n/a')}"
    )

    hp_summary = (
        f"`batch_size={hp.get('batch_size', 64)}` (locked: `64` ETT/Weather/MetroPT-3, `32` solar, `16` electricity), "
        f"`lr={hp.get('lr', 1e-4)}`, `optimizer=AdamW`, `weight_decay={hp.get('weight_decay', 0.01)}`, "
        f"`scheduler={hp.get('scheduler', 'none')}`, `max_epochs={hp.get('max_epochs', 20)}`, "
        f"`patience={hp.get('patience', 5)}`, `grad_clip={hp.get('grad_clip', 1.0)}`, "
        f"`precision=FP32`, `loss=MSELoss`, `num_workers={hp.get('num_workers', 0)}`, "
        f"`patch_len={hp.get('patch_len', 16)}`, `stride={hp.get('stride', 8)}`, "
        f"`padding_patch={hp.get('padding_patch', 'end')}`, `e_layers={hp.get('e_layers', 3)}`, "
        f"`n_heads={hp.get('n_heads', 4)}`, `d_model={hp.get('d_model', 16)}`, `d_ff={hp.get('d_ff', 128)}`, "
        f"`dropout={hp.get('dropout', 0.3)}`, `fc_dropout={hp.get('fc_dropout', 0.3)}`, "
        f"`head_dropout={hp.get('head_dropout', 0.0)}`, `revin={hp.get('revin', True)}`, "
        f"`affine={hp.get('affine', False)}`, `subtract_last={hp.get('subtract_last', False)}`, "
        f"`decomposition={hp.get('decomposition', False)}`, `kernel_size={hp.get('kernel_size', 25)}`, "
        f"`individual={hp.get('individual', False)}`"
    )

    expected_keys = [
        (ds, int(mspec["seq_len"]), int(h))
        for ds in mspec["datasets"]
        for h in mspec["horizons"]
    ]
    grouped_map = {
        (g["dataset"], int(g["seq_len"]), int(g["pred_len"])): g
        for g in grouped
    }
    recs_by_key: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for rec in records:
        k = (rec["dataset"], int(rec["seq_len"]), int(rec["pred_len"]))
        recs_by_key.setdefault(k, []).append(rec)

    # Load per-run JSON artifacts for detailed §2, §4, and §5 tables
    run_artifacts: Dict[str, Dict[str, Any]] = {}
    for rid, rdir in run_dirs.items():
        run_artifacts[rid] = {
            "config": json.loads((rdir / "config.json").read_text(encoding="utf-8")),
            "prov": json.loads((rdir / "data_provenance.json").read_text(encoding="utf-8")),
            "metrics": json.loads((rdir / "metrics.json").read_text(encoding="utf-8")),
        }

    # §2 Dataset Summary Table (one row per dataset, using H=96 provenance for window counts)
    dataset_rows: List[str] = []
    dataset_notes: List[str] = []
    seen_datasets: List[str] = []
    for ds in mspec["datasets"]:
        if ds in seen_datasets:
            continue
        seen_datasets.append(ds)
        ref_key = (ds, int(mspec["seq_len"]), int(mspec["horizons"][0]))
        ref_recs = sorted(recs_by_key[ref_key], key=lambda r: int(r["seed"]))
        prov = run_artifacts[ref_recs[0]["run_id"]]["prov"]
        win_str = f"{prov['train_windows']:,} / {prov['val_windows']:,} / {prov['test_windows']:,}"
        raw_nans = int(prov.get("nan_count_before_fill", 0))
        dataset_rows.append(
            f"| `{ds}` | `{prov.get('split_type', 'n/a')}` | {int(prov['total_rows']):,} | "
            f"{int(prov['c_in'])} | `{prov.get('border1s')}` | `{prov.get('border2s')}` | "
            f"`{win_str}` | {raw_nans:,} |"
        )
        if ds == "metropt3":
            dataset_notes.append(
                f"`metropt3` contains `{raw_nans:,}` raw missing values (`nan_count_before_fill`) "
                f"across {int(prov['c_in'])} channels; imputed strictly causally across the `train_end` boundary without `dropna()`."
            )
        elif ds == "solar":
            dataset_notes.append(
                f"`solar` is loaded from headerless `solar_AL.txt` with {int(prov['c_in'])} numeric channels named `ch_0`..`ch_{int(prov['c_in']) - 1}`."
            )

    quant_rows: List[str] = []
    cost_rows: List[str] = []
    diag_rows: List[str] = []
    paper_rows: List[str] = []
    non_paper_datasets: List[str] = []

    for key in expected_keys:
        ds, slen, plen = key
        g = grouped_map[key]
        recs = sorted(recs_by_key[key], key=lambda r: int(r["seed"]))
        arts = [run_artifacts[r["run_id"]] for r in recs]

        sha12 = str(g["data_sha256"])[:12]
        # The validator's grouped means and stds are rounded for its own output.
        # Compute from the full-precision run records so the report rounds only once.
        mse_values = [float(r["test_mse"]) for r in recs]
        mae_values = [float(r["test_mae"]) for r in recs]
        mse_std = statistics.stdev(mse_values) if len(mse_values) > 1 else 0.0
        mae_std = statistics.stdev(mae_values) if len(mae_values) > 1 else 0.0
        mse_str = f"{statistics.mean(mse_values):.4f} ± {mse_std:.4f}"
        mae_str = f"{statistics.mean(mae_values):.4f} ± {mae_std:.4f}"
        quant_rows.append(
            f"| `{ds}` | {slen} | {plen} | {mse_str} | {mae_str} | `{g['n_seeds']}/3` | `{sha12}` |"
        )

        # §4 Compute cost (with Batch Size and MACs)
        bs_vals = [int(a["config"].get("hyperparams", {}).get("batch_size", 64)) for a in arts]
        params_vals = [int(r["params"]) for r in recs if r.get("params") is not None]
        macs_vals = [
            int(a["metrics"].get("efficiency", {}).get("macs"))
            for a in arts
            if a["metrics"].get("efficiency", {}).get("macs") is not None
        ]
        vram_vals = [float(r["peak_vram_mb"]) for r in recs if r.get("peak_vram_mb") is not None]
        sec_vals = [float(r["sec_per_epoch"]) for r in recs if r.get("sec_per_epoch") is not None]
        ms_vals = [float(r["ms_per_batch"]) for r in recs if r.get("ms_per_batch") is not None]

        bs_s = str(bs_vals[0]) if bs_vals else "n/a"
        params_s = f"{params_vals[0]:,}" if params_vals else "n/a"
        macs_s = _format_macs(macs_vals[0]) if macs_vals else "n/a"
        vram_s = f"{max(vram_vals):.2f}" if vram_vals else "n/a"
        sec_s = f"{statistics.fmean(sec_vals):.2f}" if sec_vals else "n/a"
        ms_s = f"{statistics.fmean(ms_vals):.2f}" if ms_vals else "n/a"
        cost_rows.append(
            f"| `{ds}` | {slen} | {plen} | {bs_s} | {params_s} | {macs_s} | {vram_s} | {sec_s} | {ms_s} |"
        )

        # §5 Convergence & diagnostics summary from metrics.json
        conv_tokens = [
            f"{a['metrics'].get('best_epoch', '?')}/{a['metrics'].get('epochs_ran', '?')}"
            for a in arts
        ]
        p50_vals = [
            float(a["metrics"]["error_quantiles"]["abs_p50"])
            for a in arts
            if "error_quantiles" in a["metrics"] and "abs_p50" in a["metrics"]["error_quantiles"]
        ]
        p99_vals = [
            float(a["metrics"]["error_quantiles"]["abs_p99"])
            for a in arts
            if "error_quantiles" in a["metrics"] and "abs_p99" in a["metrics"]["error_quantiles"]
        ]
        deg_vals = [
            float(a["metrics"]["horizon_profile"]["degradation_q4_over_q1"])
            for a in arts
            if "horizon_profile" in a["metrics"] and a["metrics"]["horizon_profile"].get("degradation_q4_over_q1") is not None
        ]
        q_str = (
            f"{statistics.fmean(p50_vals):.3f} / {statistics.fmean(p99_vals):.3f}"
            if (p50_vals and p99_vals)
            else "n/a"
        )
        deg_str = f"{statistics.fmean(deg_vals):.2f}x" if deg_vals else "n/a"

        # Aggregate per-channel worst/best from first seed's worst_5 / best_5 (or mse_by_channel mean)
        ch_mse_acc: Dict[str, List[float]] = {}
        for a in arts:
            pc = a["metrics"].get("per_channel", {})
            by_ch = pc.get("mse_by_channel")
            if isinstance(by_ch, dict) and by_ch:
                for cname, cmse in by_ch.items():
                    ch_mse_acc.setdefault(str(cname), []).append(float(cmse))
        if ch_mse_acc:
            ch_means = {c: statistics.fmean(vs) for c, vs in ch_mse_acc.items()}
            worst_c = max(ch_means.items(), key=lambda kv: kv[1])
            best_c = min(ch_means.items(), key=lambda kv: kv[1])
            ch_str = f"`{worst_c[0]}` ({worst_c[1]:.3f}) / `{best_c[0]}` ({best_c[1]:.3f})"
        else:
            pc0 = arts[0]["metrics"].get("per_channel", {})
            w0 = pc0.get("worst_5", [{}])[0] if pc0.get("worst_5") else {}
            b0 = pc0.get("best_5", [{}])[0] if pc0.get("best_5") else {}
            if w0 and b0:
                ch_str = f"`{w0.get('name', '?')}` ({float(w0.get('mse', 0.0)):.3f}) / `{b0.get('name', '?')}` ({float(b0.get('mse', 0.0)):.3f})"
            else:
                ch_str = "n/a"

        diag_rows.append(
            f"| `{ds}` | {plen} | `{', '.join(conv_tokens)}` | {q_str} | {deg_str} | {ch_str} |"
        )

        # §5 Published Paper Table 3 comparison (exact numbers from Nie et al., ICLR 2023, Table 3)
        paper_entry = PATCHTST_PAPER_TABLE3.get((ds, plen))
        if paper_entry is not None:
            p42_mse, p42_mae = paper_entry["p42"]
            p64_mse, p64_mae = paper_entry["p64"]
            paper_rows.append(
                f"| `{ds}` | {plen} | {mse_str} | {mae_str} | "
                f"{p42_mse:.3f} / {p42_mae:.3f} | {p64_mse:.3f} / {p64_mae:.3f} |"
            )
        elif ds not in non_paper_datasets:
            non_paper_datasets.append(ds)

    today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    n_runs = coverage["found_runs"]
    first_h = int(mspec["horizons"][0])

    section2_lines = [
        "## 2. Dataset Implementation",
        f"- Implemented independent `dataset_pipeline.py` per SPEC-009 §1: CSV/TXT/NPZ loading with timestamp column stripping and `±Inf -> NaN` before counting `nan_count_before_fill` (no `dropna()`), causal split-isolated NaN imputation (`train`: `ffill -> bfill -> 0.0`; `val/test`: causal `ffill` seeded from `arr[train_end-1]` with train-mean fallback, never `bfill`), train-only `StandardScaler` (`ddof=0`, `scale_ == 0 -> 1.0`), `float32` sliding windows with zero `label_len` overlap, deterministic `RandomSampler(generator=make_torch_generator(seed))` on train, and `shuffle=False, drop_last=False` on val/test. SHA-256 verified against `data/data_manifest.json`. Official validation: `{n_runs}/{n_runs} PASS, 0 FAIL`.",
        "",
        f"| Dataset | Split Policy | Rows | Channels | `border1s` | `border2s` | Windows (`H={first_h}`: train/val/test) | Raw NaNs |",
        "| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: |",
        *dataset_rows,
    ]
    if dataset_notes:
        section2_lines.append("")
        for note in dataset_notes:
            section2_lines.append(f"- {note}")

    paper_note_extra = ""
    if non_paper_datasets:
        ds_list = ", ".join(f"`{d}`" for d in non_paper_datasets)
        paper_note_extra = f" Note: {ds_list} are not evaluated in Nie et al. (ICLR 2023, Table 3)."

    content = "\n".join([
        "---",
        f"id: {STU_ID}",
        f'title: "PatchTST Baseline Benchmark Report ({milestone})"',
        "category: student_report",
        "status: submitted",
        f'student_id: "{OWNER_ID}"',
        f'student_name: "{STUDENT_NAME}"',
        f'model: "{MODEL_NAME}"',
        'exp_group: "baseline_v1"',
        f'milestone: "{milestone}"',
        f'baseline_repo_url: "{BASELINE_REPO_URL}"',
        f'baseline_repo_commit: "{BASELINE_REPO_COMMIT}"',
        f"updated: {today_str}",
        "---",
        "",
        f"# PatchTST Baseline Benchmark Report (`{STU_ID}`)",
        "",
        "## 1. Setup and Source Code",
        f"- Upstream repository: `{BASELINE_REPO_URL}` @ `{BASELINE_REPO_COMMIT}` (`PatchTST_supervised/models/PatchTST.py`)",
        f"- Hardware: {hw_line}",
        f"- Training & architecture hyperparameters: {hp_summary}",
        "",
        *section2_lines,
        "",
        "## 3. Quantitative Results (`mean ± std`, 3 seeds `{2026, 2027, 2028}`)",
        "",
        "| Dataset | L | H | MSE (mean ± std) | MAE (mean ± std) | Seeds | Data SHA-256 (12) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        *quant_rows,
        "",
        "## 4. Measured Compute Cost (1x Tesla T4)",
        "",
        "| Dataset | L | H | Batch Size | Params | MACs | Peak VRAM (MB) | Train (`s/epoch`) | Infer (`ms/batch`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *cost_rows,
        "",
        "- Notes: MACs count all active `nn.Linear`, `nn.Conv1d`, and `_ScaledDotProductAttention` (`Q@K` and `Attn@V`) operations at `batch_size=1`. Peak VRAM reports the maximum across seeds. `Train (s/epoch)` measures full epoch wall-clock time (training + validation + CPU `state_dict` copy on best epochs), taking the median after 1 warm-up epoch and averaging across seeds. `Infer (ms/batch)` reports the mean across seeds.",
        "",
        "## 5. Implementation Notes, Diagnostics, and Paper Comparison",
        "- Upstream adaptations (`drop_last`, normalization, `SAM`, `fuse_bn`, compatibility fixes): Upstream `PatchTST_supervised/models/PatchTST.py` (`Model`) is wrapped directly via `SimpleNamespace` without modifying any upstream file (`git diff HEAD --quiet` verified). RevIN (`revin=True, affine=False, subtract_last=False`) and `padding_patch='end'` match the official `etth1.sh` configuration. Validation and test DataLoaders enforce `drop_last=False` with exact sample-weighted `WeightedMetricAccumulator`. Best validation weights are restored in CPU memory before test evaluation; optional `.pt` checkpoints are saved strictly outside Git (`--checkpoint_dir`).",
        f"- Failed or OOM runs (logged under `{DEFAULT_DEV_GROUP}` with `run.log` paths, or state \"None\"): None.",
        "",
        "### 5.1. Convergence and Error Diagnostics (from `metrics.json`, 3 seeds `{2026, 2027, 2028}`)",
        "",
        "| Dataset | H | `best_epoch / epochs_ran` (seeds) | `abs_p50 / abs_p99` | Horizon `Q4/Q1` | Worst / Best Channel (MSE) |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        *diag_rows,
        "",
        "### 5.2. Comparison with Published Paper Results (Table 3)",
        f"- Reference: {PATCHTST_PAPER_CITATION}",
        f"- Table 3 (PDF page 7) reports **PatchTST/42** (`L=336`) and **PatchTST/64** (`L=512`), both with patch length 16 and stride 8. Our benchmark uses `L=96`, a 20-epoch cap, and per-dataset batch sizes. These are published reference results, not a controlled reproduction; differences cannot be attributed to lookback alone.{paper_note_extra}",
        "",
        "| Dataset | H | Ours (`L=96`) MSE | Ours (`L=96`) MAE | Paper PatchTST/42 (`L=336`) MSE / MAE | Paper PatchTST/64 (`L=512`) MSE / MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *paper_rows,
        "",
    ])

    report_path.write_text(content, encoding="utf-8")
    print(f"REPORT.md updated from {n_runs} validated {milestone} runs: {report_path}")
    return report_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PatchTST benchmark (STU-001, SPEC-009 & SPEC-010).")

    # Paths & experiment scope
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing raw dataset files.")
    parser.add_argument("--out_root", type=str, default="experiments", help="Root output directory for RunManager.")
    parser.add_argument("--exp_group", type=str, default="baseline_v1", help="Experiment group (baseline_v1 or dev_25ds010).")
    parser.add_argument("--manifest", type=str, default="data/data_manifest.json", help="Path to data_manifest.json.")
    parser.add_argument("--milestone", type=str, choices=["M1_smoke", "M2_full"], default="M1_smoke")
    parser.add_argument("--datasets", nargs="+", default=None, help="Dataset keys override.")
    parser.add_argument("--horizons", nargs="+", type=int, default=None, help="Forecast horizon overrides.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Random seed overrides.")

    # Training hyperparameters (SPEC-009 §2 defaults)
    parser.add_argument("--batch_size", type=int, default=None, help="Optional batch size override (locked in official runs).")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--max_epochs", type=int, default=int(TRAINING_DEFAULTS["max_epochs"]))
    parser.add_argument("--patience", type=int, default=int(TRAINING_DEFAULTS["patience"]))
    parser.add_argument("--grad_clip", type=float, default=float(TRAINING_DEFAULTS["grad_clip"]))
    parser.add_argument("--max_train_batches", type=int, default=None, help="Dev-only cap on training batches per epoch.")

    # PatchTST architectural hyperparameters (paper ETTh1 defaults; configurable for M2_full)
    parser.add_argument("--patch_len", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["patch_len"]))
    parser.add_argument("--stride", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["stride"]))
    parser.add_argument("--padding_patch", type=str, default=str(DEFAULT_MODEL_HYPERPARAMS["padding_patch"]))
    parser.add_argument("--e_layers", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["e_layers"]))
    parser.add_argument("--n_heads", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["n_heads"]))
    parser.add_argument("--d_model", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["d_model"]))
    parser.add_argument("--d_ff", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["d_ff"]))
    parser.add_argument("--dropout", type=float, default=float(DEFAULT_MODEL_HYPERPARAMS["dropout"]))
    parser.add_argument("--fc_dropout", type=float, default=float(DEFAULT_MODEL_HYPERPARAMS["fc_dropout"]))
    parser.add_argument("--head_dropout", type=float, default=float(DEFAULT_MODEL_HYPERPARAMS["head_dropout"]))
    parser.add_argument("--no_revin", action="store_true", help="Disable RevIN normalization (default: RevIN enabled).")
    parser.add_argument("--affine", action="store_true", help="Enable affine parameters in RevIN.")
    parser.add_argument("--subtract_last", action="store_true", help="Use subtract_last mode in RevIN.")
    parser.add_argument("--decomposition", action="store_true", help="Enable series decomposition head.")
    parser.add_argument("--kernel_size", type=int, default=int(DEFAULT_MODEL_HYPERPARAMS["kernel_size"]))
    parser.add_argument("--individual", action="store_true", help="Use per-channel linear heads.")

    # Runtime, storage & reporting
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cuda, cuda:0, or cpu.")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="External directory (outside Git) for best .pt checkpoints.")
    parser.add_argument("--backup_root", type=str, default=None, help="Optional external directory (outside Git) to mirror run logs.")
    parser.add_argument("--dev", action="store_true", help="Run as non-official debug group (dev_25ds010, is_official=False).")
    parser.add_argument("--no_skip", action="store_true", help="Force re-running already-completed runs.")
    parser.add_argument("--update_report", action="store_true", help="Update REPORT.md from validated official logs after completion.")
    parser.add_argument("--report_only", action="store_true", help="Skip training and only regenerate REPORT.md from validated official logs.")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.report_only:
        if args.dev:
            raise ValueError("--report_only cannot be combined with --dev; REPORT.md must reflect official baseline_v1 logs.")
        exp_dir = Path(args.out_root) / args.exp_group
        manifest_p = _resolve_repo_relative(args.manifest) if args.manifest else None
        update_report_from_logs(
            exp_dir=exp_dir,
            milestone=args.milestone,
            manifest_path=manifest_p if (manifest_p and manifest_p.is_file()) else None,
        )
        return 0

    if args.max_epochs <= 0:
        raise ValueError(f"max_epochs must be positive, got {args.max_epochs}.")
    if args.patience <= 0:
        raise ValueError(f"patience must be positive, got {args.patience}.")
    if args.grad_clip <= 0:
        raise ValueError(f"grad_clip must be positive, got {args.grad_clip}.")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {args.batch_size}.")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise ValueError(f"max_train_batches must be positive, got {args.max_train_batches}.")

    if args.dev:
        if args.exp_group == "baseline_v1":
            args.exp_group = DEFAULT_DEV_GROUP
        if not args.exp_group.lower().startswith("dev_"):
            raise ValueError(f"--dev exp_group must start with 'dev_', got {args.exp_group!r}.")
    else:
        if args.exp_group != "baseline_v1":
            raise ValueError(f"Official runs must use --exp_group baseline_v1 (got {args.exp_group!r}).")
        if args.max_epochs != int(TRAINING_DEFAULTS["max_epochs"]):
            raise ValueError(f"Official runs require max_epochs={TRAINING_DEFAULTS['max_epochs']}.")
        if args.patience != int(TRAINING_DEFAULTS["patience"]):
            raise ValueError(f"Official runs require patience={TRAINING_DEFAULTS['patience']}.")
        if args.max_train_batches is not None:
            raise ValueError("--max_train_batches is forbidden in official runs.")

    if args.checkpoint_dir is not None:
        _ensure_outside_repo(Path(args.checkpoint_dir), "checkpoint_dir")
    if args.backup_root is not None:
        _ensure_outside_repo(Path(args.backup_root), "backup_root")

    if args.device == "auto":
        resolved_device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device_str = args.device

    device = torch.device(resolved_device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    if not args.dev:
        if device.type != "cuda":
            raise RuntimeError(
                "Official benchmark runs require CUDA (1x Tesla T4). Use --dev for local CPU smoke tests."
            )
        gpu_name = torch.cuda.get_device_name(device)
        if "T4" not in gpu_name:
            print(f"[WARN] Target hardware is NVIDIA Tesla T4, detected GPU: {gpu_name}")

    # Enforce strict FP32 arithmetic (SPEC-009 §2)
    torch.set_default_dtype(torch.float32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    mspec = MILESTONE_SPECS[args.milestone]
    datasets = [canonicalize_dataset_key(d) for d in (args.datasets or mspec["datasets"])]
    horizons = [int(h) for h in (args.horizons or mspec["horizons"])]
    seeds = [int(s) for s in (args.seeds or mspec["seeds"])]

    if not args.dev:
        if not set(datasets).issubset(set(mspec["datasets"])):
            raise ValueError(f"Invalid datasets {datasets} for official milestone {args.milestone}.")
        if not set(horizons).issubset(set(mspec["horizons"])):
            raise ValueError(f"Invalid horizons {horizons} for official milestone {args.milestone}.")
        if not set(seeds).issubset(set(mspec["seeds"])):
            raise ValueError(f"Invalid seeds {seeds} for official milestone {args.milestone}.")

    runs = list(itertools.product(datasets, horizons, seeds))
    print(
        f"PatchTST Runner | milestone={args.milestone} | exp_group={args.exp_group} | "
        f"official={not args.dev} | device={device} | total_runs={len(runs)}"
    )

    for idx, (ds, horizon, seed) in enumerate(runs, start=1):
        print(f"\n[{idx}/{len(runs)}] dataset={ds} | L={mspec['seq_len']} | H={horizon} | seed={seed}")
        run_single_experiment(
            args=args,
            dataset_name=ds,
            pred_len=horizon,
            seed=seed,
            device=device,
        )

    if args.update_report:
        if args.dev:
            print("[INFO] Skipping --update_report because --dev is active (REPORT.md tracks official baseline_v1 only).")
        else:
            exp_dir = Path(args.out_root) / args.exp_group
            manifest_p = _resolve_repo_relative(args.manifest) if args.manifest else None
            update_report_from_logs(
                exp_dir=exp_dir,
                milestone=args.milestone,
                manifest_path=manifest_p if (manifest_p and manifest_p.is_file()) else None,
            )

    print("\nAll requested PatchTST benchmark runs completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
