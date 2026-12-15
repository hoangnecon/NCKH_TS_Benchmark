#!/usr/bin/env python3
"""
Training / evaluation entry point for SAMformer on the K25 baseline benchmark (STU-004).

Protocol (SPEC-009 section 2): MSELoss on z-scored targets, FP32, AdamW base optimizer wrapped by the
upstream two-step SAM, max 20 epochs, early stopping patience 5 on sample-weighted val_mse,
grad_clip 1.0, locked per-dataset batch size, best weights restored from CPU RAM before testing.
Every run is logged through RunConfig + RunManager and diagnosed with WeightedMetricAccumulator.

Examples (from the repository root):
  python students/25DS013_samformer/run_benchmark.py --milestone M1_smoke
  python students/25DS013_samformer/run_benchmark.py --milestone M2_full
  python students/25DS013_samformer/run_benchmark.py --dev --datasets etth1 --horizons 96 --seeds 2026 --max_epochs 1
"""

from __future__ import annotations

import argparse
import copy
import math
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_adapter  # noqa: E402
from dataset_pipeline import build_student_dataloaders  # noqa: E402
from model_adapter import build_sam_optimizer, build_student_model  # noqa: E402
from src.experiment import RunConfig, RunManager  # noqa: E402
from src.utils.metrics import WeightedMetricAccumulator  # noqa: E402

MODEL = "samformer"
STUDENT_ID = "25DS013"
OWNER = "25DS013"
SEQ_LEN = 96
MAX_EPOCHS = 20
PATIENCE = 5
GRAD_CLIP = 1.0
SEEDS_OFFICIAL = (2026, 2027, 2028)

BATCH_SIZE_BY_DATASET: Dict[str, int] = {
    "etth1": 64,
    "etth2": 64,
    "ettm1": 64,
    "ettm2": 64,
    "weather": 64,
    "metropt3": 64,
    "solar": 32,
    "electricity": 16,
}

MILESTONES: Dict[str, Dict[str, Tuple]] = {
    "M1_smoke": {"datasets": ("etth1",), "horizons": (96, 336)},
    "M2_full": {
        "datasets": ("etth1", "etth2", "ettm1", "ettm2", "weather", "electricity", "metropt3", "solar"),
        "horizons": (96, 336, 720),
    },
}

# Upstream defaults (samformer_pytorch/run_demo.py): lr 1e-3, weight decay 1e-5, rho 0.5, RevIN on, hid_dim 16.
MODEL_HPARAMS: Dict[str, Any] = {
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "rho": 0.5,
    "sam_adaptive": False,
    "hid_dim": 16,
    "use_revin": True,
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _make_hyperparams(dataset: str, max_epochs: int) -> Dict[str, Any]:
    hp: Dict[str, Any] = {
        "batch_size": BATCH_SIZE_BY_DATASET[dataset],
        "optimizer": "AdamW+SAM",
        "base_optimizer": "AdamW",
        "scheduler": "none",
        "loss": "mse",
        "precision": "fp32",
        "max_epochs": int(max_epochs),
        "patience": PATIENCE,
        "grad_clip": GRAD_CLIP,
        "revin": MODEL_HPARAMS["use_revin"],
        "architecture": "channel-wise attention (1 layer) + linear forecaster",
    }
    hp.update(MODEL_HPARAMS)
    return hp


@torch.no_grad()
def _evaluate(model: nn.Module, loader, device: torch.device) -> Tuple[float, float]:
    """Exact sample-weighted (element-weighted) MSE/MAE, robust to a smaller last batch."""
    model.eval()
    sum_sq = 0.0
    sum_abs = 0.0
    n_el = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        diff = (pred - yb).double()
        sum_sq += float((diff * diff).sum().item())
        sum_abs += float(diff.abs().sum().item())
        n_el += diff.numel()
    return sum_sq / n_el, sum_abs / n_el


def _count_macs(model: nn.Module, seq_len: int, c_in: int, device: torch.device) -> Optional[int]:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        model.eval()
        x = torch.randn(1, seq_len, c_in, device=device)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x)
        return int(counter.get_total_flops() // 2)
    except Exception:
        return None


def run_one(
    dataset: str,
    pred_len: int,
    seed: int,
    *,
    dev: bool,
    milestone: str,
    data_dir: Path,
    manifest_path: Optional[Path],
    max_epochs: int,
    ckpt_dir: Optional[Path],
    device: torch.device,
) -> str:
    exp_group = f"dev_{STUDENT_ID.lower()}" if dev else "baseline_v1"
    hyperparams = _make_hyperparams(dataset, max_epochs)
    cfg = RunConfig(
        exp_group=exp_group,
        dataset=dataset,
        model=MODEL,
        seq_len=SEQ_LEN,
        pred_len=int(pred_len),
        seed=int(seed),
        owner=OWNER,
        is_official=not dev,
        save_checkpoint=False,
        baseline_repo_url=model_adapter.PINNED_REPO_URL,
        baseline_repo_commit=model_adapter.PINNED_COMMIT,
        hyperparams=hyperparams,
        tags=[milestone] if not dev else ["dev"],
        notes="SAMformer (upstream 2-step SAM wrapper, AdamW base) on 1x Tesla T4",
    )
    out_root = _REPO_ROOT / "experiments"

    with RunManager(cfg, out_root=out_root, skip_if_completed=True, console_log=True, device=device.type) as run:
        if run.skipped:
            print(f"[SKIP] {run.run_id} already completed.")
            return "skipped"
        log = run.logger
        assert log is not None

        train_loader, val_loader, test_loader, info = build_student_dataloaders(
            data_dir=data_dir,
            dataset_name=dataset,
            seq_len=SEQ_LEN,
            pred_len=int(pred_len),
            batch_size=int(hyperparams["batch_size"]),
            seed=int(seed),
            manifest_path=manifest_path,
        )
        run.record_data_provenance(info)

        c_in = int(info["c_in"])
        model = build_student_model(SEQ_LEN, int(pred_len), c_in, hyperparams).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        optimizer = build_sam_optimizer(model.parameters(), hyperparams)
        criterion = nn.MSELoss()
        log.info("MODEL samformer | params=%d | c_in=%d | H=%d | batch_size=%d | device=%s",
                 n_params, c_in, int(pred_len), int(hyperparams["batch_size"]), device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        best_val = math.inf
        best_epoch = 0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        bad_epochs = 0
        epoch_times: List[float] = []
        stopped_early = False

        for epoch in range(1, max_epochs + 1):
            _sync(device)
            t0 = time.perf_counter()
            model.train()
            loss_sum = 0.0
            n_seen = 0
            gn_sum = 0.0
            gn_cnt = 0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                # --- SAM step 1: gradient at w, climb to w + e(w) ---
                loss = criterion(model(xb), yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
                loss.backward()
                gn = nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.first_step(zero_grad=True)

                # --- SAM step 2: gradient at w + e(w), restore w and apply the AdamW update ---
                loss2 = criterion(model(xb), yb)
                loss2.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.second_step(zero_grad=True)

                bsz = int(xb.size(0))
                loss_sum += float(loss.item()) * bsz
                n_seen += bsz
                gn_sum += float(gn)
                gn_cnt += 1

            train_loss = loss_sum / max(n_seen, 1)
            val_mse, val_mae = _evaluate(model, val_loader, device)
            _sync(device)
            epoch_time = time.perf_counter() - t0
            epoch_times.append(epoch_time)

            is_best = val_mse < best_val
            if is_best:
                best_val = val_mse
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                bad_epochs = 0
            else:
                bad_epochs += 1

            run.log_epoch(
                epoch=epoch,
                train_loss=train_loss,
                val_mse=val_mse,
                val_mae=val_mae,
                lr=float(optimizer.param_groups[0]["lr"]),
                epoch_time_s=epoch_time,
                is_best=is_best,
                grad_norm=gn_sum / max(gn_cnt, 1),
                gpu_mem_mb=(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None,
            )
            if bad_epochs >= PATIENCE:
                stopped_early = True
                log.info("EARLY STOP at epoch %d (no val_mse improvement for %d epochs).", epoch, PATIENCE)
                break

        assert best_state is not None
        model.load_state_dict(best_state)  # restore best-val weights from CPU RAM
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"{run.run_id}.pt"
            torch.save(best_state, ckpt_path)
            log.info("Best weights also saved outside Git: %s", ckpt_path)

        # --- test evaluation with the full diagnostic accumulator + inference latency ---
        model.eval()
        acc = WeightedMetricAccumulator(collect_quantiles=True, channel_names=info["columns"])
        latencies: List[float] = []
        with torch.no_grad():
            first_x = next(iter(test_loader))[0].to(device)
            model(first_x)  # warm-up (untimed)
            for xb, yb in test_loader:
                xb = xb.to(device)
                _sync(device)
                t1 = time.perf_counter()
                pred = model(xb)
                _sync(device)
                latencies.append((time.perf_counter() - t1) * 1000.0)
                acc.update(pred.detach().cpu(), yb)
        test_metrics = acc.compute()

        peak_vram = (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None
        steady = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
        efficiency = {
            "params": n_params,
            "macs": _count_macs(model, SEQ_LEN, c_in, device),
            "peak_vram_mb": round(float(peak_vram), 2) if peak_vram is not None else None,
            "sec_per_epoch": round(float(statistics.median(steady)), 4),
            "ms_per_batch": round(float(statistics.mean(latencies)), 4),
        }
        run.finish(
            test_metrics=test_metrics,
            best_epoch=best_epoch,
            best_val_mse=best_val,
            efficiency=efficiency,
            extra={"stopped_early": stopped_early, "milestone": milestone if not dev else "dev"},
        )

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return "completed"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAMformer baseline benchmark (STU-004, 25DS013).")
    p.add_argument("--milestone", choices=sorted(MILESTONES), default="M1_smoke")
    p.add_argument("--dev", action="store_true", help="Exploratory run: exp_group=dev_25ds013, is_official=False.")
    p.add_argument("--datasets", nargs="+", default=None, help="Subset of the milestone datasets (resume after a Colab disconnect).")
    p.add_argument("--horizons", nargs="+", type=int, default=None, help="Subset of the milestone horizons.")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Subset of seeds (official: 2026 2027 2028).")
    p.add_argument("--max_epochs", type=int, default=None, help="Only allowed with --dev (official runs use 20).")
    p.add_argument("--data_dir", type=str, default=str(_REPO_ROOT / "data"))
    p.add_argument("--manifest", type=str, default=str(_REPO_ROOT / "data" / "data_manifest.json"))
    p.add_argument("--ckpt_dir", type=str, default=None, help="Optional folder OUTSIDE Git (e.g. on Google Drive) for best .pt weights.")
    return p.parse_args()


def _subset(requested: Optional[Sequence], allowed: Sequence, what: str) -> List:
    if requested is None:
        return list(allowed)
    bad = [r for r in requested if r not in allowed]
    if bad:
        raise SystemExit(f"Invalid {what} {bad}; allowed: {list(allowed)}")
    return list(requested)


def main() -> int:
    args = _parse_args()
    spec = MILESTONES[args.milestone]

    if args.dev:
        datasets = list(args.datasets) if args.datasets else list(spec["datasets"])
        horizons = list(args.horizons) if args.horizons else list(spec["horizons"])
        seeds = list(args.seeds) if args.seeds else [SEEDS_OFFICIAL[0]]
        max_epochs = int(args.max_epochs) if args.max_epochs else MAX_EPOCHS
        for d in datasets:
            if d not in BATCH_SIZE_BY_DATASET:
                raise SystemExit(f"Unknown dataset {d!r}")
    else:
        if args.max_epochs is not None:
            raise SystemExit("--max_epochs is only allowed together with --dev (official runs use 20 epochs).")
        datasets = _subset(args.datasets, spec["datasets"], "datasets")
        horizons = _subset(args.horizons, spec["horizons"], "horizons")
        seeds = _subset(args.seeds, SEEDS_OFFICIAL, "seeds")
        max_epochs = MAX_EPOCHS

    head = model_adapter.verify_upstream_commit()
    print(f"[OK] baselines/SAMformer @ {head}")

    if not torch.cuda.is_available():
        if not args.dev:
            raise SystemExit("Official runs require the Tesla T4 GPU (torch.cuda.is_available() is False).")
        print("[WARN] CUDA unavailable; dev run on CPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")

    data_dir = Path(args.data_dir)
    manifest = Path(args.manifest) if args.manifest else None
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None

    results: List[Tuple[str, int, int, str]] = []
    failures = 0
    for ds in datasets:
        for h in horizons:
            for sd in seeds:
                tag = f"{ds} H={h} seed={sd}"
                try:
                    status = run_one(
                        ds, h, sd, dev=args.dev, milestone=args.milestone, data_dir=data_dir,
                        manifest_path=manifest, max_epochs=max_epochs, ckpt_dir=ckpt_dir, device=device,
                    )
                except Exception as exc:  # RunManager already wrote metrics.json status=failed
                    failures += 1
                    status = f"FAILED ({type(exc).__name__}: {exc})"
                    traceback.print_exc()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                results.append((ds, h, sd, status))
                print(f"[RESULT] {tag}: {status}")

    print("\n===== SUMMARY =====")
    for ds, h, sd, status in results:
        print(f"{ds:12s} H={h:<4d} seed={sd}: {status}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
