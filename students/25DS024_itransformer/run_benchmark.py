#!/usr/bin/env python3
"""Official/dev benchmark runner for iTransformer (STU-002)."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
STUDENT_DIR = Path(__file__).resolve().parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiment import RunConfig, RunManager
from src.experiment import schema
from src.utils.metrics import WeightedMetricAccumulator


MODEL_NAME = "itransformer"
OWNER = "25DS024"

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
SCHEDULER = "none"

UPSTREAM_URL = "https://github.com/thuml/iTransformer"
EXPECTED_COMMIT = "c2426e68ca13f74aaec08045c5c724d8ad328124"


def load_student_modules():
    dataset_module = importlib.import_module(
        "students.25DS024_itransformer.dataset_pipeline"
    )
    model_module = importlib.import_module(
        "students.25DS024_itransformer.model_adapter"
    )
    return dataset_module, model_module


def get_baseline_info() -> tuple[str, str]:
    item = schema.PINNED_BASELINE_REPOS[MODEL_NAME]
    raw_url = str(item["repo_url"]).strip()

    # Support both Markdown links and plain URLs.
    if raw_url.startswith("[") and "](" in raw_url and raw_url.endswith(")"):
        resolved_url = raw_url.split("](", 1)[1][:-1].strip()
    else:
        resolved_url = raw_url

    resolved_url = resolved_url.rstrip("/")
    commit = str(item["commit"]).strip().lower()

    if resolved_url != UPSTREAM_URL:
        raise RuntimeError(
            f"Unexpected baseline URL: {resolved_url!r}; "
            f"expected {UPSTREAM_URL!r}"
        )

    if commit != EXPECTED_COMMIT:
        raise RuntimeError(
            f"Unexpected baseline commit: {commit}; "
            f"expected {EXPECTED_COMMIT}"
        )

    return resolved_url, commit

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the STU-002 iTransformer benchmark."
    )

    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_root", default=str(REPO_ROOT / "experiments"))
    parser.add_argument("--manifest", default=None)

    parser.add_argument(
        "--milestone",
        choices=("M1_smoke", "M2_full"),
        default="M1_smoke",
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)

    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run a non-official debug experiment under dev_25ds024.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device, e.g. cuda or cpu. Official runs require Tesla T4.",
    )
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)

    return parser.parse_args()


def select_values(args):
    milestone = schema.MILESTONE_SPECS[args.milestone]

    expected_datasets = tuple(milestone["datasets"])
    expected_horizons = tuple(milestone["horizons"])
    expected_seeds = tuple(milestone["seeds"])

    datasets = tuple(args.datasets) if args.datasets is not None else expected_datasets
    horizons = tuple(args.horizons) if args.horizons is not None else expected_horizons
    seeds = tuple(args.seeds) if args.seeds is not None else expected_seeds

    if not datasets or not horizons or not seeds:
        raise ValueError("Datasets, horizons, and seeds cannot be empty.")

    if len(set(datasets)) != len(datasets):
        raise ValueError("Duplicate datasets are not allowed.")
    if len(set(horizons)) != len(horizons):
        raise ValueError("Duplicate horizons are not allowed.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds are not allowed.")

    invalid_datasets = set(datasets) - set(expected_datasets)
    invalid_horizons = set(horizons) - set(expected_horizons)
    invalid_seeds = set(seeds) - set(expected_seeds)

    if invalid_datasets:
        raise ValueError(f"Datasets outside milestone: {sorted(invalid_datasets)}")
    if invalid_horizons:
        raise ValueError(f"Horizons outside milestone: {sorted(invalid_horizons)}")

    if not args.dev:
        if set(datasets) != set(expected_datasets):
            raise ValueError(
                "Official runs must include every dataset in the milestone."
            )
        if set(horizons) != set(expected_horizons):
            raise ValueError(
                "Official runs must include every horizon in the milestone."
            )
        if set(seeds) != set(expected_seeds):
            raise ValueError(
                "Official runs must include every seed in the milestone."
            )

    return int(milestone["seq_len"]), datasets, horizons, seeds

def resolve_device(args) -> torch.device:
    if args.device is None:
        requested = "cpu" if args.dev else "cuda"
    else:
        requested = args.device

    device = torch.device(requested)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. "
                "Use --dev --device cpu for CPU debugging."
            )

    if not args.dev:
        if device.type != "cuda":
            raise RuntimeError(
                "Official benchmark runs must use a CUDA Tesla T4."
            )

        device_name = torch.cuda.get_device_name(device)
        if "T4" not in device_name.upper():
            raise RuntimeError(
                f"Official hardware must be Tesla T4; detected: {device_name}"
            )

    return device


def make_hyperparams(
    model_hparams: dict[str, Any],
    batch_size: int,
    max_epochs: int,
    patience: int,
) -> dict[str, Any]:
    return {
        "optimizer": "adamw",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": SCHEDULER,
        "loss": "mse",
        "precision": "fp32",
        "max_epochs": max_epochs,
        "patience": patience,
        "grad_clip": float(schema.TRAINING_DEFAULTS["grad_clip"]),
        "batch_size": batch_size,
        "num_workers": int(schema.TRAINING_DEFAULTS["num_workers"]),
        "best_selection": "min_val_mse_sample_weighted",
        "restore_best_in_memory": True,
        "model": dict(model_hparams),
    }


def check_existing_completed_run(manager: RunManager, expected_hparams: dict):
    """Do not silently skip a completed run produced with different settings."""

    if not manager.is_completed():
        return

    saved = json.loads(manager.config_path.read_text(encoding="utf-8"))

    checks = {
        "hyperparams": expected_hparams,
        "baseline_repo_url": UPSTREAM_URL,
        "baseline_repo_commit": EXPECTED_COMMIT,
        "is_official": manager.config.is_official,
        "owner": OWNER,
    }

    for key, expected in checks.items():
        if saved.get(key) != expected:
            raise RuntimeError(
                f"Completed run {manager.run_id} has different {key}. "
                "Refusing to skip or overwrite it."
            )


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    grad_clip: float,
):
    model.train()

    total_loss = 0.0
    total_elements = 0
    grad_norms = []

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)

        pred = model(x)
        loss = nn.functional.mse_loss(pred, y, reduction="mean")

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss detected.")

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip,
            error_if_nonfinite=True,
        )

        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                "Non-finite gradient norm detected."
            )

        grad_norms.append(float(grad_norm.detach().cpu()))

        optimizer.step()

        count = y.numel()
        total_loss += float(loss.detach().cpu()) * count
        total_elements += count

    if total_elements == 0:
        raise RuntimeError("Training loader produced no batches.")

    return (
        total_loss / total_elements,
        statistics.mean(grad_norms) if grad_norms else None,
    )


@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()

    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    total_elements = 0

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.float32)

        pred = model(x)

        if not torch.isfinite(pred).all():
            raise FloatingPointError("Non-finite validation predictions.")

        squared_error_sum += float((pred - y).square().sum().cpu())
        absolute_error_sum += float((pred - y).abs().sum().cpu())
        total_elements += y.numel()

    if total_elements == 0:
        raise RuntimeError("Validation loader produced no batches.")

    return (
        squared_error_sum / total_elements,
        absolute_error_sum / total_elements,
    )


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    manager,
    device,
    max_epochs,
    patience,
    grad_clip,
):
    best_val_mse = math.inf
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0
    epoch_times = []

    for epoch in range(1, max_epochs + 1):
        synchronize(device)
        epoch_start = time.perf_counter()

        train_loss, grad_norm = train_one_epoch(
            model, train_loader, optimizer, device, grad_clip
        )
        val_mse, val_mae = validate_one_epoch(model, val_loader, device)

        synchronize(device)
        epoch_time = time.perf_counter() - epoch_start
        epoch_times.append(epoch_time)

        is_best = val_mse < best_val_mse

        if is_best:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy({
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            })
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        gpu_mem_mb = None
        if device.type == "cuda":
            gpu_mem_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            )

        manager.log_epoch(
            epoch=epoch,
            train_loss=train_loss,
            val_mse=val_mse,
            val_mae=val_mae,
            lr=optimizer.param_groups[0]["lr"],
            epoch_time_s=epoch_time,
            is_best=is_best,
            grad_norm=grad_norm,
            gpu_mem_mb=gpu_mem_mb,
            extra={"scheduler": SCHEDULER},
        )

        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"train_mse={train_loss:.6f} | "
            f"val_mse={val_mse:.6f} | "
            f"val_mae={val_mae:.6f} | "
            f"best={is_best} | time={epoch_time:.2f}s"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid best model.")

    # Restore the best validation weights in memory; no checkpoint file.
    model.load_state_dict(best_state)
    del best_state

    measured_times = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    sec_per_epoch = (
        statistics.median(measured_times) if measured_times else None
    )

    peak_vram_mb = None
    if device.type == "cuda":
        synchronize(device)
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )

    return best_epoch, best_val_mse, sec_per_epoch, peak_vram_mb, len(epoch_times)


@torch.no_grad()
def evaluate_test(model, loader, device, channel_names, seed):
    model.eval()

    accumulator = WeightedMetricAccumulator(
        collect_quantiles=True,
        channel_names=channel_names,
        quantile_seed=seed,
    )

    batch_latencies = []

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.float32)

        synchronize(device)
        start = time.perf_counter()
        pred = model(x)
        synchronize(device)

        batch_latencies.append(time.perf_counter() - start)

        accumulator.update(
            pred.detach().cpu(),
            y.detach().cpu(),
        )

    metrics = accumulator.compute()

    expected_samples = len(loader.dataset)
    if metrics["n_samples"] != expected_samples:
        raise RuntimeError(
            f"Test sample mismatch: got {metrics['n_samples']}, "
            f"expected {expected_samples}."
        )

    ms_per_batch = (
        statistics.median(batch_latencies) * 1000.0
        if batch_latencies else None
    )

    return metrics, ms_per_batch


def run_single_experiment(
    args,
    dataset_name,
    pred_len,
    seed,
    seq_len,
    device,
    dataset_module,
    model_module,
    data_dir,
    manifest_path,
    out_root,
):
    training = schema.TRAINING_DEFAULTS
    batch_size = int(training["batch_size_by_dataset"][dataset_name])

    max_epochs = (
        args.max_epochs if args.max_epochs is not None
        else int(training["max_epochs"])
    )
    patience = (
        args.patience if args.patience is not None
        else int(training["patience"])
    )

    if max_epochs <= 0 or patience <= 0:
        raise ValueError("max_epochs and patience must be positive.")

    model_hparams = dict(model_module.DEFAULT_MODEL_HYPERPARAMS)
    hyperparams = make_hyperparams(
        model_hparams, batch_size, max_epochs, patience
    )

    baseline_url, baseline_commit = get_baseline_info()

    exp_group = "dev_25ds024" if args.dev else "baseline_v1"

    config = RunConfig(
        exp_group=exp_group,
        dataset=dataset_name,
        model=MODEL_NAME,
        seq_len=seq_len,
        pred_len=pred_len,
        seed=seed,
        owner=OWNER,
        is_official=not args.dev,
        save_checkpoint=False,
        baseline_repo_url=baseline_url,
        baseline_repo_commit=baseline_commit,
        hyperparams=hyperparams,
        tags=[args.milestone],
        notes="STU-002 iTransformer benchmark.",
    )

    manager = RunManager(
        config=config,
        out_root=out_root,
        skip_if_completed=True,
        console_log=True,
        auto_seed=True,
        device=str(device),
    )

    check_existing_completed_run(manager, hyperparams)

    with manager as run:
        if run.skipped:
            print(f"SKIP completed run: {run.run_id}")
            return

        train_loader, val_loader, test_loader, provenance = (
            dataset_module.build_student_dataloaders(
                data_dir=data_dir,
                dataset_name=dataset_name,
                seq_len=seq_len,
                pred_len=pred_len,
                batch_size=batch_size,
                seed=seed,
                manifest_path=manifest_path,
            )
        )

        if not args.dev and provenance.get("manifest_verified") is not True:
            raise RuntimeError(
                "Official run requires successful dataset manifest verification."
            )

        run.record_data_provenance(provenance)

        model = model_module.build_student_model(
            seq_len=seq_len,
            pred_len=pred_len,
            c_in=int(provenance["c_in"]),
            hyperparams=model_hparams,
        )
        model = model.to(device=device, dtype=torch.float32)

        params = sum(parameter.numel() for parameter in model.parameters())

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        (
            best_epoch,
            best_val_mse,
            sec_per_epoch,
            peak_vram_mb,
            epochs_ran,
        ) = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            manager=run,
            device=device,
            max_epochs=max_epochs,
            patience=patience,
            grad_clip=float(training["grad_clip"]),
        )

        test_metrics, ms_per_batch = evaluate_test(
            model=model,
            loader=test_loader,
            device=device,
            channel_names=provenance["columns"],
            seed=seed,
        )

        efficiency = {
            "params": int(params),
            # THOP did not count several attention/embedding modules.
            # Do not report its incomplete MAC estimate as an official value.
            "macs": None,
            "peak_vram_mb": peak_vram_mb,
            "sec_per_epoch": sec_per_epoch,
            "ms_per_batch": ms_per_batch,
        }

        extra = {
            "milestone": args.milestone,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda" else "CPU"
            ),
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": SCHEDULER,
            "epochs_ran": epochs_ran,
            "macs_status": (
                "not_reported_incomplete_thop_coverage"
            ),
        }

        run.finish(
            test_metrics=test_metrics,
            best_epoch=best_epoch,
            best_val_mse=best_val_mse,
            efficiency=efficiency,
            extra=extra,
        )

        print(
            f"COMPLETED {run.run_id} | "
            f"test_mse={test_metrics['mse']:.6f} | "
            f"test_mae={test_metrics['mae']:.6f}"
        )


def main() -> int:
    args = parse_args()

    if not args.dev:
        if args.max_epochs is not None and args.max_epochs != 20:
            raise ValueError("Official runs must use max_epochs=20.")
        if args.patience is not None and args.patience != 5:
            raise ValueError("Official runs must use patience=5.")

    seq_len, datasets, horizons, seeds = select_values(args)
    device = resolve_device(args)

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
    else:
        manifest_path = data_dir / "data_manifest.json"

    if not manifest_path.is_file():
        if not args.dev:
            raise FileNotFoundError(
                "Official runs require data_manifest.json. "
                f"Expected: {manifest_path}"
            )
        manifest_path = None

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    dataset_module, model_module = load_student_modules()

    print("===== BENCHMARK PLAN =====")
    print(f"Milestone : {args.milestone}")
    print(f"Mode      : {'DEV' if args.dev else 'OFFICIAL'}")
    print(f"Device    : {device}")
    print(f"Seq len   : {seq_len}")
    print(f"Datasets  : {datasets}")
    print(f"Horizons  : {horizons}")
    print(f"Seeds     : {seeds}")
    print(f"Output    : {out_root}")
    print(f"Manifest  : {manifest_path}")

    for dataset_name in datasets:
        for pred_len in horizons:
            for seed in seeds:
                print(
                    f"\n--- {dataset_name} | H={pred_len} | seed={seed} ---"
                )
                run_single_experiment(
                    args=args,
                    dataset_name=dataset_name,
                    pred_len=pred_len,
                    seed=seed,
                    seq_len=seq_len,
                    device=device,
                    dataset_module=dataset_module,
                    model_module=model_module,
                    data_dir=data_dir,
                    manifest_path=manifest_path,
                    out_root=out_root,
                )

    print("\nAll requested runs finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
