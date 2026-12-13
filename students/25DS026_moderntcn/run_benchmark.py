"""ModernTCN benchmark runner for STU-003.

Implements SPEC-009 and SPEC-010.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from dataset_pipeline import build_student_dataloaders

from model_adapter import (
    build_student_model,
    resolve_model_hyperparams,
    BASELINE_REPO_URL,
    BASELINE_REPO_COMMIT,
)

from src.experiment import (
    RunConfig,
    RunManager,
    TRAINING_DEFAULTS,
    MILESTONE_SPECS,
)

from src.datasets.registry import canonicalize_dataset_key
from src.utils.metrics import WeightedMetricAccumulator

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    grad_clip,
    max_batches=None
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (x, y) in enumerate(loader):

        if max_batches is not None:
            if batch_idx >= max_batches:
                break

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        pred = model(x)

        loss = criterion(pred, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip,
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = x.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("No training samples processed.")

    return total_loss / total_samples

def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    channel_names,
    collect_quantiles=False,
    quantile_seed=2026
):

    model.eval()

    accumulator = WeightedMetricAccumulator(
        collect_quantiles=collect_quantiles,
        channel_names=channel_names,
        quantile_seed=quantile_seed
    )

    inference_times = []

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        synchronize(device)

        start = time.perf_counter()

        pred = model(x)

        synchronize(device)

        elapsed = time.perf_counter() - start

        inference_times.append(elapsed * 1000)

        accumulator.update(pred, y)

    metrics = accumulator.compute()

    metrics["ms_per_batch"] = (
        statistics.mean(inference_times)
    )

    return metrics

@torch.no_grad()
def count_model_macs(model, seq_len, c_in, device):

    total_macs = 0

    handles = []

    def count_conv(module, inputs, output):

        nonlocal total_macs

        kernel_size = module.kernel_size[0]

        operations = (
            module.in_channels
            // module.groups
            * kernel_size
        )

        total_macs += output.numel() * operations

    def count_linear(module, inputs, output):

        nonlocal total_macs

        total_macs += (
            output.numel()
            * module.in_features
        )

    for module in model.modules():

        if isinstance(module, nn.Conv1d):

            handles.append(
                module.register_forward_hook(count_conv)
            )

        elif isinstance(module, nn.Linear):

            handles.append(
                module.register_forward_hook(count_linear)
            )

    was_training = model.training

    try:

        model.eval()

        dummy = torch.zeros(
            1, seq_len, c_in,
            device=device
        )

        model(dummy)

    finally:

        for handle in handles:
            handle.remove()

        model.train(was_training)

    return int(total_macs)

def save_best_checkpoint(
    best_state,
    config,
    checkpoint_dir
):

    if checkpoint_dir is None:
        return None

    checkpoint_dir = Path(checkpoint_dir).resolve()

    if checkpoint_dir.is_relative_to(REPO_ROOT):
        raise ValueError(
            "Checkpoints must be stored outside the Git repository."
        )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        checkpoint_dir
        / f"{config.run_id}.pt"
    )

    temp_path = checkpoint_path.with_suffix(".pt.tmp")

    torch.save(best_state, temp_path)

    temp_path.replace(checkpoint_path)

    return checkpoint_path

def run_single_experiment(
    args,
    dataset_name,
    pred_len,
    seed
):

    defaults = TRAINING_DEFAULTS

    seq_len = 96

    device = torch.device(args.device)

    is_official = not args.dev

    batch_size = defaults[
        "batch_size_by_dataset"
    ][dataset_name]

    if args.batch_size is not None:

        if is_official and args.batch_size != batch_size:
            raise ValueError(
                "Official batch size cannot be changed."
            )

        batch_size = args.batch_size

    model_hyperparams = resolve_model_hyperparams()

    hyperparams = {
        **model_hyperparams,
        "batch_size": batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "adamw",
        "scheduler": "none",
        "loss": "mse",
        "precision": "fp32",
        "max_epochs": args.max_epochs,
        "patience": defaults["patience"],
        "grad_clip": defaults["grad_clip"],
        "num_workers": 0,
        "max_train_batches": args.max_train_batches,
        "call_structural_reparam": False,
        "macs_method": "active_conv1d_linear_batch1",
    }

    config = RunConfig(
        exp_group=args.exp_group,
        dataset=dataset_name,
        model="moderntcn",
        seq_len=seq_len,
        pred_len=pred_len,
        seed=seed,
        owner="25DS026",
        is_official=is_official,
        save_checkpoint=args.checkpoint_dir is not None,
        baseline_repo_url=BASELINE_REPO_URL,
        baseline_repo_commit=BASELINE_REPO_COMMIT,
        hyperparams=hyperparams
    )

    with RunManager(
        config=config,
        out_root=args.out_root,
        skip_if_completed=True,
        device=str(device)
    ) as run:

        if run.skipped:

            saved_config = json.loads(
                run.config_path.read_text(encoding="utf-8")
            )

            if saved_config["hyperparams"] != hyperparams:
                raise RuntimeError(
                    "Completed run has different hyperparameters."
                )

            if args.checkpoint_dir is not None:

                checkpoint = (
                    Path(args.checkpoint_dir)
                    / f"{config.run_id}.pt"
                )

                if not checkpoint.is_file():
                    raise RuntimeError(
                        f"Completed run missing checkpoint: {checkpoint}"
                    )

            print(f"SKIPPED: {config.run_id}")

        else:

            # 1. Prepare dataset.
            train_loader, val_loader, test_loader, info = (
                build_student_dataloaders(
                    data_dir=args.data_dir,
                    dataset_name=dataset_name,
                    seq_len=seq_len,
                    pred_len=pred_len,
                    batch_size=batch_size,
                    seed=seed,
                    manifest_path=args.manifest
                )
            )

            if is_official and not info["manifest_verified"]:
                raise RuntimeError(
                    "Official run requires verified dataset."
                )

            run.record_data_provenance(info)

            # 2. Reset GPU memory statistics.
            if device.type == "cuda":

                torch.cuda.empty_cache()

                torch.cuda.reset_peak_memory_stats(device)

            # 3. Build ModernTCN.
            model = build_student_model(
                seq_len=seq_len,
                pred_len=pred_len,
                c_in=info["c_in"],
                hyperparams=model_hyperparams
            ).to(device)

            # 4. Model efficiency.
            params = sum(
                p.numel()
                for p in model.parameters()
            )

            macs = count_model_macs(
                model,
                seq_len,
                info["c_in"],
                device
            )

            # 5. Optimizer and loss.
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay
            )

            criterion = nn.MSELoss()

            best_val_mse = float("inf")
            best_epoch = 0
            best_state = None
            patience_counter = 0

            epoch_times = []

            # 6. Training and validation.
            for epoch in range(1, args.max_epochs + 1):

                synchronize(device)

                start_time = time.perf_counter()

                train_loss = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    device=device,
                    grad_clip=defaults["grad_clip"],
                    max_batches=args.max_train_batches
                )

                val_metrics = evaluate(
                    model=model,
                    loader=val_loader,
                    device=device,
                    channel_names=info["columns"],
                    collect_quantiles=False
                )

                val_mse = val_metrics["mse"]
                val_mae = val_metrics["mae"]

                is_best = val_mse < best_val_mse

                # Save best state in CPU memory.
                if is_best:

                    best_val_mse = val_mse
                    best_epoch = epoch

                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value
                        in model.state_dict().items()
                    }

                    patience_counter = 0

                else:

                    patience_counter += 1

                synchronize(device)

                epoch_time = (
                    time.perf_counter() - start_time
                )

                epoch_times.append(epoch_time)

                gpu_mem_mb = None

                if device.type == "cuda":

                    gpu_mem_mb = (
                        torch.cuda.max_memory_allocated(device)
                        / 1024**2
                    )

                run.log_epoch(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_mse=val_mse,
                    val_mae=val_mae,
                    lr=optimizer.param_groups[0]["lr"],
                    epoch_time_s=epoch_time,
                    is_best=is_best,
                    gpu_mem_mb=gpu_mem_mb
                )

                if patience_counter >= defaults["patience"]:

                    run.logger.info(
                        "Early stopping at epoch %d",
                        epoch
                    )

                    break

            # 7. Restore best model.
            if best_state is None:
                raise RuntimeError(
                    "No valid best model was found."
                )

            model.load_state_dict(best_state)

            # 8. Evaluate test dataset.
            test_metrics = evaluate(
                model=model,
                loader=test_loader,
                device=device,
                channel_names=info["columns"],
                collect_quantiles=True,
                quantile_seed=seed
            )

            if test_metrics["n_samples"] != len(test_loader.dataset):
                raise RuntimeError(
                    "Test sample count mismatch."
                )

            # 9. Compute efficiency metrics.
            peak_vram_mb = None

            if device.type == "cuda":

                peak_vram_mb = (
                    torch.cuda.max_memory_allocated(device)
                    / 1024**2
                )

            efficiency = {
                "params": params,
                "macs": macs,
                "peak_vram_mb": peak_vram_mb,
                "sec_per_epoch": (
                    statistics.median(epoch_times[1:])
                    if len(epoch_times) > 1
                    else None
                ),
                "ms_per_batch": test_metrics["ms_per_batch"]
            }

            # 10. Save checkpoint outside Git.
            checkpoint_path = save_best_checkpoint(
                best_state,
                config,
                args.checkpoint_dir
            )

            if checkpoint_path is not None:

                run.logger.info(
                    "Checkpoint saved: %s",
                    checkpoint_path
                )

            # 11. Finalize experiment logs.
            run.finish(
                test_metrics=test_metrics,
                best_epoch=best_epoch,
                best_val_mse=best_val_mse,
                efficiency=efficiency
            )

    # 12. Back up completed experiment logs.
    if args.backup_root is not None:

        destination = (
            Path(args.backup_root)
            / config.exp_group
            / config.dataset
            / config.model
            / config.leaf_dir_name
        )

        shutil.copytree(
            run.run_dir,
            destination,
            dirs_exist_ok=True
        )

        print("Logs backed up:", destination)

def main() -> int:

    parser = argparse.ArgumentParser(
        description="ModernTCN Benchmark - STU-003"
    )

    parser.add_argument(
        "--data_dir",
        required=True
    )

    parser.add_argument(
        "--out_root",
        default="experiments"
    )

    parser.add_argument(
        "--exp_group",
        default="baseline_v1"
    )

    parser.add_argument(
        "--manifest",
        default="data/data_manifest.json"
    )

    parser.add_argument(
        "--milestone",
        choices=["M1_smoke", "M2_full"],
        default="M1_smoke"
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=None
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--device",
        default="cuda"
    )

    parser.add_argument(
        "--checkpoint_dir",
        default=None
    )

    parser.add_argument(
        "--backup_root",
        default=None
    )

    parser.add_argument(
        "--dev",
        action="store_true"
    )

    args = parser.parse_args()

    if args.max_epochs <= 0:
        raise ValueError("max_epochs must be positive.")

    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if args.max_train_batches is not None:
        if args.max_train_batches <= 0:
            raise ValueError("max_train_batches must be positive.")

    if args.dev:

        if args.exp_group == "baseline_v1":
            args.exp_group = "dev_25ds026"

        if not args.exp_group.startswith("dev_"):
            raise ValueError(
                "Debug experiment group must start with dev_."
            )

    else:

        if args.exp_group != "baseline_v1":
            raise ValueError(
                "Official runs must use baseline_v1."
            )

        if args.max_epochs != TRAINING_DEFAULTS["max_epochs"]:
            raise ValueError(
                "Official runs must use max_epochs=20."
            )

        if args.max_train_batches is not None:
            raise ValueError(
                "Cannot limit training batches in official runs."
            )

        if args.device != "cuda":
            raise RuntimeError(
                "Official runs require CUDA."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable."
            )

        if "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError(
                "Official runs require Tesla T4."
            )

        if not Path(args.manifest).is_file():
            raise FileNotFoundError(
                "Official runs require the dataset manifest."
            )

        if args.checkpoint_dir is None:
            raise ValueError(
                "Set a Google Drive checkpoint directory."
            )

        if args.backup_root is None:
            raise ValueError(
                "Set a Google Drive log backup directory."
            )

    if args.checkpoint_dir is not None:

        if Path(args.checkpoint_dir).resolve().is_relative_to(REPO_ROOT):
            raise ValueError(
                "Checkpoint directory must be outside Git."
            )

    if args.backup_root is not None:

        if Path(args.backup_root).resolve().is_relative_to(REPO_ROOT):
            raise ValueError(
                "Backup directory must be outside Git."
            )

    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

    # Explicit FP32 settings.
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    spec = MILESTONE_SPECS[args.milestone]

    datasets = [
        canonicalize_dataset_key(name)
        for name in (
            args.datasets or spec["datasets"]
        )
    ]

    horizons = args.horizons or spec["horizons"]

    seeds = args.seeds or spec["seeds"]

    if not args.dev:

        if not set(datasets).issubset(spec["datasets"]):
            raise ValueError("Invalid milestone datasets.")

        if not set(horizons).issubset(spec["horizons"]):
            raise ValueError("Invalid milestone horizons.")

        if not set(seeds).issubset(spec["seeds"]):
            raise ValueError("Invalid official seeds.")

    runs = list(
        itertools.product(
            datasets,
            horizons,
            seeds
        )
    )

    print("Milestone:", args.milestone)
    print("Experiment group:", args.exp_group)
    print("Official:", not args.dev)
    print("Device:", args.device)
    print("Total runs:", len(runs))

    for index, (dataset, horizon, seed) in enumerate(
        runs, start=1
    ):

        print(
            f"\nRun {index}/{len(runs)} | "
            f"{dataset} | H={horizon} | seed={seed}"
        )

        run_single_experiment(
            args=args,
            dataset_name=dataset,
            pred_len=horizon,
            seed=seed
        )

    print("All requested experiments completed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())