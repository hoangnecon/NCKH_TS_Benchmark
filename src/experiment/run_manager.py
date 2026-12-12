"""
RunManager: Unified experiment lifecycle, logging, and atomic output controller (SPEC-009).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from src.experiment.schema import (
    REQUIRED_RUN_FILES,
    SCHEMA_VERSION,
    RunConfig,
    atomic_write_json,
    resolve_run_dir,
)
from src.utils.logger import close_logger_handlers, setup_logger
from src.utils.seed import set_seed

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_finite_float(name: str, val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Metric '{name}' must be a finite float, got {val!r}.")
    return f


def collect_environment_info(device: Optional[str] = None) -> Dict[str, Any]:
    """Collect git revision (anchored to repo root), Python/PyTorch/CUDA versions, and GPU metadata."""
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0:
            git_commit = proc.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3,
        )
        if st.returncode == 0:
            git_dirty = bool(st.stdout.strip())
    except Exception:
        pass

    cuda_avail = bool(torch.cuda.is_available()) if torch is not None else False
    resolved_device = device or ("cuda" if cuda_avail else "cpu")
    gpu_name: Optional[str] = None
    gpu_mem_mb: Optional[float] = None
    if cuda_avail and torch is not None:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_mem_mb = round(props.total_memory / (1024**2), 1)
        except Exception:
            pass

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__ if torch is not None else None,
        "cuda_available": cuda_avail,
        "cuda_version": getattr(torch.version, "cuda", None) if torch is not None else None,
        "device": resolved_device,
        "gpu_name": gpu_name,
        "gpu_total_mem_mb": gpu_mem_mb,
    }


class RunManager:
    """Context manager enforcing SPEC-009 seeding, directory layout, and atomic 5-file outputs."""

    def __init__(
        self,
        config: RunConfig,
        out_root: str | Path = "experiments",
        skip_if_completed: bool = True,
        console_log: bool = True,
        auto_seed: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.config = config
        self.out_root = Path(out_root)
        self.run_dir: Path = resolve_run_dir(self.out_root, config)
        self.skip_if_completed = bool(skip_if_completed)
        self.console_log = bool(console_log)
        self.auto_seed = bool(auto_seed)
        self.device = device

        self.skipped: bool = False
        self.logger: Optional[logging.Logger] = None
        self._started_at_utc: Optional[str] = None
        self._t0: float = 0.0
        self._epochs_ran: int = 0
        self._finished: bool = False
        self._data_recorded: bool = False

    @property
    def run_id(self) -> str:
        return self.config.run_id

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.json"

    @property
    def provenance_path(self) -> Path:
        return self.run_dir / "data_provenance.json"

    @property
    def history_path(self) -> Path:
        return self.run_dir / "epoch_history.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.json"

    @property
    def log_path(self) -> Path:
        return self.run_dir / "run.log"

    def is_completed(self) -> bool:
        """Return True iff all 5 required files exist non-empty and metrics.json has valid completed status."""
        for fname in REQUIRED_RUN_FILES:
            fp = self.run_dir / fname
            if not fp.is_file() or fp.stat().st_size == 0:
                return False
        try:
            m = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if not isinstance(m, dict):
                return False
            return (
                m.get("status") == "completed"
                and m.get("run_id") == self.run_id
                and all(
                    m.get(k) is not None and math.isfinite(float(m[k]))
                    for k in ("test_mse", "test_mae", "test_rmse")
                )
            )
        except Exception:
            return False

    def __enter__(self) -> "RunManager":
        if self.skip_if_completed and self.is_completed():
            self.skipped = True
            return self

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._started_at_utc = _utc_now_iso()
        self._t0 = time.perf_counter()

        # Clear stale per-run artifacts on rerun of an incomplete/failed run
        for stale in (self.history_path, self.provenance_path):
            if stale.exists():
                stale.unlink()

        self.logger = setup_logger(
            log_file_path=self.log_path,
            logger_name=f"nckh_ts.{self.run_id}",
            console=self.console_log,
        )

        try:
            if self.auto_seed:
                set_seed(self.config.seed, deterministic=True)

            env_info = collect_environment_info(device=self.device)
            cfg_payload = self.config.to_dict()
            cfg_payload["created_at_utc"] = self._started_at_utc
            cfg_payload["environment"] = env_info
            atomic_write_json(self.config_path, cfg_payload)

            atomic_write_json(
                self.metrics_path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "status": "running",
                    "started_at_utc": self._started_at_utc,
                    "finished_at_utc": None,
                    "error_message": None,
                },
            )

            self.logger.info(
                "START run_id=%s | official=%s | owner=%s | seed=%d | git=%s (dirty=%s)",
                self.run_id,
                self.config.is_official,
                self.config.owner,
                self.config.seed,
                env_info.get("git_commit"),
                env_info.get("git_dirty"),
            )
        except Exception:
            if self.logger:
                close_logger_handlers(self.logger)
            raise
        return self

    def record_data_provenance(self, data_info: Dict[str, Any]) -> Path:
        """Persist data provenance and enforce drop_last=False contract."""
        if self.skipped:
            return self.provenance_path
        if data_info.get("val_drop_last") is not False or data_info.get("test_drop_last") is not False:
            raise ValueError(
                "Data contract violation: val_drop_last and test_drop_last must both be False."
            )
        if not data_info.get("sha256"):
            raise ValueError("Data contract violation: data_info is missing file sha256.")

        # Put authoritative metadata keys last so caller dicts cannot overwrite them
        payload = {
            **data_info,
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "recorded_at_utc": _utc_now_iso(),
        }
        atomic_write_json(self.provenance_path, payload)
        self._data_recorded = True
        if self.logger:
            self.logger.info(
                "DATA dataset=%s | file=%s | sha256=%s... | split=%s | windows=(tr=%s, va=%s, te=%s) | manifest_verified=%s",
                data_info.get("dataset_key", data_info.get("dataset")),
                data_info.get("file_name"),
                str(data_info.get("sha256"))[:12],
                data_info.get("split_type"),
                data_info.get("train_windows"),
                data_info.get("val_windows"),
                data_info.get("test_windows"),
                data_info.get("manifest_verified"),
            )
        return self.provenance_path

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_mse: float,
        val_mae: Optional[float] = None,
        lr: Optional[float] = None,
        epoch_time_s: Optional[float] = None,
        is_best: bool = False,
        grad_norm: Optional[float] = None,
        gpu_mem_mb: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append one structured JSONL epoch record and log a clean summary line."""
        if self.skipped:
            return
        row: Dict[str, Any] = {
            "epoch": int(epoch),
            "train_loss": _require_finite_float("train_loss", train_loss),
            "val_mse": _require_finite_float("val_mse", val_mse),
            "val_mae": _require_finite_float("val_mae", val_mae) if val_mae is not None else None,
            "lr": _require_finite_float("lr", lr) if lr is not None else None,
            "epoch_time_s": _require_finite_float("epoch_time_s", epoch_time_s) if epoch_time_s is not None else None,
            "is_best": bool(is_best),
            "grad_norm": _require_finite_float("grad_norm", grad_norm) if grad_norm is not None else None,
            "gpu_mem_mb": _require_finite_float("gpu_mem_mb", gpu_mem_mb) if gpu_mem_mb is not None else None,
        }
        if extra:
            row["extra"] = extra

        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
        self._epochs_ran += 1
        if self.logger:
            self.logger.info(
                "EPOCH %03d | train_loss=%.6f | val_mse=%.6f | val_mae=%s | lr=%s | best=%s",
                row["epoch"],
                row["train_loss"],
                row["val_mse"],
                f"{row['val_mae']:.6f}" if row["val_mae"] is not None else "n/a",
                f"{row['lr']:.2e}" if row["lr"] is not None else "n/a",
                row["is_best"],
            )

    def save_checkpoint(self, state_dict: Dict[str, Any], filename: str = "checkpoint_best.pt") -> Optional[Path]:
        """Save model checkpoint ONLY if config.save_checkpoint=True (SPEC-009 storage policy)."""
        if self.skipped:
            return None
        if not self.config.save_checkpoint:
            if self.logger:
                self.logger.info("CHECKPOINT skipped (save_checkpoint=False).")
            return None
        if torch is None:
            raise ImportError("PyTorch is required to save checkpoints.")
        ckpt_path = self.run_dir / filename
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(state_dict, tmp_path)
        tmp_path.replace(ckpt_path)
        if self.logger:
            self.logger.info("CHECKPOINT saved: %s", ckpt_path.name)
        return ckpt_path

    def save_extra_json(self, filename: str, payload: Dict[str, Any]) -> Path:
        """Atomically save an optional JSON artifact (e.g. ts_fault.json) inside run_dir."""
        target = self.run_dir / filename
        atomic_write_json(target, payload)
        return target

    def finish(
        self,
        test_metrics: Dict[str, Any],
        best_epoch: Optional[int] = None,
        best_val_mse: Optional[float] = None,
        efficiency: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Finalize the run and atomically persist metrics.json with status='completed'."""
        if self.skipped:
            return self.metrics_path

        if not self._data_recorded:
            raise RuntimeError(
                "Cannot finish run before calling run.record_data_provenance(data_info)."
            )

        mse_raw = test_metrics.get("test_mse", test_metrics.get("mse"))
        mae_raw = test_metrics.get("test_mae", test_metrics.get("mae"))
        rmse_raw = test_metrics.get("test_rmse", test_metrics.get("rmse"))
        if mse_raw is None or mae_raw is None:
            raise ValueError("test_metrics must provide 'mse'/'test_mse' and 'mae'/'test_mae'.")

        test_mse = _require_finite_float("test_mse", mse_raw)
        test_mae = _require_finite_float("test_mae", mae_raw)
        test_rmse = (
            _require_finite_float("test_rmse", rmse_raw)
            if rmse_raw is not None
            else float(math.sqrt(max(test_mse, 0.0)))
        )

        eff_payload = {
            "params": None,
            "macs": None,
            "peak_vram_mb": None,
            "sec_per_epoch": None,
            "ms_per_batch": None,
        }
        if efficiency:
            eff_payload.update(efficiency)

        elapsed_sec = round(time.perf_counter() - self._t0, 3)
        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "status": "completed",
            "started_at_utc": self._started_at_utc,
            "finished_at_utc": _utc_now_iso(),
            "elapsed_sec": elapsed_sec,
            "error_message": None,
            "test_mse": test_mse,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "error_quantiles": test_metrics.get("error_quantiles"),
            "quantiles_exact": test_metrics.get("quantiles_exact"),
            "per_channel": test_metrics.get("per_channel"),
            "horizon_profile": test_metrics.get("horizon_profile"),
            "window_error_stats": test_metrics.get("window_error_stats"),
            "n_test_samples": test_metrics.get("n_samples"),
            "best_epoch": int(best_epoch) if best_epoch is not None else None,
            "best_val_mse": _require_finite_float("best_val_mse", best_val_mse) if best_val_mse is not None else None,
            "epochs_ran": int(self._epochs_ran),
            "efficiency": eff_payload,
        }
        if extra:
            payload["extra"] = extra

        atomic_write_json(self.metrics_path, payload)
        self._finished = True
        if self.logger:
            self.logger.info(
                "FINISH run_id=%s | test_mse=%.6f | test_mae=%.6f | test_rmse=%.6f | best_ep=%s | elapsed=%.2fs",
                self.run_id,
                test_mse,
                test_mae,
                test_rmse,
                best_epoch,
                elapsed_sec,
            )
        return self.metrics_path

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self.skipped:
            return False

        try:
            if exc_type is not None:
                err_msg = f"{exc_type.__name__}: {exc_val}"
                if self.logger:
                    self.logger.error("FAILED run_id=%s | %s\n%s", self.run_id, err_msg, traceback.format_exc())
                atomic_write_json(
                    self.metrics_path,
                    {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": self.run_id,
                        "status": "failed",
                        "started_at_utc": self._started_at_utc,
                        "finished_at_utc": _utc_now_iso(),
                        "elapsed_sec": round(time.perf_counter() - self._t0, 3),
                        "error_message": err_msg,
                        "epochs_ran": int(self._epochs_ran),
                    },
                )
            elif not self._finished:
                err_msg = "RunManager exited without calling run.finish()."
                if self.logger:
                    self.logger.error("INCOMPLETE run_id=%s | %s", self.run_id, err_msg)
                atomic_write_json(
                    self.metrics_path,
                    {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": self.run_id,
                        "status": "failed",
                        "started_at_utc": self._started_at_utc,
                        "finished_at_utc": _utc_now_iso(),
                        "elapsed_sec": round(time.perf_counter() - self._t0, 3),
                        "error_message": err_msg,
                        "epochs_ran": int(self._epochs_ran),
                    },
                )
        finally:
            if self.logger:
                close_logger_handlers(self.logger)
        return False
