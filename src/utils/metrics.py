"""
Standardized forecasting metrics, bounded-memory tail error quantiles, per-channel
diagnostics, per-horizon quarter profiles, and sample-weighted accumulator (SPEC-009).

Prevents unweighted batch-mean bugs under drop_last=False and bounds quantile RAM
to <= 8 MB on wide long-horizon datasets (e.g., ECL / Solar at H=720 on Colab T4).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy_float64(x: ArrayLike) -> np.ndarray:
    """Convert Tensor (including bfloat16/float16) or ndarray safely to float64 ndarray."""
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def MSE(pred: ArrayLike, true: ArrayLike) -> float:
    p = _to_numpy_float64(pred)
    t = _to_numpy_float64(true)
    return float(np.mean((p - t) ** 2))


def MAE(pred: ArrayLike, true: ArrayLike) -> float:
    p = _to_numpy_float64(pred)
    t = _to_numpy_float64(true)
    return float(np.mean(np.abs(p - t)))


def RMSE(pred: ArrayLike, true: ArrayLike) -> float:
    return float(np.sqrt(MSE(pred, true)))


def calculate_metrics(pred: ArrayLike, true: ArrayLike) -> Dict[str, float]:
    """Compute standard benchmarking metrics (backward-compatible API)."""
    p = _to_numpy_float64(pred)
    t = _to_numpy_float64(true)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape} vs true={t.shape}.")
    if p.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    diff = p - t
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    return {
        "mse": mse,
        "mae": mae,
        "rmse": float(np.sqrt(mse)),
    }


def calculate_error_quantiles(pred: ArrayLike, true: ArrayLike) -> Dict[str, float]:
    """Compute exact tail distribution quantiles (P50/P90/P95/P99) on in-memory arrays."""
    p = _to_numpy_float64(pred)
    t = _to_numpy_float64(true)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape} vs true={t.shape}.")
    if p.size == 0:
        raise ValueError("Cannot compute error quantiles on empty arrays.")
    abs_err = np.abs(p - t).ravel()
    sq_err = abs_err * abs_err
    qs = [50, 90, 95, 99]
    abs_q = np.percentile(abs_err, qs)
    sq_q = np.percentile(sq_err, qs)
    return {
        "abs_p50": float(abs_q[0]),
        "abs_p90": float(abs_q[1]),
        "abs_p95": float(abs_q[2]),
        "abs_p99": float(abs_q[3]),
        "sq_p50": float(sq_q[0]),
        "sq_p90": float(sq_q[1]),
        "sq_p95": float(sq_q[2]),
        "sq_p99": float(sq_q[3]),
    }


def calculate_full_metrics(
    pred: ArrayLike,
    true: ArrayLike,
    channel_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute MSE/MAE/RMSE plus tail quantiles, per-channel, horizon-quarter, and window diagnostics."""
    acc = WeightedMetricAccumulator(collect_quantiles=True, channel_names=channel_names)
    acc.update(pred, true)
    return acc.compute()


def _summarize_vector(vals: np.ndarray) -> Dict[str, float]:
    return {
        "min": round(float(np.min(vals)), 6),
        "p10": round(float(np.percentile(vals, 10)), 6),
        "p25": round(float(np.percentile(vals, 25)), 6),
        "p50": round(float(np.percentile(vals, 50)), 6),
        "p75": round(float(np.percentile(vals, 75)), 6),
        "p90": round(float(np.percentile(vals, 90)), 6),
        "p95": round(float(np.percentile(vals, 95)), 6),
        "p99": round(float(np.percentile(vals, 99)), 6),
        "max": round(float(np.max(vals)), 6),
        "mean": round(float(np.mean(vals)), 6),
        "std": round(float(np.std(vals)), 6),
    }


class WeightedMetricAccumulator:
    """
    Exact sample-weighted metric & bounded-memory raw-diagnostic accumulator across `[B, H, C]` batches.

    Memory behavior for error quantiles:
      - Collects exact errors up to `max_quantile_elements` (default 2,000,000 float32 = 8 MB).
      - Above the cap (e.g., ECL/Solar at H=720 with ~1B elements), switches to deterministic
        vectorized reservoir sampling at fixed `max_quantile_elements` capacity (<= 8 MB RAM).
    """

    def __init__(
        self,
        collect_quantiles: bool = True,
        channel_names: Optional[Sequence[str]] = None,
        max_inline_channels: int = 32,
        max_quantile_elements: int = 2_000_000,
        quantile_seed: int = 2026,
    ) -> None:
        self.collect_quantiles = bool(collect_quantiles)
        self.channel_names = list(channel_names) if channel_names is not None else None
        self.max_inline_channels = int(max_inline_channels)
        self.max_quantile_elements = max(int(max_quantile_elements), 1024)
        self._rng = np.random.default_rng(int(quantile_seed))

        self.sum_sq: float = 0.0
        self.sum_abs: float = 0.0
        self.total_elements: int = 0
        self.total_samples: int = 0

        self._horizon_len: Optional[int] = None
        self._n_channels: Optional[int] = None
        self._ch_sum_sq: Optional[np.ndarray] = None
        self._ch_sum_abs: Optional[np.ndarray] = None
        self._ch_count: int = 0
        self._h_sum_sq: Optional[np.ndarray] = None
        self._h_sum_abs: Optional[np.ndarray] = None
        self._h_count: int = 0
        self._window_mse_chunks: List[np.ndarray] = []

        # Bounded reservoir buffer for quantiles (<= max_quantile_elements float32)
        self._reservoir: Optional[np.ndarray] = None
        self._reservoir_filled: int = 0
        self._quantiles_seen: int = 0

    def _update_reservoir(self, flat_abs_f32: np.ndarray) -> None:
        cap = self.max_quantile_elements
        n_new = int(flat_abs_f32.size)
        if n_new == 0:
            return

        if self._reservoir is None:
            self._reservoir = np.empty(cap, dtype=np.float32)

        idx = 0
        if self._reservoir_filled < cap:
            take = min(cap - self._reservoir_filled, n_new)
            self._reservoir[self._reservoir_filled : self._reservoir_filled + take] = flat_abs_f32[:take]
            self._reservoir_filled += take
            self._quantiles_seen += take
            idx = take

        if idx < n_new:
            rem = flat_abs_f32[idx:]
            m = int(rem.size)
            # Vectorized Algorithm-R batch update: draw random slot in [0, seen + j] for each item j
            positions = np.arange(self._quantiles_seen, self._quantiles_seen + m, dtype=np.int64)
            draws = (self._rng.random(m) * (positions + 1)).astype(np.int64)
            keep_mask = draws < cap
            if np.any(keep_mask):
                self._reservoir[draws[keep_mask]] = rem[keep_mask]
            self._quantiles_seen += m

    def update(self, pred: ArrayLike, true: ArrayLike) -> None:
        p = _to_numpy_float64(pred)
        t = _to_numpy_float64(true)
        if p.shape != t.shape:
            raise ValueError(f"Batch shape mismatch: pred={p.shape} vs true={t.shape}.")
        if p.size == 0:
            return
        if not (np.isfinite(p).all() and np.isfinite(t).all()):
            raise ValueError("Non-finite values (NaN/Inf) detected in predictions or targets.")

        abs_err = np.abs(p - t)
        sq_err = abs_err * abs_err

        self.sum_abs += float(np.sum(abs_err))
        self.sum_sq += float(np.sum(sq_err))
        self.total_elements += int(abs_err.size)
        self.total_samples += int(p.shape[0]) if p.ndim >= 1 else 1

        if p.ndim == 3:
            bsz, h_len, c_in = p.shape
            if self._horizon_len is None:
                self._horizon_len = h_len
                self._n_channels = c_in
                self._ch_sum_sq = np.zeros(c_in, dtype=np.float64)
                self._ch_sum_abs = np.zeros(c_in, dtype=np.float64)
                self._h_sum_sq = np.zeros(h_len, dtype=np.float64)
                self._h_sum_abs = np.zeros(h_len, dtype=np.float64)
            elif h_len != self._horizon_len or c_in != self._n_channels:
                raise ValueError(
                    f"Inconsistent 3D batch shape ({h_len}, {c_in}) vs expected "
                    f"({self._horizon_len}, {self._n_channels})."
                )
            assert self._ch_sum_sq is not None and self._ch_sum_abs is not None
            assert self._h_sum_sq is not None and self._h_sum_abs is not None
            self._ch_sum_sq += np.sum(sq_err, axis=(0, 1))
            self._ch_sum_abs += np.sum(abs_err, axis=(0, 1))
            self._ch_count += bsz * h_len

            self._h_sum_sq += np.sum(sq_err, axis=(0, 2))
            self._h_sum_abs += np.sum(abs_err, axis=(0, 2))
            self._h_count += bsz * c_in

            self._window_mse_chunks.append(np.mean(sq_err, axis=(1, 2)).astype(np.float32))

        if self.collect_quantiles:
            self._update_reservoir(abs_err.astype(np.float32, copy=False).ravel())

    def compute(self) -> Dict[str, Any]:
        if self.total_elements == 0:
            raise ValueError("WeightedMetricAccumulator has zero elements; call update() first.")
        mse = self.sum_sq / self.total_elements
        mae = self.sum_abs / self.total_elements
        out: Dict[str, Any] = {
            "mse": float(mse),
            "mae": float(mae),
            "rmse": float(np.sqrt(mse)),
            "n_samples": int(self.total_samples),
            "n_elements": int(self.total_elements),
        }

        if self.collect_quantiles and self._reservoir is not None and self._reservoir_filled > 0:
            sample = self._reservoir[: self._reservoir_filled]
            qs = [50, 90, 95, 99]
            abs_q = np.percentile(sample, qs).astype(np.float64)
            sq_q = abs_q * abs_q
            out["error_quantiles"] = {
                "abs_p50": float(abs_q[0]),
                "abs_p90": float(abs_q[1]),
                "abs_p95": float(abs_q[2]),
                "abs_p99": float(abs_q[3]),
                "sq_p50": float(sq_q[0]),
                "sq_p90": float(sq_q[1]),
                "sq_p95": float(sq_q[2]),
                "sq_p99": float(sq_q[3]),
            }
            out["quantiles_exact"] = bool(self._quantiles_seen <= self.max_quantile_elements)

        if (
            self._ch_sum_sq is not None
            and self._ch_sum_abs is not None
            and self._h_sum_sq is not None
            and self._h_sum_abs is not None
            and self._ch_count > 0
            and self._h_count > 0
        ):
            c_in = int(self._n_channels or 0)
            h_len = int(self._horizon_len or 0)
            ch_mse = self._ch_sum_sq / self._ch_count
            ch_mae = self._ch_sum_abs / self._ch_count

            names = (
                self.channel_names
                if (self.channel_names is not None and len(self.channel_names) == c_in)
                else [f"ch_{i}" for i in range(c_in)]
            )

            order_desc = np.argsort(-ch_mse)
            order_asc = np.argsort(ch_mse)
            k_top = min(5, c_in)
            worst_5 = [
                {
                    "ch": int(i),
                    "name": str(names[int(i)]),
                    "mse": round(float(ch_mse[int(i)]), 6),
                    "mae": round(float(ch_mae[int(i)]), 6),
                }
                for i in order_desc[:k_top]
            ]
            best_5 = [
                {
                    "ch": int(i),
                    "name": str(names[int(i)]),
                    "mse": round(float(ch_mse[int(i)]), 6),
                    "mae": round(float(ch_mae[int(i)]), 6),
                }
                for i in order_asc[:k_top]
            ]

            inline_mse = (
                {str(names[i]): round(float(ch_mse[i]), 6) for i in range(c_in)}
                if c_in <= self.max_inline_channels
                else None
            )
            inline_mae = (
                {str(names[i]): round(float(ch_mae[i]), 6) for i in range(c_in)}
                if c_in <= self.max_inline_channels
                else None
            )

            out["per_channel"] = {
                "n_channels": c_in,
                "mse_summary": _summarize_vector(ch_mse),
                "mae_summary": _summarize_vector(ch_mae),
                "worst_5": worst_5,
                "best_5": best_5,
                "mse_by_channel": inline_mse,
                "mae_by_channel": inline_mae,
            }

            step_mse = self._h_sum_sq / self._h_count
            step_mae = self._h_sum_abs / self._h_count
            splits = np.array_split(np.arange(h_len), 4)
            raw_q_mse = [float(np.mean(step_mse[idx])) for idx in splits if len(idx) > 0]
            raw_q_mae = [float(np.mean(step_mae[idx])) for idx in splits if len(idx) > 0]
            q_mse = [round(v, 6) for v in raw_q_mse]
            q_mae = [round(v, 6) for v in raw_q_mae]
            raw_q1 = raw_q_mse[0] if raw_q_mse else 0.0
            raw_q4 = raw_q_mse[-1] if raw_q_mse else 0.0
            deg_ratio = round(float(raw_q4 / raw_q1), 4) if raw_q1 > 1e-12 else None

            out["horizon_profile"] = {
                "horizon": h_len,
                "q1_mse": q_mse[0] if len(q_mse) > 0 else None,
                "q2_mse": q_mse[1] if len(q_mse) > 1 else None,
                "q3_mse": q_mse[2] if len(q_mse) > 2 else None,
                "q4_mse": q_mse[3] if len(q_mse) > 3 else None,
                "q1_mae": q_mae[0] if len(q_mae) > 0 else None,
                "q2_mae": q_mae[1] if len(q_mae) > 1 else None,
                "q3_mae": q_mae[2] if len(q_mae) > 2 else None,
                "q4_mae": q_mae[3] if len(q_mae) > 3 else None,
                "degradation_q4_over_q1": deg_ratio,
            }

            if self._window_mse_chunks:
                win_mse = np.concatenate(self._window_mse_chunks).astype(np.float64)
                w_desc = np.argsort(-win_mse)
                k_win = min(5, len(win_mse))
                out["window_error_stats"] = {
                    "n_windows": int(len(win_mse)),
                    "mse_summary": _summarize_vector(win_mse),
                    "worst_5_windows": [
                        {"window_idx": int(i), "mse": round(float(win_mse[int(i)]), 6)}
                        for i in w_desc[:k_win]
                    ],
                }

        return out
