"""
Pure-Python Canonical Dataset Registry for NCKH_TS (SPEC-009, SPEC-010).

Zero external dependencies so lightweight validation scripts run on bare Python stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata specification for a supported benchmark dataset."""

    canonical_name: str
    candidates: Tuple[str, ...]
    split_type: str  # "ett_hour" | "ett_minute" | "custom_70_10_20"
    default_horizons: Tuple[int, ...] = (96, 336, 720)
    tier: str = "core"  # "core" | "optional"
    freq: str = ""
    domain: str = ""


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    # --- Core 8-dataset multi-domain panel (SPEC-009, SPEC-010) ---
    "etth1": DatasetSpec(
        "ETTh1", ("ETTh1.csv", "etth1.csv"), "ett_hour",
        default_horizons=(96, 336, 720), tier="core", freq="1h", domain="energy_transformer",
    ),
    "etth2": DatasetSpec(
        "ETTh2", ("ETTh2.csv", "etth2.csv"), "ett_hour",
        default_horizons=(96, 336, 720), tier="core", freq="1h", domain="energy_transformer",
    ),
    "ettm1": DatasetSpec(
        "ETTm1", ("ETTm1.csv", "ettm1.csv"), "ett_minute",
        default_horizons=(96, 336, 720), tier="core", freq="15min", domain="energy_transformer",
    ),
    "ettm2": DatasetSpec(
        "ETTm2", ("ETTm2.csv", "ettm2.csv"), "ett_minute",
        default_horizons=(96, 336, 720), tier="core", freq="15min", domain="energy_transformer",
    ),
    "weather": DatasetSpec(
        "Weather", ("weather.csv", "Weather.csv"), "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="core", freq="10min", domain="meteorology",
    ),
    "electricity": DatasetSpec(
        "ECL", ("electricity.csv", "ECL.csv", "electricity_load.csv"), "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="core", freq="1h", domain="electricity_load",
    ),
    "metropt3": DatasetSpec(
        "MetroPT-3",
        ("metropt3_5min.csv", "metropt3.csv", "MetroPT3.csv", "MetroPT-3.csv", "MetroPT3(AirCompressor).csv"),
        "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="core", freq="5min", domain="industrial_pdm",
    ),
    "solar": DatasetSpec(
        "Solar-Energy", ("solar_AL.csv", "solar_AL.txt", "solar.csv", "Solar.csv"), "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="core", freq="10min", domain="renewable_solar",
    ),
    # --- Optional extensions (Exchange has only 41 val windows at H=720 under 70/10/20) ---
    "exchange": DatasetSpec(
        "Exchange", ("exchange_rate.csv", "Exchange.csv", "exchange.csv"), "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="optional", freq="1d", domain="finance_fx",
    ),
    "eweld": DatasetSpec(
        "EWELD_Load", ("eweld_load.csv", "EWELD_Load.csv", "eweld.csv", "EWELD.csv"), "custom_70_10_20",
        default_horizons=(24, 96, 672), tier="optional", freq="15min", domain="extreme_weather_load",
    ),
    "sg_pm25": DatasetSpec(
        "SG_PM25", ("sg_pm25.csv", "SG_PM25.csv", "sg_pm2.5.csv"), "custom_70_10_20",
        default_horizons=(24, 72, 168), tier="optional", freq="1h", domain="air_quality",
    ),
    "pems08": DatasetSpec(
        "PEMS08", ("PEMS08.npz", "pems08.npz", "PEMS08.csv", "pems08.csv"), "custom_70_10_20",
        default_horizons=(96, 336, 720), tier="optional", freq="5min", domain="traffic",
    ),
}

_ALIAS_TO_KEY: Dict[str, str] = {
    "ecl": "electricity",
    "electricity_load": "electricity",
    "metropt-3": "metropt3",
    "metropt_3": "metropt3",
    "metropt3_5min": "metropt3",
    "exchange_rate": "exchange",
    "solar-energy": "solar",
    "solar_energy": "solar",
    "solar_al": "solar",
    "eweld_load": "eweld",
    "sgpm25": "sg_pm25",
}


def canonicalize_dataset_key(dataset_name: str) -> str:
    """Resolve user-supplied dataset name, filename, or path into its canonical registry key."""
    cleaned = str(dataset_name).strip()
    basename_low = Path(cleaned).name.lower()
    stem = Path(cleaned).stem.strip().lower()
    norm = stem.replace("-", "").replace(" ", "_")

    if stem in DATASET_REGISTRY:
        return stem
    if norm in DATASET_REGISTRY:
        return norm
    if stem in _ALIAS_TO_KEY:
        return _ALIAS_TO_KEY[stem]
    if norm in _ALIAS_TO_KEY:
        return _ALIAS_TO_KEY[norm]
    for key, spec in DATASET_REGISTRY.items():
        cand_lows = {c.lower() for c in spec.candidates}
        if stem == spec.canonical_name.lower() or basename_low in cand_lows or cleaned.lower() in cand_lows:
            return key
    return norm


def list_registered_datasets(tier: Optional[str] = None) -> List[str]:
    """Return canonical keys in DATASET_REGISTRY (optionally filtered by tier)."""
    if tier is None:
        return list(DATASET_REGISTRY.keys())
    return [k for k, v in DATASET_REGISTRY.items() if v.tier == tier]
