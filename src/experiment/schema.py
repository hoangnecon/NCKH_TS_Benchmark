"""
Canonical RunConfig schema, training defaults, student roster, pinned baseline repos,
and atomic JSON helpers (SPEC-009, SPEC-010).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.datasets.registry import DATASET_REGISTRY, canonicalize_dataset_key
from src.utils.seed import OFFICIAL_SEEDS, validate_seed

SCHEMA_VERSION: str = "1.0"

OFFICIAL_HORIZONS: Tuple[int, ...] = (96, 336, 720)
OFFICIAL_LOOKBACK: int = 96

# Target hardware & baseline training defaults on 1x NVIDIA Tesla T4 (16 GB VRAM)
TRAINING_DEFAULTS: Dict[str, Any] = {
    "hardware_target": "1x NVIDIA Tesla T4 (16 GB VRAM)",
    "loss": "mse",
    "precision": "fp32",
    "optimizer": "adamw",
    "max_epochs": 20,
    "patience": 5,
    "batch_size_default": 64,
    "batch_size_by_dataset": {
        "etth1": 64,
        "etth2": 64,
        "ettm1": 64,
        "ettm2": 64,
        "weather": 64,
        "metropt3": 64,
        "solar": 32,
        "electricity": 16,
    },
    "grad_clip": 1.0,
    "num_workers": 0,
    "best_selection": "min_val_mse_sample_weighted",
    "restore_best_in_memory": True,
}

REQUIRED_RUN_FILES: Tuple[str, ...] = (
    "config.json",
    "data_provenance.json",
    "epoch_history.jsonl",
    "metrics.json",
    "run.log",
)

REQUIRED_STUDENT_FILES: Tuple[str, ...] = (
    "README.md",
    "dataset_pipeline.py",
    "model_adapter.py",
    "run_benchmark.py",
    "REPORT.md",
)

# Pinned official baseline repos & full 40-char commit hashes (SPEC-010)
PINNED_BASELINE_REPOS: Dict[str, Dict[str, str]] = {
    "dlinear": {
        "repo_url": "https://github.com/cure-lab/LTSF-Linear",
        "commit": "0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6",
        "entry_file": "models/DLinear.py",
        "paper_pdf": "Are_Transformers_Effective_for_Time_Series.pdf",
    },
    "patchtst": {
        "repo_url": "https://github.com/yuqinie98/PatchTST",
        "commit": "204c21efe0b39603ad6e2ca640ef5896646ab1a9",
        "entry_file": "PatchTST_supervised/models/PatchTST.py",
        "paper_pdf": "PatchTST_A_Time_Series_is_Worth_64_Words.pdf",
    },
    "itransformer": {
        "repo_url": "https://github.com/thuml/iTransformer",
        "commit": "c2426e68ca13f74aaec08045c5c724d8ad328124",
        "entry_file": "model/iTransformer.py",
        "paper_pdf": "iTransformer_Inverted_Transformers.pdf",
    },
    "moderntcn": {
        "repo_url": "https://github.com/luodhhh/ModernTCN",
        "commit": "56a9a2c018385cd5acef015378cae7f084d1b11c",
        "entry_file": "ModernTCN-Long-term-forecasting/models/ModernTCN.py",
        "paper_pdf": "ModernTCN_Pure_Convolution.pdf",
    },
    "samformer": {
        "repo_url": "https://github.com/romilbert/samformer",
        "commit": "71f10eaa696f2a098798779ee14b6ecd6b69bcd9",
        "entry_file": "samformer_pytorch/samformer/samformer.py",
        "paper_pdf": "SAMformer_Sharpness_Aware_Transformer.pdf",
    },
}

# Official K25 benchmark contributor roster (SPEC-010)
STUDENT_ROSTER: Dict[str, Dict[str, str]] = {
    "25DS010_patchtst": {
        "stu_id": "STU-001",
        "student_id": "25DS010",
        "student_name": "Phan Khánh Hưng",
        "model": "patchtst",
        "git_branch": "bench/25DS010-patchtst",
        "exp_group": "baseline_v1",
    },
    "25DS024_itransformer": {
        "stu_id": "STU-002",
        "student_id": "25DS024",
        "student_name": "Nguyễn Trần Thu Sang",
        "model": "itransformer",
        "git_branch": "bench/25DS024-itransformer",
        "exp_group": "baseline_v1",
    },
    "25DS026_moderntcn": {
        "stu_id": "STU-003",
        "student_id": "25DS026",
        "student_name": "Huỳnh Thanh Sơn",
        "model": "moderntcn",
        "git_branch": "bench/25DS026-moderntcn",
        "exp_group": "baseline_v1",
    },
    "25DS013_samformer": {
        "stu_id": "STU-004",
        "student_id": "25DS013",
        "student_name": "Phan Ngọc Anh Khôi",
        "model": "samformer",
        "git_branch": "bench/25DS013-samformer",
        "exp_group": "baseline_v1",
    },
}

MILESTONE_SPECS: Dict[str, Dict[str, Any]] = {
    "M1_smoke": {
        "seq_len": OFFICIAL_LOOKBACK,
        "datasets": ("etth1",),
        "horizons": (96, 336),
        "seeds": OFFICIAL_SEEDS,
    },
    "M2_full": {
        "seq_len": OFFICIAL_LOOKBACK,
        "datasets": (
            "etth1",
            "etth2",
            "ettm1",
            "ettm2",
            "weather",
            "electricity",
            "metropt3",
            "solar",
        ),
        "horizons": OFFICIAL_HORIZONS,
        "seeds": OFFICIAL_SEEDS,
    },
}

_EXP_GROUP_RE = re.compile(r"^[a-z][a-z0-9_-]{1,47}$")
_MODEL_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_OWNER_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,48}$")
_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")
_URL_RE = re.compile(r"^https?://[^\s]+$")


def normalize_repo_url(url: str) -> str:
    """Normalize GitHub/Git URL by stripping whitespace, trailing slash, and .git suffix."""
    u = str(url).strip().rstrip("/")
    if u.endswith(".git"):
        u = u[:-4]
    return u


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write JSON atomically using a unique temp file + fsync + os.replace with allow_nan=False.
    Prevents partial/corrupted JSON files and concurrent temp-file collisions.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def build_run_id(
    exp_group: str,
    dataset: str,
    model: str,
    seq_len: int,
    pred_len: int,
    seed: int,
) -> str:
    """Build canonical collision-free run_id (SPEC-009 §3)."""
    ds_key = canonicalize_dataset_key(dataset)
    return f"{exp_group}__{ds_key}__{model.lower()}__L{seq_len}_H{pred_len}__s{seed}"


@dataclass
class RunConfig:
    """Validated experiment run configuration enforcing SPEC-009 & SPEC-010 rules."""

    exp_group: str
    dataset: str
    model: str
    seq_len: int
    pred_len: int
    seed: int = 2026
    owner: str = "core"
    is_official: bool = True
    save_checkpoint: bool = False
    baseline_repo_url: Optional[str] = None
    baseline_repo_commit: Optional[str] = None
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        self.exp_group = str(self.exp_group).strip().lower()
        if not _EXP_GROUP_RE.match(self.exp_group):
            raise ValueError(
                f"Invalid exp_group={self.exp_group!r}. "
                "Must match ^[a-z][a-z0-9_-]{1,47}$ (e.g. 'baseline_v1', 'dev_25ds010')."
            )

        if not isinstance(self.is_official, bool):
            raise ValueError(f"is_official must be a bool, got {self.is_official!r}.")

        if self.exp_group.startswith("dev_") and self.is_official:
            raise ValueError(
                f"exp_group={self.exp_group!r} uses the 'dev_' prefix and must set is_official=False."
            )
        if not self.is_official and not self.exp_group.startswith("dev_"):
            raise ValueError(
                f"Non-official runs (is_official=False) must use an exp_group prefixed with 'dev_', got {self.exp_group!r}."
            )

        self.dataset = canonicalize_dataset_key(str(self.dataset))
        if self.is_official and self.dataset not in DATASET_REGISTRY:
            raise ValueError(
                f"Official run rejected unregistered dataset={self.dataset!r}. "
                f"Registered datasets: {sorted(DATASET_REGISTRY.keys())}."
            )

        self.model = str(self.model).strip().lower()
        if not _MODEL_RE.match(self.model):
            raise ValueError(
                f"Invalid model={self.model!r}. "
                "Must match ^[a-z][a-z0-9_-]{1,63}$ (e.g. 'patchtst', 'itransformer')."
            )

        if not isinstance(self.seq_len, int) or isinstance(self.seq_len, bool) or self.seq_len <= 0:
            raise ValueError(f"seq_len must be a positive integer, got {self.seq_len!r}.")
        if not isinstance(self.pred_len, int) or isinstance(self.pred_len, bool) or self.pred_len <= 0:
            raise ValueError(f"pred_len must be a positive integer, got {self.pred_len!r}.")

        validate_seed(self.seed, is_official=self.is_official)

        self.owner = str(self.owner).strip()
        if not _OWNER_RE.match(self.owner):
            raise ValueError(
                f"Invalid owner={self.owner!r}. Must match ^[a-zA-Z0-9_.-]{{1,48}}$."
            )

        if self.baseline_repo_url is not None:
            norm_url = normalize_repo_url(self.baseline_repo_url)
            if not _URL_RE.match(norm_url):
                raise ValueError(f"Invalid baseline_repo_url={self.baseline_repo_url!r}.")
            self.baseline_repo_url = norm_url

        if self.baseline_repo_commit is not None:
            norm_sha = str(self.baseline_repo_commit).strip().lower()
            if not _SHA1_40_RE.match(norm_sha):
                raise ValueError(
                    f"baseline_repo_commit must be a full 40-char lowercase SHA-1 hex string, got {self.baseline_repo_commit!r}."
                )
            self.baseline_repo_commit = norm_sha

        if not isinstance(self.hyperparams, dict):
            raise ValueError("hyperparams must be a dictionary.")

    @property
    def run_id(self) -> str:
        return build_run_id(
            exp_group=self.exp_group,
            dataset=self.dataset,
            model=self.model,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            seed=self.seed,
        )

    @property
    def leaf_dir_name(self) -> str:
        return f"L{self.seq_len}_H{self.pred_len}_s{self.seed}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        d["run_id"] = self.run_id
        d["official_seeds_policy"] = list(OFFICIAL_SEEDS)
        d["official_horizons_policy"] = list(OFFICIAL_HORIZONS)
        return d


def resolve_run_dir(out_root: str | Path, config: RunConfig) -> Path:
    """
    Resolve hierarchical run directory (SPEC-009 §3):
      <out_root>/<exp_group>/<dataset>/<model>/L<seq_len>_H<pred_len>_s<seed>/
    """
    return (
        Path(out_root)
        / config.exp_group
        / config.dataset
        / config.model
        / config.leaf_dir_name
    )
