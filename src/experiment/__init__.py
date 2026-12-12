"""
NCKH_TS Experiment SSOT Framework (SPEC-009, SPEC-010).
"""

from .run_manager import RunManager, collect_environment_info
from .schema import (
    MILESTONE_SPECS,
    OFFICIAL_HORIZONS,
    OFFICIAL_LOOKBACK,
    PINNED_BASELINE_REPOS,
    REQUIRED_RUN_FILES,
    REQUIRED_STUDENT_FILES,
    SCHEMA_VERSION,
    STUDENT_ROSTER,
    TRAINING_DEFAULTS,
    RunConfig,
    atomic_write_json,
    build_run_id,
    normalize_repo_url,
    resolve_run_dir,
)
from .validator import (
    check_matrix_coverage,
    discover_run_dirs,
    validate_and_aggregate,
    validate_run_dir,
)

__all__ = [
    "MILESTONE_SPECS",
    "OFFICIAL_HORIZONS",
    "OFFICIAL_LOOKBACK",
    "PINNED_BASELINE_REPOS",
    "REQUIRED_RUN_FILES",
    "REQUIRED_STUDENT_FILES",
    "SCHEMA_VERSION",
    "STUDENT_ROSTER",
    "TRAINING_DEFAULTS",
    "RunConfig",
    "RunManager",
    "atomic_write_json",
    "build_run_id",
    "check_matrix_coverage",
    "collect_environment_info",
    "discover_run_dirs",
    "normalize_repo_url",
    "resolve_run_dir",
    "validate_and_aggregate",
    "validate_run_dir",
]
