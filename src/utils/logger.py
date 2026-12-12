"""
Clean, scientific console and file logging utility for NCKH_TS (SPEC-009).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Union


def close_logger_handlers(logger: logging.Logger) -> None:
    """Close and detach all handlers safely (prevents Windows file locks)."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)


def setup_logger(
    log_file_path: Optional[Union[str, Path]] = None,
    logger_name: str = "nckh_ts",
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """
    Setup clean, scientific console and file logging.
    Strictly standard formatting, no emojis or redundant decorative text.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False
    close_logger_handlers(logger)

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file_path:
        path_str = str(log_file_path)
        parent = os.path.dirname(path_str)
        if parent:
            os.makedirs(parent, exist_ok=True)
        file_handler = logging.FileHandler(path_str, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
