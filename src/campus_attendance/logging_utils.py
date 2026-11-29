"""Consistent logging for pipeline runs.

Every stage logs to the console *and* to ``reports/pipeline.log`` so that a run
can be audited after the fact (a Session 45 requirement: production code needs
logging and monitoring, not just print statements).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from .config import PROJECT_ROOT

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger("campus_attendance")
    root.setLevel(logging.INFO)
    root.propagate = False

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    root.addHandler(console)

    log_dir = PROJECT_ROOT / "reports"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        root.addHandler(file_handler)
    except OSError:  # pragma: no cover - read-only filesystems
        root.warning("Could not open reports/pipeline.log for writing.")

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger with console + file handlers."""
    _configure_root()
    short = name.split(".")[-1]
    return logging.getLogger(f"campus_attendance.{short}")


def banner(logger: logging.Logger, title: str) -> None:
    """Log a visual stage separator."""
    logger.info("=" * 74)
    logger.info(title)
    logger.info("=" * 74)


def configure_file_logging(path: Path) -> None:
    """Attach an additional file handler (used by the CLI ``--log-file`` flag)."""
    logger = logging.getLogger("campus_attendance")
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    logger.addHandler(handler)
