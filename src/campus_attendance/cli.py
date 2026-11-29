"""Command-line entry point for the whole workflow."""

from __future__ import annotations

import argparse

from .config import load_config
from .logging_utils import get_logger
from .pipeline import run_all, run_clean, run_dashboard, run_features, run_generate, run_scale, run_train

LOGGER = get_logger(__name__)

STAGES = {
    "generate": lambda cfg: run_generate(cfg),
    "clean": lambda cfg: run_clean(cfg),
    "features": lambda cfg: run_features(cfg),
    "train": lambda cfg: run_train(cfg),
    "dashboard": lambda cfg: run_dashboard(cfg),
    "scale": lambda cfg: run_scale(cfg),
    "all": lambda cfg: run_all(cfg),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campus Attendance Intelligence pipeline")
    parser.add_argument("--stage", choices=list(STAGES), default="all", help="pipeline stage to execute")
    args = parser.parse_args(argv)
    cfg = load_config()
    STAGES[args.stage](cfg)
    LOGGER.info("stage '%s' finished successfully", args.stage)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
