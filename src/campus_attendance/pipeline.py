"""Stage functions behind the one-command CLI and the evidence notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import acquire, clean, dashboard_export, eda, generate_data, scale_demo, train, warehouse
from .config import Config, load_config
from .features.build import build_feature_table, feature_dictionary
from .logging_utils import banner, get_logger
from .registry import load_pipeline, score_customers, score_summary
from .validate import run_validation

LOGGER = get_logger(__name__)

CLEAN_TABLES = ["students", "courses", "attendance_events", "lms_sessions", "counseling_notes", "exam_marks"]


def _validation_params(cfg: Config) -> dict[str, Any]:
    cutoff = pd.Timestamp(cfg.cutoff_date)
    return {
        "cutoff": cutoff,
        "horizon": cutoff + pd.Timedelta(days=int(cfg.get("project.label_window_days", 30))),
        "launch": pd.Timestamp(cfg.get("project.launch_date", "2023-06-01")),
    }


def run_generate(cfg: Config | None = None) -> dict[str, Path]:
    """Generate all synthetic raw extracts and a raw manifest."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 1 | generate synthetic data")
    from .versioning import snapshot

    paths = generate_data.generate(cfg)
    raw_frames = {
        name: path for name, path in paths.items() if name != "ground_truth"
    }
    snapshot(raw_frames, "raw", cfg, params={"seed": cfg.seed, "n_students": cfg.get("project.n_students")})
    return paths


def run_clean(cfg: Config | None = None, *, use_api: bool = True) -> dict[str, Any]:
    """Acquire, validate, clean, revalidate and warehouse the raw extracts."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 2 | acquire, validate and clean")
    from .versioning import snapshot

    tables = acquire.acquire_all(cfg, use_api=use_api)
    params = _validation_params(cfg)
    raw_report = run_validation(tables, cfg.root / "conf" / "schema.yaml", params)
    raw_report.to_json(cfg.path("reports", create=True) / "data_quality_raw.json")
    raw_report.to_html(cfg.path("reports", create=True) / "data_quality_raw.html", "Raw data quality")
    LOGGER.info("raw validation: %s", raw_report.summary())

    cleaned, log = clean.clean_all(tables, cfg)
    log.to_csv(cfg.path("reports", create=True) / "cleaning_log.csv")

    clean_report = run_validation(cleaned, cfg.root / "conf" / "schema.yaml", params)
    clean_report.to_json(cfg.path("reports", create=True) / "data_quality_clean.json")
    clean_report.to_html(cfg.path("reports", create=True) / "data_quality_clean.html", "Clean data quality")
    LOGGER.info("clean validation: %s", clean_report.summary())
    if bool(cfg.get("validation.fail_on_error", True)) and not clean_report.passed:
        raise RuntimeError(f"Clean data failed validation: {clean_report.failures().to_dict(orient='records')}")

    for name, frame in cleaned.items():
        frame.to_parquet(cfg.path("interim", create=True) / f"{name}_clean.parquet", index=False)
    warehouse_path = warehouse.write_warehouse(cleaned, cfg)
    warehouse.warehouse_inventory(warehouse_path, cfg).to_csv(
        cfg.path("reports", create=True) / "warehouse_tables.csv", index=False
    )
    eda.automated_profile(tables, cfg)
    snapshot(cleaned, "clean", cfg, params={"raw_validation": raw_report.summary(), "clean_validation": clean_report.summary()})
    return {
        "raw_report": raw_report, "clean_report": clean_report, "log": log,
        "tables": cleaned, "warehouse": warehouse_path,
    }


def run_features(cfg: Config | None = None) -> pd.DataFrame:
    """Build the leakage-safe modelling table and feature dictionary."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 3 | engineer features and label")
    from .versioning import snapshot

    interim = cfg.path("interim")
    events = pd.read_parquet(interim / "attendance_events_clean.parquet")
    notes = pd.read_parquet(interim / "counseling_notes_clean.parquet")
    base = warehouse.build_student_base(cfg)
    frame = build_feature_table(base, events, notes, cfg)
    eda.plot_eda(frame, cfg)

    frame.to_parquet(cfg.path("processed", create=True) / "modeling_dataset.parquet", index=False)
    feature_dictionary().to_csv(cfg.path("processed", create=True) / "feature_dictionary.csv", index=False)
    label_summary = {
        "rows": int(len(frame)),
        "at_risk": int(frame[str(cfg.target)].sum()),
        "base_rate": float(frame[str(cfg.target)].mean()),
        "cutoff": cfg.cutoff_date,
        "label_window_days": cfg.get("project.label_window_days"),
    }
    (cfg.path("processed", create=True) / "label_summary.json").write_text(
        json.dumps(label_summary, indent=2), encoding="utf-8"
    )
    snapshot({"modeling_dataset": frame}, "features", cfg, params=label_summary)
    return frame


def run_train(cfg: Config | None = None) -> dict[str, Any]:
    """Train candidates, select a champion and export the scoring pipeline."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 4 | train, evaluate and track")
    frame = pd.read_parquet(cfg.path("processed") / "modeling_dataset.parquet")
    result = train.train_and_evaluate(frame, cfg)
    from .versioning import snapshot

    snapshot(
        {"champion": cfg.path("models") / "attendance_pipeline.joblib"},
        "model",
        cfg,
        params={"champion": result["champion"], "metrics": result["metrics"]},
    )
    return result


def run_dashboard(cfg: Config | None = None) -> Path:
    """Score the full cohort and export the self-contained dashboard."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 5 | score cohort and export dashboard")
    frame = pd.read_parquet(cfg.path("processed") / "modeling_dataset.parquet")
    pipeline = load_pipeline(cfg=cfg)
    scored = score_customers(frame, pipeline, cfg)
    scored.to_csv(cfg.path("processed", create=True) / "scored_students.csv", index=False)
    score_summary(scored).to_csv(cfg.path("reports", create=True) / "risk_bands.csv", index=False)
    target = dashboard_export.build_static_dashboard(frame, scored, cfg)
    LOGGER.info("dashboard exported: %s", target.name)
    return target


def run_scale(cfg: Config | None = None) -> pd.DataFrame:
    """Run the Dask/pandas equivalence benchmark."""
    cfg = cfg or load_config()
    banner(LOGGER, "STAGE 6 | Dask scaling demonstration")
    return scale_demo.run_scale_demo(cfg)


def run_all(cfg: Config | None = None) -> dict[str, Any]:
    """Execute every stage in dependency order."""
    cfg = cfg or load_config()
    run_generate(cfg)
    run_clean(cfg)
    frame = run_features(cfg)
    result = run_train(cfg)
    run_dashboard(cfg)
    run_scale(cfg)
    banner(LOGGER, "PIPELINE COMPLETE")
    return {"features": frame.shape, "champion": result["champion"], "metrics": result["metrics"]}
