"""Automated profiling and finding-led exploratory analysis (Unit 2)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import Config, load_config
from .features.build import NUMERIC_FEATURES, SKEWED_FEATURES
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def automated_profile(tables: dict[str, pd.DataFrame], cfg: Config | None = None) -> Path:
    """Write a self-contained HTML profile of the raw extracts."""
    cfg = cfg or load_config()
    cards = []
    sections = []
    for name, frame in tables.items():
        missing = frame.isna().sum()
        cards.append(
            f"<div class='card'><div class='k'>{html.escape(name)}</div>"
            f"<div class='v'>{len(frame):,}</div><div class='m'>{frame.shape[1]} columns</div></div>"
        )
        rows = [
            f"<tr><td>{html.escape(str(column))}</td><td>{html.escape(str(dtype))}</td>"
            f"<td>{int(missing[column]):,}</td><td>{frame[column].nunique(dropna=True):,}</td></tr>"
            for column, dtype in frame.dtypes.items()
        ]
        sections.append(
            f"<h2>{html.escape(name)}</h2><table><thead><tr><th>Column</th><th>Dtype</th>"
            f"<th>Missing</th><th>Unique</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Campus Attendance - automated data profile</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; margin:0; background:#f5f7fa; color:#1b2430; }}
 header {{ background:#042148; color:white; padding:26px 36px; }}
 .wrap {{ padding:24px 36px 50px; }}
 .cards {{ display:flex; gap:14px; flex-wrap:wrap; margin-bottom:28px; }}
 .card {{ background:white; border-radius:10px; padding:16px 20px; min-width:160px; box-shadow:0 1px 3px #ccd; }}
 .k {{ text-transform:uppercase; font-size:11px; letter-spacing:.05em; color:#667085; }}
 .v {{ font-size:26px; font-weight:700; }}
 .m {{ font-size:12px; color:#667085; }}
 table {{ border-collapse:collapse; width:100%; background:white; font-size:13px; margin-bottom:28px; }}
 th {{ background:#eef2f7; text-align:left; padding:9px 11px; }}
 td {{ padding:8px 11px; border-top:1px solid #eef2f7; }}
 h2 {{ font-size:16px; margin-top:30px; }}
</style></head><body><header><h1>Automated data profile</h1>
<p>Campus Attendance Intelligence &middot; raw extracts</p></header>
<div class="wrap"><div class="cards">{''.join(cards)}</div>{''.join(sections)}</div></body></html>"""
    target = cfg.path("reports", create=True) / "eda_profile.html"
    target.write_text(document, encoding="utf-8")
    LOGGER.info("automated profile written: %s", target.name)
    return target


def compute_findings(frame: pd.DataFrame, cfg: Config | None = None) -> dict[str, Any]:
    """Produce the tables quoted in the notebook and dashboard."""
    cfg = cfg or load_config()
    target = str(cfg.target)
    numeric = [column for column in NUMERIC_FEATURES + SKEWED_FEATURES if column in frame.columns]
    correlations = (
        frame[numeric + [target]].corr(numeric_only=True)[target]
        .drop(target).sort_values().dropna()
    )
    program = (
        frame.groupby("program")
        .agg(students=("student_id", "size"), at_risk_rate=(target, "mean"),
             mean_attendance=("attendance_rate_90d", "mean"))
        .sort_values("at_risk_rate", ascending=False)
        .reset_index()
    )
    year = (
        frame.groupby("year_of_study")
        .agg(students=("student_id", "size"), at_risk_rate=(target, "mean"))
        .reset_index()
    )
    hostel = (
        frame.groupby("hostel_resident")
        .agg(students=("student_id", "size"), at_risk_rate=(target, "mean"))
        .reset_index()
    )
    frame = frame.copy()
    frame["enrollment_month"] = pd.to_datetime(frame["enrollment_date"]).dt.to_period("M").astype(str)
    cohort = (
        frame.groupby(["enrollment_month", "year_of_study"])
        .agg(students=("student_id", "size"), mean_attendance=("attendance_rate_90d", "mean"))
        .reset_index()
    )
    corr_frame = correlations.reset_index()
    corr_frame.columns = ["feature", "correlation_with_at_risk"]
    return {
        "overall_attendance_rate": float(frame["attendance_rate_180d"].mean()),
        "at_risk_rate": float(frame[target].mean()),
        "students": int(len(frame)),
        "program": program,
        "year": year,
        "hostel": hostel,
        "cohort": cohort,
        "correlations": corr_frame,
    }


def plot_eda(frame: pd.DataFrame, cfg: Config | None = None) -> dict[str, Path]:
    """Save five finding-led EDA figures."""
    cfg = cfg or load_config()
    figures = cfg.path("figures", create=True)
    findings = compute_findings(frame, cfg)
    target = str(cfg.target)
    paths: dict[str, Path] = {}

    figure, axis = plt.subplots(figsize=(5, 4))
    counts = frame[target].value_counts().sort_index()
    axis.bar(["On track", "At risk"], counts.values, color=["#1F8A70", "#C0392B"])
    axis.set(ylabel="Students", title=f"At-risk base rate is {100 * findings['at_risk_rate']:.1f}%")
    for index, value in enumerate(counts.values):
        axis.text(index, value, f"{value:,}", ha="center", va="bottom")
    figure.tight_layout()
    paths["target"] = figures / "eda_target_balance.png"
    figure.savefig(paths["target"], dpi=130)
    plt.close(figure)

    program = findings["program"]
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.barplot(data=program, x="program", y="at_risk_rate", color="#0070C0", ax=axis)
    axis.set(ylabel="At-risk rate", xlabel="", title="Commerce and Arts carry the highest risk")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    paths["program"] = figures / "eda_program_risk.png"
    figure.savefig(paths["program"], dpi=130)
    plt.close(figure)

    corr = findings["correlations"].head(12).iloc[::-1]
    figure, axis = plt.subplots(figsize=(6.5, 5))
    axis.barh(corr["feature"], corr["correlation_with_at_risk"], color="#7B4AB5")
    axis.axvline(0, color="#667085", lw=1)
    axis.set(xlabel="Correlation with at risk", title="Recent attendance and gaps dominate the signal")
    figure.tight_layout()
    paths["correlation"] = figures / "eda_correlations.png"
    figure.savefig(paths["correlation"], dpi=130)
    plt.close(figure)

    cohort = findings["cohort"]
    pivot = cohort.pivot(
        index="enrollment_month", columns="year_of_study", values="mean_attendance"
    ).astype(float)
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, annot=False, cmap="YlGnBu", ax=axis, cbar_kws={"label": "90-day attendance"})
    axis.set(title="Attendance is lowest in recent cohorts", xlabel="Year of study", ylabel="Enrollment month")
    figure.tight_layout()
    paths["cohort"] = figures / "eda_cohort_heatmap.png"
    figure.savefig(paths["cohort"], dpi=130)
    plt.close(figure)

    sample = frame.sample(min(1800, len(frame)), random_state=cfg.seed)
    figure, axis = plt.subplots(figsize=(6, 4.5))
    colors = np.where(sample[target] == 1, "#C0392B", "#1F8A70")
    axis.scatter(sample["avg_marks"], sample["attendance_rate_90d"], c=colors, alpha=0.35, s=16)
    axis.set(xlabel="Average internal marks", ylabel="90-day attendance rate", title="Marks and attendance move together")
    figure.tight_layout()
    paths["scatter"] = figures / "eda_marks_attendance.png"
    figure.savefig(paths["scatter"], dpi=130)
    plt.close(figure)

    LOGGER.info("EDA figures saved: %d", len(paths))
    return paths
