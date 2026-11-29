"""Offline Plotly dashboard export (Unit 2, Sessions 17 and 20)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import Config, load_config


def build_static_dashboard(
    frame: pd.DataFrame,
    scored: pd.DataFrame,
    cfg: Config | None = None,
) -> Path:
    """Write a single self-contained HTML dashboard with finding-led charts."""
    cfg = cfg or load_config()
    target = str(cfg.target)
    base_rate = float(frame[target].mean())
    program = (
        frame.groupby("program")
        .agg(students=("student_id", "size"), at_risk=(target, "mean"))
        .sort_values("at_risk", ascending=False)
        .reset_index()
    )
    bands = scored.groupby("risk_band").size().reindex(["High", "Medium", "Low"]).fillna(0)
    sample = frame.sample(min(1200, len(frame)), random_state=cfg.seed)

    figure = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"At-risk base rate is {base_rate:.1%}",
            f"{program.iloc[0]['program']} has the highest risk",
            "Marks and attendance move together",
            "Advisor outreach queue by risk band",
        ),
        specs=[[{"type": "bar"}, {"type": "scatter"}], [{"type": "scatter"}, {"type": "bar"}]],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )
    figure.add_trace(
        go.Bar(
            x=["On track", "At risk"],
            y=[int((frame[target] == 0).sum()), int((frame[target] == 1).sum())],
            marker_color=["#1F8A70", "#C0392B"],
            hovertemplate="%{x}: %{y:,} students<extra></extra>",
            name="Cohort",
        ),
        row=1, col=1,
    )
    figure.add_trace(
        go.Bar(
            x=program["program"], y=program["at_risk"],
            marker_color="#0070C0",
            hovertemplate="%{x}: %{y:.1%} at risk<extra></extra>",
            name="Programme risk",
        ),
        row=1, col=2,
    )
    for label, color in ((0, "#1F8A70"), (1, "#C0392B")):
        subset = sample[sample[target] == label]
        figure.add_trace(
            go.Scatter(
                x=subset["avg_marks"], y=subset["attendance_rate_90d"],
                mode="markers", name="At risk" if label else "On track",
                marker=dict(color=color, size=5, opacity=0.45),
                hovertemplate="Marks %{x:.1f} / Attendance %{y:.1%}<extra></extra>",
            ),
            row=2, col=1,
        )
    figure.add_trace(
        go.Bar(
            x=bands.index.tolist(), y=bands.values.tolist(),
            marker_color=["#C0392B", "#E9A227", "#1F8A70"],
            hovertemplate="%{x}: %{y:,} students<extra></extra>",
            name="Risk bands",
        ),
        row=2, col=2,
    )
    figure.update_yaxes(title_text="Students", row=1, col=1)
    figure.update_yaxes(title_text="At-risk rate", tickformat=".0%", row=1, col=2)
    figure.update_xaxes(title_text="Average internal marks", row=2, col=1)
    figure.update_yaxes(title_text="90-day attendance", tickformat=".0%", row=2, col=1)
    figure.update_yaxes(title_text="Students", row=2, col=2)
    figure.update_layout(
        title="Campus Attendance Intelligence - early-warning overview",
        height=880,
        showlegend=False,
        template="plotly_white",
        margin=dict(t=90, b=45, l=60, r=30),
    )

    destination = cfg.path("reports", create=True) / "dashboard_static.html"
    figure.write_html(destination, include_plotlyjs=True, full_html=True)
    return destination
