"""Four-page Streamlit dashboard for the campus early-warning system.

Run with::

    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_attendance.config import load_config  # noqa: E402

cfg = load_config()
st.set_page_config(page_title="Campus Attendance Intelligence", layout="wide")


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(cfg.path("processed") / "modeling_dataset.parquet")
    scored = pd.read_csv(cfg.path("processed") / "scored_students.csv", dtype={"student_id": str})
    return frame, scored


frame, scored = load_data()
target = str(cfg.target)

st.sidebar.title("Campus Attendance")
page = st.sidebar.radio(
    "Navigate",
    ["Executive overview", "Segments and risk", "Risk drivers", "Data quality"],
)
st.sidebar.caption("100% synthetic data · seed 42 · cutoff " + cfg.cutoff_date)

if page == "Executive overview":
    st.title("Executive overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Students scored", f"{len(frame):,}")
    col2.metric("At-risk base rate", f"{frame[target].mean():.1%}")
    col3.metric("High-priority students", f"{(scored['risk_band'] == 'High').sum():,}")
    col4.metric("Mean 90-day attendance", f"{frame['attendance_rate_90d'].mean():.1%}")

    left, right = st.columns(2)
    with left:
        balance = frame[target].value_counts().sort_index().rename(index={0: "On track", 1: "At risk"})
        st.plotly_chart(
            px.bar(x=balance.index, y=balance.values, title="One in six students needs early support",
                   labels={"x": "Cohort", "y": "Students"}, color=balance.index),
            width="stretch",
        )
    with right:
        program = frame.groupby("program")[target].mean().sort_values(ascending=False).reset_index()
        st.plotly_chart(
            px.bar(program, x="program", y=target, title="Risk varies by programme",
                   labels={target: "At-risk rate", "program": "Programme"}),
            width="stretch",
        )
    st.subheader("Attendance by enrollment cohort")
    cohort = frame.copy()
    cohort["month"] = pd.to_datetime(cohort["enrollment_date"]).dt.to_period("M").astype(str)
    pivot = cohort.groupby(["month", "year_of_study"])["attendance_rate_90d"].mean().reset_index()
    st.plotly_chart(
        px.density_heatmap(pivot, x="month", y="year_of_study", z="attendance_rate_90d",
                           title="Recent cohorts show weaker attendance", color_continuous_scale="YlGnBu"),
        width="stretch",
    )

elif page == "Segments and risk":
    st.title("Student segments and priority queue")
    left, right = st.columns([1, 2])
    with left:
        bands = scored["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        st.plotly_chart(
            px.bar(x=bands.index, y=bands.values, title="Advisor outreach queue",
                   labels={"x": "Risk band", "y": "Students"}, color=bands.index),
            width="stretch",
        )
        st.dataframe(scored.head(12), width="stretch")
    with right:
        sample = frame.sample(min(1500, len(frame)), random_state=cfg.seed)
        st.plotly_chart(
            px.scatter(sample, x="avg_marks", y="attendance_rate_90d", color=target,
                       title="Low marks and attendance cluster in the at-risk group",
                       labels={"avg_marks": "Average marks", "attendance_rate_90d": "90-day attendance"},
                       hover_data=["program"], opacity=0.55),
            width="stretch",
        )

elif page == "Risk drivers":
    st.title("What drives the early-warning score?")
    importance_path = cfg.path("reports") / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path).head(12).sort_values("importance_mean")
        st.plotly_chart(
            px.bar(
                importance,
                x="importance_mean",
                y="feature",
                orientation="h",
                title="Recent activity matters more than demographics",
                labels={"importance_mean": "PR-AUC drop when shuffled"},
            ),
            width="stretch",
        )
    else:
        st.info("Run the train stage to generate feature importance.")
    lift_path = cfg.path("reports") / "campus_attendance_lift.csv"
    if lift_path.exists():
        lift = pd.read_csv(lift_path)
        st.plotly_chart(
            px.line(lift, x="decile", y="cumulative_capture", markers=True,
                    title="Top deciles capture most at-risk students",
                    labels={"decile": "Risk decile", "cumulative_capture": "Cumulative capture"}),
            width="stretch",
        )

else:
    st.title("Can we trust the inputs?")
    clean_path = cfg.path("reports") / "data_quality_clean.json"
    if clean_path.exists():
        import json

        summary = json.loads(clean_path.read_text(encoding="utf-8"))["summary"]
        for key, value in summary.items():
            st.metric(key.replace("_", " ").title(), value)
    else:
        st.info("Run the clean stage to generate validation evidence.")
    missing = frame.isna().mean().sort_values(ascending=False).head(12)
    st.plotly_chart(
        px.bar(x=missing.values, y=missing.index, orientation="h",
               title="Missingness after cleaning", labels={"x": "Share missing", "y": "Feature"}),
        width="stretch",
    )
    st.caption("Post-outcome fields are excluded by an assertion in features/build.py.")
