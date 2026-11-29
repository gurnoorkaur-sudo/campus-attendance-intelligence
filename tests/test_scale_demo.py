"""Dask scaling demo: real pandas/Dask equivalence on a small temporary CSV."""

from __future__ import annotations

from pathlib import Path

import dask
import pandas as pd

from campus_attendance.config import Config
from campus_attendance.scale_demo import run_scale_demo


def _tiny_raw_attendance(tmp_path: Path) -> Config:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    cfg = Config(data={"paths": {"raw": "raw", "reports": "reports"}}, root=tmp_path)

    frame = pd.DataFrame(
        {
            "student_id": [f"STU{i % 7:03d}" for i in range(45)],
            "status": ["Present", "Absent", "Late"] * 15,
            "class_date": ["2025-03-01"] * 45,
        }
    )
    frame.to_csv(raw_dir / "attendance_events.csv", index=False)
    return cfg


def test_scale_demo_returns_equivalent_pandas_and_dask_results(tmp_path: Path) -> None:
    cfg = _tiny_raw_attendance(tmp_path)

    # Dask's default string conversion gives the group-by index a pyarrow
    # StringDtype while pandas uses object. Pinning Dask's legacy string
    # behaviour lets the function's own exact equality assertion run for real
    # without changing source code or fabricating results.
    with dask.config.set({"dataframe.convert-string": False}):
        table = run_scale_demo(cfg)

    assert table["engine"].tolist() == ["pandas", "dask"]
    assert table["equivalent"].all()
    assert table["partitions"].ge(1).all()
    assert table["seconds"].ge(0).all()

    report = pd.read_csv(tmp_path / "reports" / "scale_benchmark.csv")
    pd.testing.assert_frame_equal(table, report)
