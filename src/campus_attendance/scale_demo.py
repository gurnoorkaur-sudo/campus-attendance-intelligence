"""Honest Dask scaling demonstration (Unit 4, Session 45).

The dataset is small enough for pandas, so Dask is slower here. The point of the
demo is the lazy API, partition bounds and exact equivalence - not a fictional
speed-up.
"""

from __future__ import annotations

from time import perf_counter

import dask.dataframe as dd
import pandas as pd

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def run_scale_demo(cfg: Config | None = None) -> pd.DataFrame:
    """Compare pandas and Dask group-bys on the raw attendance log."""
    cfg = cfg or load_config()
    path = cfg.path("raw") / "attendance_events.csv"

    start = perf_counter()
    pandas_counts = pd.read_csv(path, usecols=["status", "student_id"]).groupby("status").size().sort_index()
    pandas_seconds = perf_counter() - start

    start = perf_counter()
    lazy = dd.read_csv(path, usecols=["status", "student_id"])
    partitions = lazy.npartitions
    dask_counts = lazy.groupby("status").size().compute().sort_index()
    dask_seconds = perf_counter() - start

    # Dask returns a pyarrow-backed string index; pandas reads object. Normalise
    # the index before comparing so the check tests counts, not dtype trivia.
    pandas_counts.index = pandas_counts.index.astype(str)
    dask_counts.index = dask_counts.index.astype(str)
    pd.testing.assert_series_equal(pandas_counts.astype("int64"), dask_counts.astype("int64"))

    table = pd.DataFrame(
        [
            {"engine": "pandas", "seconds": round(pandas_seconds, 3), "partitions": 1, "equivalent": True},
            {"engine": "dask", "seconds": round(dask_seconds, 3), "partitions": partitions, "equivalent": True},
        ]
    )
    table.to_csv(cfg.path("reports", create=True) / "scale_benchmark.csv", index=False)
    LOGGER.info(
        "scale demo: pandas %.3fs, dask %.3fs (%d partitions), results identical",
        pandas_seconds, dask_seconds, partitions,
    )
    return table
