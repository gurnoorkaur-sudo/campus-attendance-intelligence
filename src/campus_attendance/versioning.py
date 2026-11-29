"""Lightweight data versioning (Unit 1, Session 11).

Full DVC is overkill for a single-machine capstone, but the *idea* matters: every
dataset gets a content hash, a row count, a schema snapshot and the code version
that produced it. Manifests are written to ``data/manifests`` and compared
between runs, which is what makes "did the data change?" answerable.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .config import PROJECT_ROOT, Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream a file through SHA-256 without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Content hash of a DataFrame (values + column order, index ignored)."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    digest = hashlib.sha256()
    digest.update(hashed.tobytes())
    digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return "unknown"


def describe_dataset(name: str, dataset: pd.DataFrame | str | Path) -> dict[str, Any]:
    """Build the manifest entry for one dataset."""
    if isinstance(dataset, pd.DataFrame):
        return {
            "name": name,
            "rows": int(len(dataset)),
            "columns": int(dataset.shape[1]),
            "hash": frame_fingerprint(dataset),
            "column_names": list(map(str, dataset.columns)),
            "dtypes": {str(c): str(t) for c, t in dataset.dtypes.items()},
            "missing_cells": int(dataset.isna().sum().sum()),
            "source": "in-memory",
        }

    path = Path(dataset)
    try:
        display_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_path = path.name
    entry: dict[str, Any] = {
        "name": name,
        "path": display_path,
        "bytes": path.stat().st_size if path.exists() else 0,
        "hash": sha256_file(path) if path.exists() else "missing",
        "source": "file",
    }
    if path.suffix.lower() == ".csv" and path.exists():
        try:
            sample = pd.read_csv(path, nrows=5)
            entry["column_names"] = list(map(str, sample.columns))
        except Exception:  # pragma: no cover - malformed csv
            pass
    return entry


def build_manifest(
    datasets: dict[str, pd.DataFrame | str | Path],
    stage: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a manifest document for a pipeline stage."""
    return {
        "project": "Campus Attendance Intelligence",
        "stage": stage,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "package_version": __version__,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "params": params or {},
        "datasets": {name: describe_dataset(name, data) for name, data in datasets.items()},
    }


def write_manifest(manifest: dict[str, Any], cfg: Config | None = None) -> Path:
    """Persist a manifest and refresh the ``latest_<stage>.json`` pointer."""
    cfg = cfg or load_config()
    directory = cfg.path("manifests", create=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stage = manifest["stage"]
    versioned = directory / f"{stage}_{stamp}.json"
    versioned.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (directory / f"latest_{stage}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("manifest written: %s", versioned.name)
    return versioned


def load_manifest(stage: str, cfg: Config | None = None) -> dict[str, Any] | None:
    cfg = cfg or load_config()
    path = cfg.path("manifests") / f"latest_{stage}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(
    datasets: dict[str, pd.DataFrame | str | Path],
    stage: str,
    cfg: Config | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build, persist and return a manifest in one call."""
    cfg = cfg or load_config()
    manifest = build_manifest(datasets, stage, params)
    write_manifest(manifest, cfg)
    return manifest


def manifest_to_frame(manifest: dict[str, Any]) -> pd.DataFrame:
    """Flatten a manifest's dataset entries into a readable table."""
    rows = []
    for name, entry in manifest.get("datasets", {}).items():
        rows.append(
            {
                "dataset": name,
                "rows": entry.get("rows", "-"),
                "columns": entry.get("columns", "-"),
                "bytes": entry.get("bytes", "-"),
                "hash": str(entry.get("hash", ""))[:12],
            }
        )
    return pd.DataFrame(rows)


def diff_manifests(previous: dict[str, Any], current: dict[str, Any]) -> pd.DataFrame:
    """Compare two manifests: added, removed, modified or unchanged datasets."""
    old = previous.get("datasets", {})
    new = current.get("datasets", {})
    rows = []
    for name in sorted(set(old) | set(new)):
        if name not in old:
            rows.append({"dataset": name, "change": "added", "rows_before": 0, "rows_after": new[name].get("rows", "-")})
        elif name not in new:
            rows.append({"dataset": name, "change": "removed", "rows_before": old[name].get("rows", "-"), "rows_after": 0})
        elif old[name].get("hash") != new[name].get("hash"):
            rows.append(
                {
                    "dataset": name,
                    "change": "modified",
                    "rows_before": old[name].get("rows", "-"),
                    "rows_after": new[name].get("rows", "-"),
                }
            )
        else:
            rows.append(
                {
                    "dataset": name,
                    "change": "unchanged",
                    "rows_before": old[name].get("rows", "-"),
                    "rows_after": new[name].get("rows", "-"),
                }
            )
    return pd.DataFrame(rows)
