"""Local mock REST API serving the generated nested LMS payload.

Run with::

    uv run python -m uvicorn campus_attendance.api_server:app --port 8078

The endpoint is intentionally local: the capstone demonstrates REST ingestion
without depending on any external or real-world data source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query

from .config import PROJECT_ROOT, load_config

app = FastAPI(
    title="Campus Attendance Mock API",
    description="Generated, paginated nested LMS session records for the AML001 capstone.",
    version="1.0.0",
)

_cfg = load_config()
_DATA_FILE: Path = _cfg.path("raw") / "web_sessions.json"


def _records() -> list[dict[str, Any]]:
    if not _DATA_FILE.exists():
        return []
    return json.loads(_DATA_FILE.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "source": "generated", "project": "campus-attendance-intelligence"}


@app.get(_cfg.get("api.attendance_endpoint", "/api/v1/attendance"))
def attendance(
    page: int = Query(1, ge=1),
    size: int = Query(500, ge=1, le=5000),
) -> dict[str, Any]:
    records = _records()
    start = (page - 1) * size
    batch = records[start : start + size]
    return {
        "page": page,
        "size": size,
        "total": len(records),
        "records": batch,
        "has_more": start + size < len(records),
    }
