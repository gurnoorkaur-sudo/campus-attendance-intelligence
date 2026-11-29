"""Declarative data-quality validation (Unit 1, Session 7).

The rule set lives in ``conf/schema.yaml`` so that the same contract can be
checked in a notebook, in CI and inside the production CLI. Each rule produces
a :class:`RuleResult`; results roll up into a :class:`ValidationReport` that can
be rendered as a table or a standalone HTML page.

Rule kinds
----------
``required``  column must have no nulls
``unique``    column must have no duplicated values
``dtype``     column must be string / numeric / datetime / boolean
``pattern``   non-null values must match a regular expression
``allowed``   non-null values must come from a fixed vocabulary
``min``/``max`` numeric bounds (inclusive)
``expr``      arbitrary ``DataFrame.eval`` expression that must be true
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .logging_utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class RuleResult:
    table: str
    rule: str
    kind: str
    severity: str
    failures: int
    total: int
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.failures == 0

    @property
    def failure_rate(self) -> float:
        return 0.0 if self.total == 0 else self.failures / self.total

    def as_row(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "rule": self.rule,
            "kind": self.kind,
            "severity": self.severity,
            "status": "PASS" if self.passed else "FAIL",
            "failures": self.failures,
            "total": self.total,
            "failure_rate_pct": round(100 * self.failure_rate, 3),
            "detail": self.detail,
        }


@dataclass
class ValidationReport:
    results: list[RuleResult] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # -- roll-ups ---------------------------------------------------------
    @property
    def errors(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.severity == "error"]

    @property
    def warnings(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return 100 * sum(r.passed for r in self.results) / len(self.results)

    def add(self, result: RuleResult) -> None:
        self.results.append(result)

    def extend(self, results: list[RuleResult]) -> None:
        self.results.extend(results)

    def to_frame(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame(columns=["table", "rule", "kind", "severity", "status", "failures", "total"])
        return pd.DataFrame([r.as_row() for r in self.results])

    def failures(self) -> pd.DataFrame:
        frame = self.to_frame()
        if frame.empty:
            return frame
        return frame[frame["status"] == "FAIL"].reset_index(drop=True)

    def summary(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "rules": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "failed_errors": len(self.errors),
            "failed_warnings": len(self.warnings),
            "pass_rate_pct": round(self.pass_rate, 2),
            "status": "PASS" if self.passed else "FAIL",
        }

    # -- renderers --------------------------------------------------------
    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": self.summary(), "results": [r.as_row() for r in self.results]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def to_html(self, path: str | Path, title: str = "Data quality report") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = self.summary()
        rows = []
        for result in self.results:
            css = "pass" if result.passed else ("error" if result.severity == "error" else "warn")
            rows.append(
                "<tr class='{css}'><td>{table}</td><td>{rule}</td><td>{kind}</td>"
                "<td>{severity}</td><td>{status}</td><td class='num'>{failures}</td>"
                "<td class='num'>{total}</td><td>{detail}</td></tr>".format(
                    css=css,
                    table=html.escape(result.table),
                    rule=html.escape(result.rule),
                    kind=html.escape(result.kind),
                    severity=html.escape(result.severity),
                    status="PASS" if result.passed else "FAIL",
                    failures=result.failures,
                    total=result.total,
                    detail=html.escape(result.detail),
                )
            )

        document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  :root {{ --navy:#042148; --ok:#1f8a70; --warn:#e9a227; --bad:#c0392b; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin:0; background:#f5f7fa; color:#1b2430; }}
  header {{ background:var(--navy); color:#fff; padding:28px 36px; }}
  header h1 {{ margin:0 0 6px; font-size:24px; }}
  header p {{ margin:0; opacity:.8; font-size:13px; }}
  .wrap {{ padding:24px 36px 48px; }}
  .cards {{ display:flex; gap:16px; flex-wrap:wrap; margin-bottom:24px; }}
  .card {{ background:#fff; border-radius:10px; padding:16px 20px; min-width:150px;
           box-shadow:0 1px 3px rgba(16,24,40,.08); }}
  .card .k {{ font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:#667085; }}
  .card .v {{ font-size:26px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:10px; overflow:hidden;
           box-shadow:0 1px 3px rgba(16,24,40,.08); font-size:13px; }}
  th {{ background:#eef2f7; text-align:left; padding:10px 12px; font-size:12px;
        text-transform:uppercase; letter-spacing:.04em; color:#475467; }}
  td {{ padding:9px 12px; border-top:1px solid #eef2f7; vertical-align:top; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.error td:nth-child(5) {{ color:var(--bad); font-weight:700; }}
  tr.warn  td:nth-child(5) {{ color:var(--warn); font-weight:700; }}
  tr.pass  td:nth-child(5) {{ color:var(--ok); }}
</style></head>
<body>
<header><h1>{html.escape(title)}</h1>
<p>Campus Attendance generated dataset &middot; generated {summary['generated_at']}</p></header>
<div class="wrap">
  <div class="cards">
    <div class="card"><div class="k">Overall</div><div class="v">{summary['status']}</div></div>
    <div class="card"><div class="k">Rules</div><div class="v">{summary['rules']}</div></div>
    <div class="card"><div class="k">Passed</div><div class="v">{summary['passed']}</div></div>
    <div class="card"><div class="k">Error failures</div><div class="v">{summary['failed_errors']}</div></div>
    <div class="card"><div class="k">Warnings</div><div class="v">{summary['failed_warnings']}</div></div>
    <div class="card"><div class="k">Pass rate</div><div class="v">{summary['pass_rate_pct']}%</div></div>
  </div>
  <table><thead><tr><th>Table</th><th>Rule</th><th>Kind</th><th>Severity</th>
  <th>Status</th><th>Failures</th><th>Rows</th><th>Detail</th></tr></thead>
  <tbody>{''.join(rows)}</tbody></table>
</div></body></html>"""
        path.write_text(document, encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# Rule execution
# ---------------------------------------------------------------------------
def _dtype_ok(series: pd.Series, expected: str) -> bool:
    if expected == "numeric":
        return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if expected == "datetime":
        return pd.api.types.is_datetime64_any_dtype(series)
    if expected == "boolean":
        return pd.api.types.is_bool_dtype(series)
    if expected == "string":
        return pd.api.types.is_string_dtype(series) or series.dtype == object
    return False


def validate_table(
    frame: pd.DataFrame,
    spec: dict[str, Any],
    table: str,
    params: dict[str, Any] | None = None,
) -> list[RuleResult]:
    """Execute every column and row rule for one table."""
    params = params or {}
    results: list[RuleResult] = []
    total = len(frame)

    for column, rules in (spec.get("columns") or {}).items():
        if column not in frame.columns:
            results.append(
                RuleResult(table, f"column_present::{column}", "required", "error", total, total,
                           "column missing from frame")
            )
            continue
        series = frame[column]
        severity = rules.get("severity", "error")

        if rules.get("required"):
            nulls = int(series.isna().sum())
            results.append(
                RuleResult(table, f"required::{column}", "required", severity, nulls, total,
                           "no null values" if nulls == 0 else "null values present")
            )

        if rules.get("unique"):
            duplicates = int(series.dropna().duplicated().sum())
            results.append(
                RuleResult(table, f"unique::{column}", "unique", severity, duplicates,
                           int(series.notna().sum()),
                           "all business keys unique" if duplicates == 0 else "duplicated business keys")
            )

        if "dtype" in rules:
            ok = _dtype_ok(series, rules["dtype"])
            results.append(
                RuleResult(table, f"dtype::{column}", "dtype", severity, 0 if ok else total, total,
                           f"{rules['dtype']} as expected" if ok else f"expected {rules['dtype']}, found {series.dtype}")
            )

        if "pattern" in rules:
            non_null = series.dropna().astype("string")
            bad = int((~non_null.str.match(str(rules["pattern"]), na=False)).sum())
            results.append(
                RuleResult(table, f"pattern::{column}", "pattern", severity, bad,
                           int(non_null.size),
                           "all values match" if bad == 0 else f"does not match {rules['pattern']}")
            )

        if "allowed" in rules:
            non_null = series.dropna().astype("string")
            allowed = {str(v) for v in rules["allowed"]}
            bad = int((~non_null.isin(allowed)).sum())
            results.append(
                RuleResult(table, f"allowed::{column}", "allowed", severity, bad,
                           int(non_null.size),
                           "vocabulary respected" if bad == 0 else "values outside the approved vocabulary")
            )

        if "min" in rules or "max" in rules:
            numeric = pd.to_numeric(series, errors="coerce")
            lower = rules.get("min")
            upper = rules.get("max")
            bad = 0
            if lower is not None:
                bad += int((numeric < float(lower)).sum())
            if upper is not None:
                bad += int((numeric > float(upper)).sum())
            results.append(
                RuleResult(table, f"range::{column}", "range", severity, bad,
                           int(numeric.notna().sum()),
                           "within bounds" if bad == 0 else f"outside [{lower}, {upper}]")
            )

    for rule in spec.get("rules") or []:
        name = rule.get("name", "unnamed")
        expression = rule["expr"]
        severity = rule.get("severity", "error")
        try:
            outcome = frame.eval(expression, local_dict=params, engine="python")
            if isinstance(outcome, pd.Series):
                outcome = outcome.fillna(False).astype(bool)
            else:
                outcome = pd.Series(bool(outcome), index=frame.index)
            failures = int((~outcome).sum())
        except Exception as error:  # pragma: no cover - invalid expressions
            results.append(RuleResult(table, name, "expr", "error", total, total, f"rule error: {error}"))
            continue
        results.append(
            RuleResult(
                table,
                name,
                "expr",
                severity,
                failures,
                total,
                rule.get("description", expression) if failures else "business rule satisfied",
            )
        )

    return results


def run_validation(
    tables: dict[str, pd.DataFrame],
    schema_path: str | Path,
    params: dict[str, Any] | None = None,
) -> ValidationReport:
    """Validate a set of tables against the YAML contract."""
    schema = yaml.safe_load(Path(schema_path).read_text(encoding="utf-8"))
    report = ValidationReport()
    for table, spec in (schema.get("tables") or {}).items():
        if table not in tables:
            report.add(RuleResult(table, "table_present", "required", "error", 1, 1, "table not supplied"))
            continue
        results = validate_table(tables[table], spec, table, params)
        report.extend(results)
        passed = sum(r.passed for r in results)
        LOGGER.info("validated %-16s %d/%d rules passed", table, passed, len(results))
    return report


def check_referential_integrity(
    child: pd.DataFrame,
    parent: pd.DataFrame,
    child_key: str,
    parent_key: str,
    child_name: str,
    parent_name: str,
) -> RuleResult:
    """Ensure every foreign key exists in the parent table."""
    orphan = int((~child[child_key].isin(parent[parent_key])).sum())
    return RuleResult(
        table=child_name,
        rule=f"fk::{child_key}->{parent_name}.{parent_key}",
        kind="referential",
        severity="error",
        failures=orphan,
        total=len(child),
        detail="rows referencing a non-existent parent",
    )


def check_date_bounds(
    frame: pd.DataFrame,
    column: str,
    lower: pd.Timestamp,
    upper: pd.Timestamp,
    table: str,
) -> RuleResult:
    """Ensure timestamps fall inside the expected observation window."""
    values = pd.to_datetime(frame[column], errors="coerce")
    outside = int(((values < lower) | (values > upper)).sum())
    return RuleResult(
        table=table,
        rule=f"window::{column}",
        kind="range",
        severity="warning",
        failures=outside,
        total=len(frame),
        detail=f"outside [{lower.date()}, {upper.date()}]",
    )
