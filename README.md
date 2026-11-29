# Campus Attendance Intelligence

End-to-end synthetic early-warning system that predicts which students are likely to fall below **75% attendance in the next 30 days**.

> **All data is 100% synthetic and generated locally from seed 42.** No real student, institution, attendance record, mark, advising note or LMS event is used. The mock REST API serves generated records only.

**Repository:** <https://github.com/gurnoorkaur-sudo/campus-attendance-intelligence>  
**Capstone report:** [DOCX](docs/Campus_Attendance_Capstone_Report.docx) · [PDF](docs/Campus_Attendance_Capstone_Report.pdf) · [source](docs/capstone_report.md)

---

## 1. Business question

Campus advisors need a weekly ranked list of students to contact before attendance drops below the institutional threshold. The project turns six raw data sources into a scored student table, an explainable model artifact and a four-page dashboard.

| Item | Value |
|---|---|
| Prediction cutoff | `2025-03-31` |
| Outcome window | 30 days |
| Target | `at_risk = 1` when projected attendance is below 75% |
| Students | 5,000 |
| At-risk base rate | 15.5% |
| Primary metric | PR-AUC |
| Random seed | 42 |

---

## 2. Quick start

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/gurnoorkaur-sudo/campus-attendance-intelligence.git
cd campus-attendance-intelligence
uv sync --extra dev
uv run python -m campus_attendance.cli --stage all
uv run python -m pytest
```

The full run generates data, ingests it, validates and cleans it, builds features, trains and tracks models, renders dashboards and runs the Dask comparison. Expected runtime is a few minutes on a standard laptop.

### Stage-by-stage execution

```powershell
uv run python -m campus_attendance.cli --stage generate
uv run python -m campus_attendance.cli --stage acquire
uv run python -m campus_attendance.cli --stage clean
uv run python -m campus_attendance.cli --stage features
uv run python -m campus_attendance.cli --stage train
uv run python -m campus_attendance.cli --stage dashboard
uv run python -m campus_attendance.cli --stage scale
```

### Optional mock API

The acquisition loader tries the mock endpoint first and falls back to the local JSON dump when the server is not running. To exercise the REST path:

```powershell
uv run uvicorn campus_attendance.api_server:app --app-dir src --port 8000
uv run python -m campus_attendance.cli --stage acquire
```

Endpoint: `GET /api/v1/attendance` · Health check: `GET /health`.

---

## 3. Architecture

```text
Synthetic generators (seed 42)
        |
        +-- CSV / nested JSON --> mock REST API (with local fallback)
                                  |
                                  v
                       schema validation (101 rules)
                                  |
                                  v
                     deterministic cleaning + action log
                                  |
                                  v
                       SQLite warehouse (6 tables)
                                  |
                                  v
              cutoff-safe features + 30-day label (62 inputs)
                                  |
                    +-------------+-------------+
                    |                           |
          fold-local preprocessing      EDA figures / profiles
          + SMOTE + 3 estimators                 |
                    |                           |
                    v                           v
             MLflow trials + registry     Streamlit / Plotly dashboards
                    |
                    v
         champion pipeline + scored students + model card
```

### Source modules

| Module | Responsibility |
|---|---|
| `generate_data.py` | Reproducible synthetic records and seeded defects |
| `api_server.py` | FastAPI mock attendance endpoint |
| `acquire.py` | REST ingestion, JSON fallback and source logging |
| `validate.py` | Schema contract checks and HTML/JSON reports |
| `clean.py` | Deterministic repairs with a 34-row action log |
| `warehouse.py` | SQLite load and pre-cutoff student base SQL |
| `features/build.py` | Windows, calendar, RFM, text features, label and leakage guard |
| `pipelines.py` | Preprocessing, SMOTE and estimator definitions |
| `train.py` | Cross-validation, MLflow tracking, champion selection, exports |
| `evaluate.py` | Metrics, thresholds, lift, risk bands and plots |
| `eda.py` / `dashboard_static.py` | Figures and standalone HTML dashboard |
| `scale.py` | Honest pandas-vs-Dask equivalence benchmark |
| `cli.py` | Stage runner |

---

## 4. Verified results

### Data quality

| Stage | Passed | Status |
|---|---:|---|
| Raw seeded data | 65 / 101 | FAIL (36 errors injected) |
| Cleaned data | 100 / 101 | PASS (1 non-blocking warning) |

### Model comparison (5-fold CV)

| Model | ROC-AUC | PR-AUC | Fit seconds |
|---|---:|---:|---:|
| `random_forest` | 0.7903 | **0.4369** | 0.73 |
| `hist_gradient_boosting` | 0.7798 | 0.4299 | 2.96 |
| `logistic_regression` | 0.7847 | 0.4206 | 0.18 |

### Champion hold-out performance

| Metric | Value |
|---|---:|
| PR-AUC | 0.3986 |
| ROC-AUC | 0.7894 |
| Precision | 0.3789 |
| Recall | 0.4645 |
| F1 | 0.4174 |
| Brier score | 0.1239 |
| Threshold | 0.42 |

The highest-risk decile has a 42.0% at-risk rate, a **2.71x lift** over the 15.5% base rate, and captures 27.1% of all at-risk students. The top three deciles capture 66.5%.

### Scale note

Dask processed the same table in 0.192s versus 0.140s for pandas with one partition and exact result equivalence. The project demonstrates the lazy/partitioned API; it does **not** claim a speed-up at this data size.

---

## 5. Dashboards and evidence

### Streamlit

```powershell
uv run streamlit run dashboard/app.py
```

Pages: **Executive overview**, **Segments and risk**, **Risk drivers**, **Data quality**.

- [Executive overview screenshot](docs/screenshots/05_streamlit_executive.png)
- [Segments screenshot](docs/screenshots/06_streamlit_segments.png)
- [Risk drivers screenshot](docs/screenshots/07_streamlit_drivers.png)
- [Data quality screenshot](docs/screenshots/08_streamlit_quality.png)

### Standalone dashboard

Open [`reports/dashboard_static.html`](reports/dashboard_static.html) in a browser. No server is required.

- [Standalone dashboard screenshot](docs/screenshots/01_static_dashboard.png)
- [Data quality report screenshot](docs/screenshots/02_data_quality_report.png)

### MLflow

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001
```

Experiment `campus-attendance-risk` contains 4 finished runs. The registered model is `CampusAttendanceRisk` version 1.

- [Champion run screenshot](docs/screenshots/03_mlflow_champion_run.png)
- [Model registry screenshot](docs/screenshots/04_mlflow_model_registry.png)

> In newer MLflow UI versions, the default run list may hide finished runs. Use the champion run link in notebook 05 or the Model registry page shown above.

---

## 6. Notebooks

All notebooks are executed and contain saved outputs.

| Notebook | Unit | Focus |
|---|---|---|
| [01_acquisition_validation.ipynb](notebooks/01_acquisition_validation.ipynb) | 1 | Mock REST ingestion, JSON flattening, seeded defects, before/after validation |
| [02_data_profiling_eda.ipynb](notebooks/02_data_profiling_eda.ipynb) | 2 | Profile, missingness, outliers, finding-led EDA |
| [03_feature_engineering.ipynb](notebooks/03_feature_engineering.ipynb) | 3 | Cutoff, windows, calendar/RFM/text features, leakage guard |
| [04_imbalance_pipelines.ipynb](notebooks/04_imbalance_pipelines.ipynb) | 3 | SMOTE inside CV, pipeline structure, small CV demo |
| [05_model_tracking_evaluation.ipynb](notebooks/05_model_tracking_evaluation.ipynb) | 4 | MLflow runs, comparison, hold-out metrics, lift, importance, model card |

Validate them programmatically with:

```powershell
uv run python -c "import nbformat,pathlib; [nbformat.validate(nbformat.read(p,as_version=4)) for p in pathlib.Path('notebooks').glob('*.ipynb')]; print('notebooks valid')"
```

---

## 7. Outputs

| Path | Contents |
|---|---|
| `data/raw/` | Six generated source files |
| `data/interim/campus_attendance.db` | Cleaned SQLite warehouse |
| `data/processed/modeling_dataset.parquet` | 5,000 rows, 62 inputs plus label |
| `data/processed/scored_students.csv` | Ranked student risk list |
| `data/manifests/` | Timestamped stage manifests |
| `models/attendance_pipeline.joblib` | Champion end-to-end pipeline |
| `models/*.joblib` | Individual candidate pipelines |
| `models/attendance_pipeline_metadata.json` | Champion metrics and comparison |
| `reports/` | Validation HTML/JSON, EDA, lift, importance, model card, static dashboard |
| `reports/figures/` | PR/ROC, calibration, confusion, importance and SHAP figures |
| `docs/` | Report source, DOCX, PDF and screenshots |
| `mlruns/mlflow.db` | Experiment tracking and registry |

---

## 8. Tests and quality checks

```powershell
uv run python -m pytest -q
uv run python -m compileall -q src dashboard docs
```

Current result: **12 passed**. The Dask deprecation warnings in the generators are non-blocking NumPy timedelta notices.

---

## 9. Course mapping

| Unit / session | Deliverable in this repository |
|---|---|
| Unit 1 — Session 12 | `01_acquisition_validation.ipynb`, `conf/schema.yaml`, validation reports, cleaning log, warehouse |
| Unit 2 — Session 23 | `02_data_profiling_eda.ipynb`, EDA figures, `dashboard/app.py`, `reports/dashboard_static.html` |
| Unit 3 — Session 35 | `03_feature_engineering.ipynb`, `04_imbalance_pipelines.ipynb`, feature dictionary, fold-local SMOTE |
| Unit 4 — Session 44 | `05_model_tracking_evaluation.ipynb`, MLflow DB/registry, exported pipeline, model card, DOCX/PDF report |

---

## 10. Limitations

- Relationships are synthetic and deliberately learnable; results are not evidence of real campus behaviour.
- The snapshot is a single cutoff and one outcome window; drift and seasonality are outside scope.
- Dask is demonstrated for API/partition readiness, not for speed at 5,000 rows.
- Scores are batch triage aids, not causal explanations or automated decisions.
- Real deployment would need consent management, fairness auditing and ongoing monitoring.
