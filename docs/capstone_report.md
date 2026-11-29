# Executive summary

This capstone builds an end-to-end, reproducible early-warning system for student attendance. The business question is: **which students are likely to fall below 75% attendance in the next 30 days?** The answer is operationalised as a binary target (`at_risk`) at a fixed cutoff of **2025-03-31**, using only information available on or before that date.

All records are **synthetic and generated locally from seed 42**. No real student, institution, attendance record, mark, advising note or LMS event was used. The mock REST endpoint and the offline JSON fallback exist only to demonstrate acquisition patterns; both serve generated records.

The delivered system covers the four capstone units:

| Unit | Course checkpoint | What is delivered here |
|---|---|---|
| Data handling and acquisition | Session 12 | Six synthetic sources, mock REST ingestion with fallback, schema contract, seeded defects, before/after validation, cleaning log and SQLite warehouse. |
| Visualisation and EDA | Session 23 | Profile reports, finding-led charts, a four-page Streamlit dashboard and a standalone Plotly dashboard. |
| Feature engineering and imbalanced data | Session 35 | 62 leakage-safe features, cutoff/window/RFM/text features, feature dictionary, SMOTE inside cross-validation and a full sklearn pipeline. |
| ML pipelines and operations | Session 44 | Three tracked model candidates, MLflow registry, champion selection, hold-out evaluation, lift/calibration/importance evidence, exported model and model card. |

The champion is a **random forest**. It reached a cross-validated PR-AUC of **0.4369**, and on the untouched hold-out set a PR-AUC of **0.3986**, ROC-AUC of **0.7894**, precision of **0.3789** and recall of **0.4645** at a tuned threshold of **0.42**. The top risk decile had a **42.0%** at-risk rate against a 15.5% base rate, a **2.71x lift** capturing **27.1%** of all at-risk students.

# 1. Problem statement and scope

## 1.1 Objective

Campus teams need a ranked list of students to contact before attendance deteriorates. The project answers three questions:

1. Can historical attendance, LMS activity, advising notes,exam marks and student profile data predict short-term attendance risk?
2. Which signals matter most, and are they available before the prediction cutoff?
3. Can the result be delivered as a reproducible pipeline, an interpretable dashboard and a deployable artifact?

## 1.2 Target definition

| Item | Value |
|---|---|
| Prediction date / cutoff | `2025-03-31` |
| Label window | next 30 days |
| Attendance rule | projected attendance rate below 75% |
| Rows | 5,000 students |
| At-risk students | 775 |
| Base rate | 15.5% |
| Random seed | 42 |

The label is reconstructed from post-cutoff attendance events, but those columns are used **only** to create the target. A dedicated assertion in `features/build.py` blocks any column whose name indicates post-outcome information from entering the feature matrix.

> Governance note: the model produces a batch priority score. It is not a causal claim, a disciplinary trigger or a substitute for advisor judgement.

# 2. Unit 1 — Acquisition, validation and cleaning

## 2.1 Data acquisition

Six synthetic sources are generated under `data/raw/` and loaded into `data/interim/campus_attendance.db`:

| Source | Format | Rows | Role |
|---|---|---:|---|
| `students.csv` | CSV | 5,000 | Student profile and pre-cutoff flags |
| `courses.csv` | CSV | 90 | Course and programme reference data |
| `attendance_events.csv` | CSV | 350,932 | Class-level attendance events |
| `web_sessions.json` | nested JSON | 12,094 | LMS sessions, quizzes and device metadata |
| `counseling_notes.csv` | CSV | 2,321 | Free-text advising notes |
| `exam_marks.csv` | CSV | 15,000 | Internal exam marks |

`acquire.py` first tries the mock endpoint `/api/v1/attendance` exposed by `api_server.py`. If the server is unavailable, it falls back to the local JSON dump and records the source in the raw manifest. This keeps the notebook and CLI runs reproducible without a network dependency. Nested JSON is flattened into one row per session.

## 2.2 Seeded defects and validation contract

`generate_data.py` deliberately injects realistic defects: duplicate event IDs, sentinel values, invalid statuses, malformed emails, out-of-range marks and quiz scores, missing note text, mixed-case names and inconsistent binary flags. `conf/schema.yaml` defines 101 checks across the six tables, covering types, ranges, uniqueness, referential integrity, vocabulary and missingness.

| Validation run | Rules | Passed | Errors | Warnings | Pass rate | Status |
|---|---:|---:|---:|---:|---:|---|
| Raw seeded data | 101 | 65 | 36 | 0 | 64.36% | FAIL |
| Cleaned data | 101 | 100 | 0 | 1 | 99.01% | PASS |

The single remaining warning is non-blocking and documented in `reports/data_quality_clean.json`. The full rule-by-rule evidence is available in `data_quality_raw.html` and `data_quality_clean.html`.

![Clean data quality report](screenshots/02_data_quality_report.png)

## 2.3 Cleaning actions

`clean.py` applies deterministic, logged repairs. The log contains **34 actions**; the largest are shown below.

| Table | Rule | Rows affected | Repair |
|---|---|---:|---|
| `attendance_events` | `repair_entry_sentinel` | 5,352 | Sentinel entry minutes set to missing |
| `students` | `standardise_text` | 5,036 | Names trimmed and title-cased |
| `students` | `coerce_binary_flags` | 5,036 | Y/N and true/false variants mapped to 0/1 |
| `attendance_events` | `repair_session_hours` | 2,805 | Invalid durations replaced by 2 hours |
| `attendance_events` | `repair_invalid_status` | 1,450 | Non-contract `Proxy` status mapped to Absent |
| `attendance_events` | `drop_exact_duplicates` | 1,436 | Repeated event rows removed |
| `attendance_events` | `enforce_unique_event_id` | 1,380 | Duplicated event keys removed |
| `attendance_events` | `drop_unattributed_events` | 1,129 | Events without a student ID dropped |

Business keys are deduplicated before joins so that one student or course cannot multiply the feature table. All repairs are written to `reports/cleaning_log.csv`, and every stage writes a timestamped manifest under `data/manifests/`.

# 3. Unit 2 — Profiling, EDA and dashboards

## 3.1 Profiling findings

Profiling was performed on the cleaned warehouse and on the feature table. Key findings that shaped the modelling work:

- The at-risk class is imbalanced at **15.5%**, so accuracy would be misleading; PR-AUC is the primary metric.
- Attendance features are strongly autocorrelated. Total attendance, recent trend and prior-window rates are more informative than raw demographic fields.
- Risk varies by programme and by enrolment cohort, which motivates a segmented dashboard rather than a single global average.
- Exam marks and 90-day attendance cluster differently for at-risk and on-track students, supporting a scatter view in the advisor queue.
- Missingness after cleaning is concentrated in repaired attendance fields and intentionally empty advising notes.

![Programme risk chart](../reports/figures/eda_program_risk.png)

![Cohort attendance heatmap](../reports/figures/eda_cohort_heatmap.png)

## 3.2 Dashboard design

Two complementary dashboards are delivered:

1. **Streamlit app** (`dashboard/app.py`) with four pages: Executive overview, Segments and risk, Risk drivers and Data quality. It reads the processed parquet and scored student table, and shows validation metrics on the last page.
2. **Standalone Plotly HTML** (`reports/dashboard_static.html`) for offline review without a Python server. It contains the same core views in a shareable file.

The executive page answers "how big is the problem", the segments page answers "who should we contact first", the drivers page answers "why are they ranked this way", and the quality page answers "can we trust the inputs".

![Streamlit executive overview](screenshots/05_streamlit_executive.png)

![Streamlit risk drivers](screenshots/07_streamlit_drivers.png)

![Standalone dashboard](screenshots/01_static_dashboard.png)

# 4. Unit 3 — Feature engineering and imbalanced data

## 4.1 Feature construction

`features/build.py` builds **62 inputs** from the pre-cutoff warehouse. The feature families are:

- **Attendance history and windows:** 7/30/60/90/180-day rates, attended and missed counts, bucket-to-bucket changes, total rate and prior-window rate.
- **Calendar and recency:** days since last attendance, longest gap, longest consecutive absence run and scheduled class counts.
- **LMS engagement:** quiz scores, session counts, recency and device mix.
- **Advising text:** sentiment score and TF-IDF representation of notes.
- **Academic profile:** exam marks, prior GPA, scholarship and programme.
- **Student context:** commute distance, year of study and binary flags.

The feature dictionary is exported to `data/processed/feature_dictionary.csv`. Each row names the feature, its preprocessing group and a plain-language definition. The notebook `03_feature_engineering.ipynb` reconstructs the module-level family labels as a cross-check.

## 4.2 Leakage control

Leakage is controlled in three layers:

1. The cutoff filter is inside the warehouse SQL that creates the student base, so post-cutoff events never reach feature windows.
2. A post-outcome column assertion fails the build if a forbidden field is present in the feature matrix.
3. Preprocessing, SMOTE and model fitting are wrapped in one sklearn `Pipeline`, so fold statistics never see validation rows.

The label is computed in a separate pass over the 30-day outcome window and joined by student ID. `label_summary.json` records the row count, positive count, cutoff and window for auditability.

## 4.3 Imbalance handling

The 15.5% positive rate is handled with **SMOTE inside each cross-validation fold**, never before splitting. The pipeline applies `SimpleImputer`, scaling, one-hot encoding and TF-IDF in the fold-local preprocessing step, then oversamples the training portion only. This is demonstrated in `04_imbalance_pipelines.ipynb` with a small stratified CV experiment and in `fold_metrics.csv` for the full candidates.

## 4.4 Scale demonstration

`scale.py` compares pandas and Dask on the same aggregation over the processed table.

| Engine | Seconds | Partitions | Exact pandas equivalence |
|---|---:|---:|---|
| pandas | 0.140 | 1 | — |
| Dask | 0.192 | 1 | True |

At 5,000 rows Dask is **slower** than pandas (0.192s versus 0.140s) because the lazy graph and scheduler overhead dominate. The honest conclusion is that the Dask API and partition design are demonstrated, not a speed-up; the equivalence check confirms that the lazy aggregation returns the same result. The benchmark is saved in `reports/scale_benchmark.csv`.

# 5. Unit 4 — Model tracking, evaluation and deployment readiness

## 5.1 Experiment setup

Three candidates were trained with the same folds and preprocessing:

- `logistic_regression`: interpretable linear baseline.
- `random_forest`: non-linear ensemble with native feature interactions.
- `hist_gradient_boosting`: boosted-tree comparison.

MLflow tracks each run in `mlruns/mlflow.db` under the experiment `campus-attendance-risk`, with parameters, metrics, fitted models and the registered model `CampusAttendanceRisk`. Four finished runs are retained.

## 5.2 Cross-validation comparison

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Fit seconds |
|---|---:|---:|---:|---:|
| `random_forest` | 0.7903 | **0.4369** | 0.3941 | 0.73 |
| `hist_gradient_boosting` | 0.7798 | 0.4299 | 0.3500 | 2.96 |
| `logistic_regression` | 0.7847 | 0.4206 | 0.4332 | 0.18 |

The random forest was selected by the highest CV PR-AUC, the metric most appropriate for a 15.5% positive class. The logistic baseline has the best CV F1 and the fastest fit, but a lower PR-AUC and weaker hold-out ranking quality.

## 5.3 Hold-out performance

The final model was refit on the training split and evaluated once on a stratified 20% hold-out set. The decision threshold was tuned on training cross-validation only.

| Metric | Value |
|---|---:|
| PR-AUC | 0.3986 |
| ROC-AUC | 0.7894 |
| Precision | 0.3789 |
| Recall | 0.4645 |
| F1 | 0.4174 |
| Brier score | 0.1239 |
| Threshold | 0.42 |
| Confusion matrix | TP 72, FP 118, TN 727, FN 83 |

Precision at 0.38 is roughly 2.4x the 15.5% random baseline, and recall captures nearly half of at-risk students without contacting the entire cohort.

![Precision-recall curve](../reports/figures/random_forest_pr_curve.png)

## 5.4 Ranking and triage value

| Risk decile | Students | At-risk students | At-risk rate | Lift | Cumulative capture |
|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 42 | 42.0% | 2.71x | 27.1% |
| 2 | 100 | 34 | 34.0% | 2.19x | 49.0% |
| 3 | 100 | 27 | 27.0% | 1.74x | 66.5% |

The first three deciles contain two-thirds of all at-risk students. This is the practical value of the model: an advisor team can review 30% of the cohort and still reach most of the students who need support.

## 5.5 Drivers and interpretation

Permutation importance on the hold-out set confirms that recent attendance behaviour dominates:

| Rank | Feature | Mean PR-AUC drop |
|---:|---|---:|
| 1 | `attendance_rate_total` | 0.0296 |
| 2 | `recent_attendance_trend` | 0.0109 |
| 3 | `attendance_rate_prev_30d` | 0.0103 |
| 4 | `attended_180d_to_90d` | 0.0099 |
| 5 | `attendance_rate_7d` | 0.0096 |
| 6 | `scholarship` | 0.0076 |
| 7 | `max_consecutive_absences` | 0.0065 |

Filter, wrapper and embedded selection agree on `absences_total`, `attendance_rate_total` and `recent_attendance_trend`, which are selected by all three methods. A SHAP summary plot is also exported. These are associations in synthetic data, not causal effects.

![Permutation importance](../reports/figures/permutation_importance.png)

![MLflow champion run](screenshots/03_mlflow_champion_run.png)

![MLflow model registry](screenshots/04_mlflow_model_registry.png)

## 5.6 Deployment-ready artifacts

| Artifact | Path | Purpose |
|---|---|---|
| Champion pipeline | `models/attendance_pipeline.joblib` | Preprocessing + SMOTE + fitted estimator in one object |
| Model metadata | `models/attendance_pipeline_metadata.json` | Champion, threshold, metrics and comparison |
| Individual candidates | `models/*.joblib` | Reproducible baseline and challenger models |
| Model card | `reports/model_card.md` | Intended use, metrics, limitations |
| Scored students | `data/processed/scored_students.csv` | Ranked risk list for advisors |
| Risk bands | `reports/risk_bands.csv` | High/Medium/Low queue counts |
| Evaluation figures | `reports/figures/` | PR, ROC, calibration, confusion, importance, SHAP |
| MLflow DB | `mlruns/mlflow.db` | Experiment history and registry |

Risk bands assign 546 students to High, 1,942 to Medium and 2,512 to Low. MLflow and the exported pipeline make the model reproducible; the dashboard makes the output reviewable.

# 6. Reproducibility and deliverables

## 6.1 Repository layout

```text
campus-attendance-intelligence/
  conf/                    config.yaml and schema.yaml
  dashboard/               four-page Streamlit app
  data/                    raw, interim, processed and manifests
  docs/                    report source, build scripts and screenshots
  models/                  exported pipeline and candidates
  notebooks/               01-05 executed capstone notebooks
  reports/                 validation, EDA, evaluation and dashboard HTML
  src/campus_attendance/   pipeline modules and CLI
  tests/                   automated checks
  pyproject.toml           pinned environment
  uv.lock                  locked dependencies
```

## 6.2 Execution

From the repository root:

```text
uv sync --extra dev
uv run python -m campus_attendance.cli --stage all
uv run python -m pytest
uv run streamlit run dashboard/app.py
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
uv run python docs/build_docx.py
uv run python docs/build_pdf.py
```

The CLI stages are `generate`, `acquire`, `clean`, `features`, `train`, `dashboard` and `scale`; `--stage all` runs them in order. Each stage writes manifests and logs, so partial reruns are auditable.

## 6.3 Notebook evidence

| Notebook | Focus | Status |
|---|---|---|
| `01_acquisition_validation.ipynb` | mocked acquisition, JSON flattening, seeded defects, before/after validation | executed, 0 errors |
| `02_data_profiling_eda.ipynb` | profile, missingness, outliers, finding-led EDA | executed, 0 errors |
| `03_feature_engineering.ipynb` | cutoff, windows, calendar, RFM, text, leakage guard | executed, 0 errors |
| `04_imbalance_pipelines.ipynb` | SMOTE inside CV, pipeline structure, small CV demo | executed, 0 errors |
| `05_model_tracking_evaluation.ipynb` | MLflow runs, comparison, hold-out metrics, lift, importance, model card | executed, 0 errors |

All notebooks are validated with `nbformat` and use the same seed and configuration as the CLI. The automated test suite reports **12 passed**.

## 6.4 GitHub

The project repository is `github.com/gurnoorkaur-sudo/campus-attendance-intelligence`. Phase commits separate the dataset and configuration, preprocessing, feature engineering, model tracking, dashboards and report. The sibling project `novacart-churn-intelligence` is untouched; this is a separate repository with its own theme, data and artifacts.

# 7. Conclusion

The capstone delivers a complete synthetic campus attendance intelligence system: acquisition with a schema contract, reproducible cleaning with logged repairs, finding-led EDA and dashboards, leakage-safe feature engineering with fold-local imbalance handling, tracked model experiments and an exported champion with operational triage evidence. The random forest improves materially over a random baseline, and the top decile is 2.71x more likely to contain an at-risk student than the cohort average.

The limits are intentional and documented: the relationships are synthetic and learnable, the dataset is a single 5,000-student snapshot, Dask does not beat pandas at this scale, and fairness/consent/drift checks would be required before any real deployment. Within the scope of the four course units, the system is complete, reproducible and submission-ready.
