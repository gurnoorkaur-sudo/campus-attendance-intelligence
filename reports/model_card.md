# Model card - Campus Attendance Early Warning

**Model:** `random_forest` pipeline (imputation, log/robust scaling, one-hot encoding,
TF-IDF over advising notes, SMOTE, estimator).  
**Registered name:** `CampusAttendanceRisk`.  
**Intended use:** rank students for advisor outreach before the 30-day attendance
window; not a disciplinary or admissions decision.

## Data and label
Synthetic data from `generate_data.py` (seed 42); cutoff 2025-03-31.
`at_risk=1` when pre-cutoff behaviour is followed by attendance below
75% over the next
30 days. Post-outcome fields listed in
`conf/config.yaml` are excluded, and the cutoff filter is inside the warehouse SQL.

## Metrics (single-touch hold-out)
| Metric | Value |
|---|---:|
| ROC-AUC | 0.789 |
| PR-AUC | 0.399 |
| Precision | 0.379 |
| Recall | 0.465 |
| F1 | 0.417 |
| Brier | 0.124 |

Top risk decile at-risk rate: **42.0%** (2.7x base rate),
capturing 27.1% of at-risk students.

## Limitations
Synthetic relationships are deliberately learnable; a real deployment needs drift
monitoring, consent management and a fairness audit beyond the programme slice
reported in notebook 04. Scores are batch estimates, not causal explanations.
