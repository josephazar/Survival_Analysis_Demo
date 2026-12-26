# Survival Analysis Intro

A self-contained, six-notebook introduction to survival analysis and Cox
proportional hazards modeling, written for a reader who may be new to the
field but needs professional instincts: how to frame the business question,
define the event and time axis, handle censoring, avoid leakage, interpret
Kaplan-Meier curves, compare groups, fit Cox models, check assumptions, and
turn predictions into an action table whose probabilities mean "from today
forward."

It doubles as the conceptual on-ramp to the two full pipelines in this
repository (Online Retail II and Dunnhumby): every idea used there —
landmarking, censoring-aware labels, PH diagnostics, leakage tripwires,
and age-conditioned survival scoring — is introduced here from first
principles on small synthetic datasets.

## Notebook path

1. [`notebooks/01_what_is_survival_analysis.ipynb`](notebooks/01_what_is_survival_analysis.ipynb)
   Work through twelve customer timelines by hand. Compare shortcuts, the KM median, restricted mean active days and an example of delayed entry.

2. [`notebooks/02_kaplan_meier_and_log_rank.ipynb`](notebooks/02_kaplan_meier_and_log_rank.ipynb)
   Compare activation paths with Kaplan-Meier and log-rank, bootstrap a difference per 1,000 users, then separate competing voluntary and nonpayment exits.

3. [`notebooks/03_cox_model_driver_analysis.ipynb`](notebooks/03_cox_model_driver_analysis.ipynb)
   Read Cox hazard ratios and persona curves. Interpret an association without promising a causal effect.

4. [`notebooks/04_assumptions_validation_and_leakage.ipynb`](notebooks/04_assumptions_validation_and_leakage.ipynb)
   Diagnose proportional hazards and nonlinearities, check horizon calibration, and see how both subtle and blatant future information inflate ranking.

5. [`notebooks/05_end_to_end_retention_project.ipynb`](notebooks/05_end_to_end_retention_project.ipynb)
   Freeze a day-30 model on October 31, 2024. Grade the later cohort at +150 days, including channel differences. Separate predictions and the answer key in `outputs/retention_risk_scorecard.csv` and `outputs/retention_outcomes.csv`. An extension replays three monthly reviews with changing usage.

6. [`notebooks/06_age_conditioned_forward_survival_scoring.ipynb`](notebooks/06_age_conditioned_forward_survival_scoring.ipynb)
   Rewind to January 1, 2025. Fit with history available then, calculate `S(age + horizon) / S(age)` on a day-30 clock and check against `lifelines`. Show why only 147 of 296 eligible subscribers have enough support for a 180-day projection.

## How to study

Before revealing each worked answer, name the event, the time origin, the last available feature and the decision. For example, on day 30 a customer who has not yet cancelled is eligible for a new forecast, not proof of a successful retention campaign. Use the [plain-English glossary](../SURVIVAL_ANALYSIS_GUIDE.md) and [review checklist](../LESSONS_LEARNED.md).

## Data

The CSV files under `data/` are **fully synthetic** — generated
programmatically for this module. No real customer data, and no third-party
material.

| File | Used by | Story |
|---|---|---|
| `tiny_customer_churn_timeline.csv` | 01 | A 12-customer timeline to make censoring tangible |
| `product_activation_survival.csv` | 02 | Product activation cohorts for KM + log-rank |
| `service_churn_drivers.csv` | 03, 04 | Service churn with known drivers for Cox + diagnostics |
| `subscription_retention_project.csv` | 05, 06 | Subscription panel for the end-to-end landmark project and age-conditioned scoring lesson |

## Run

From the repository root (after the `pip install -r requirements.txt` setup):

```bash
cd survival-analysis-intro
../venv/bin/python -m ipykernel install --user \
  --name survival-analysis-venv \
  --display-name "Python (Survival Analysis venv)"
../venv/bin/python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=survival-analysis-venv notebooks/*.ipynb
```

The notebooks are committed fully executed, so you can also just read them
top to bottom on GitHub.
