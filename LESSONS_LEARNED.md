# Field guide: reviewing a customer survival project

A manager asks for “churn next month”. Before writing code, ask what the team will do with the answer. Staffing, revenue planning and deciding whether to send an offer are not the same task.

## 1. Write a decision contract

Fill in the blanks: “At ___, for customers who ___, using information recorded by ___, predict ___ over ___, so the team can ___.”

For example: at the close of grocery day 500, for shoppers with at most 14 quiet days, use receipts through that close to forecast a **first lapse within 30 days** so the team can plan reviews. That statement defines the denominator, clock, event, evidence and decision. It does not promise to prevent a lapse.

| What changed? | Use this instead |
|---|---|
| An explicit cancellation date is recorded | Time to cancellation, or a classifier with mature fixed-window labels. |
| A customer can go quiet and return | First lapse for an alert; status for a queue; a recurrent-event or state model for repeated movement. |
| The goal is another purchase | Time to next order, a repeat classifier or a purchase model. Do not equate P(alive) with ordering within 30 days. |
| Renewal occurs only on an anniversary | Use renewal opportunities as the risk set. Compare a discrete-time hazard model with contract-specific baselines. |
| Several exits prevent one another | Use cumulative incidence by cause. Adding separate one-minus-KM estimates can double-count the same opportunity. |

## 2. Make the boundary executable

Write the awkward rows first. Under a strict “more than W days” rule evaluated **after** purchase processing, the first possible quiet close is last purchase plus W plus one. Eligibility includes exactly W days of silence. The first crossing after the landmark is final for this endpoint, even if a customer reactivates. If there is no crossing, censor at study end, not at the last purchase.

[Online Retail](customer-survival-analysis.ipynb) has 585 June customers who lapsed and finished active. A last-receipt-only formula erases those lapses. Conversely, first lapse would be the wrong target for asking whether a customer is dormant on December 9. **Both labels are useful. They answer different questions.**

The interval between receipts is not the same as the number of quiet closes. A purchase 15 days after a grocery basket leaves only 14 empty closes between them. The [small tests](tests/test_clocks.py) include a same-day duplicate, a boundary purchase, repeated gaps, a later return and a cutoff just before a lapse.

## 3. Decide what you can really see

- A first transaction in the file is a first **observed** purchase. A loyal customer might have shopped for years. If true tenure is available and observation started late, consider delayed entry. Otherwise state the observation clock.
- Incomplete extraction, store switching and identity loss can look like inactivity. Reconcile weekly coverage, duplicates, the final partial trading day, refunds and channel coverage before operational use.
- Completed gaps overrepresent frequent customers and omit open waits. The [gap lesson](churn-window-analysis.ipynb) gets bends of 42 and 63 days from the same history by changing the plotting range. Instead compare workloads, returns and costs across candidate policies on earlier dates.
- An active single buyer is eligible if the question says so. A missing gap is not a measured zero. Use counts to distinguish “no previous gap” from short gaps, or model the group separately.

## 4. Replay the information cutoff

Take a photograph at decision time. If you delete all later records, you should be able to reproduce every input. Apply the same discipline to model fitting.

| Temptation | Safer check |
|---|---|
| “Spend in the last 90 days” | Last 90 days **relative to what**? A window ending at study end may encode the target. |
| A stable-looking customer attribute | Verify when it was recorded. An undated demographic profile is not automatically historical. |
| Clip outliers, then split | Choose a defensible fixed policy or learn limits from training data only. Never trim future answers to improve the grade. |
| Dummy-code each batch separately | Fit one encoder on training categories. Compare one Starter account alone with the same account in a mixed batch. Decide how to handle unseen categories explicitly. |
| A feature from another model | Past-only outputs can be valid. A purchase model fitted on the full panel cannot be a historical feature. Use out-of-fold predictions for learned stacking features. |
| “No large correlation, so no leakage” | Correlation is a diagnostic only. Lesson 04 shows a forbidden feature improving C from 0.709 to just 0.725. |

**Two calendars matter.** A customer who signed up in September might cancel in March. When training in October, use only time observed by October and censor an unknown March outcome. A time split on signup alone is insufficient. For a classifier, wait for a complete window before the next cohort's first prediction. For supervised revenue, never use sales from the exam period as training labels for other customers.

## 5. Separate the model choice from the exam

Fit transformations on training data. Choose hyperparameters, model family, early stopping and action thresholds on development data. Write down the metric before viewing test results. A model can win validation and lose the test leaderboard. Keep the original result. Changing features, targets and examples together is not an isolated measurement of a single fix.

Our retrospective retail benchmarks use validation IBS because their products are probabilities. The native XGBoost AFT model predicts with trees from zero through the best validation iteration inclusive. A refit uses that fixed count on train plus validation. The historical test predictions remain separate from the newly refitted model.

## 6. Check more than ranking

1. **Ranking:** can we order comparable customers? Use concordance or a deadline-specific AUC. Neither establishes that the percentages are correct.
2. **Probability error:** compare Brier or IBS with a training-only baseline using the same cohort, endpoint and horizons. A lower error can coexist with systematic underprediction.
3. **Calibration:** compare predictions and observed rates by horizon, band, tenure and channel. Use appropriate censoring-aware rates. In lesson 05, 179.9 predicted versus 207 observed means approximately 27 more exits than budgeted.
4. **Support:** report how many forecasts were possible. Do not turn missing 180-day estimates into zero risk or silently substitute an earlier day.
5. **Stability:** repeat at later closes. Use a paired comparison on identical test customers and cluster repeated rows by customer. Resampling one season cannot reveal all future drift.

See [the glossary](SURVIVAL_ANALYSIS_GUIDE.md) for worked definitions of IPCW, Brier and hazard ratios.

## 7. Explain a Cox model without overpromising

“Customers with more tickets had higher fitted cancellation rates, comparing otherwise similar measured profiles” is defensible. “Closing a ticket saves this account” is not. Adjusted associations may reflect unmeasured problems, targeting or reverse causation.

Check functional form, proportional hazards and censoring. A residual trend might be a curved relationship rather than a time-varying coefficient. Investigate small screening p-values in context; many screens create chance findings. For prediction, shrinkage may help. For inference, ordinary Wald intervals do not automatically account for penalization, feature search, shared customers or misspecification. Dropping the penalty alone does not solve those problems.

## 8. Publish a dated scorecard

Record the snapshot date, endpoint, policy window, eligibility, model and horizon. A score starting at a customer's original signup is not a forecast from today. Conditional survival is `S(age + h) / S(age)` for a fixed-feature model with sufficient support. A model already anchored at the current decision starts at zero.

Keep outcome columns in an answer key. A dormant customer is **not at risk of a first new lapse while active**. Leave those fields missing and state why. A KM baseline is useful for a comparable eligible group, not a way to make ineligible rows look scored. Freeze queue thresholds, check capacity and log the deployed model version.

## 9. Measure the decision

A 70% predicted risk does not tell us who can be helped. A contact costing four pounds against 80 pounds of retained contribution needs more than five **percentage points of incremental retention** before extra offer costs. Randomize a holdout within each eligible band. Compare net contribution by original assignment, including nonresponders and redemptions. In the [synthetic pilot](btyd_analysis/Contractual_Churn_vs_BTYD_and_Survival.ipynb) the high-risk band loses money while a medium-risk band gains. That is a lesson in design, not an instruction to target medium-risk customers everywhere.

## Release checks

Run `python -m unittest discover -s tests -v` and execute the six synthetic survival lessons. CI includes both. With local data, regenerate the pipelines and run `python dunnhumby/tests/test_leakage_and_smoke.py`. It independently walks the daily clock, rebuilds features from truncated history, reconstructs the eligible revenue population, checks actual sales and verifies the date, probabilities and queues on the final card. Compare the printed results with the prose before publishing.
