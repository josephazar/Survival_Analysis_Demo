# Online Retail II: three decisions

Start from the [repository setup](../README.md#run-locally). Provide `../data/online_retail_II.csv` relative to the repository root. Required columns include `Customer ID`, `Invoice`, `InvoiceDate`, `StockCode`, `Description`, `Country`, `Price` and `Quantity`. Use unambiguous ISO dates with times. The examples keep identified positive purchases, exclude invoices marked as cancellations and do not net refunds. Verify that extracts cover the intended period, especially the last trading day.

Run from the root with the environment activated:

```bash
python scripts/01_survival.py
python scripts/02_stage1.py
python scripts/03_scorecard.py
```

The first script creates the inputs for the third. The second is an independent problem, **not** a filter on the first. All outputs live under `scripts/artifacts/` and are ignored by Git.

## 1. Who will first cross the quiet-period limit?

At the close of June 1, 2011, include all 1,288 customers last seen on or after April 17. First observed orders count. Build invoice, spending, gap and recent activity features from information available then. The [clock](lapse.py) moves forward one shopping day at a time conceptually: a purchase resets inactivity, otherwise the first close over 45 quiet days triggers a lapse. December 9 ends 191 days of potential follow-up. Count 1,145 first lapses. The other 143 are censored at 191. Do not equate this with the number dormant in December.

The [benchmark](survival_models.py) stratifies a single-date cohort by event, with about 60% train, 20% validation and 20% test. It fits transforms on training rows and minimizes validation IBS. KM, clock-constrained KM and the selected forest have **test** IBS 0.1484, 0.1393 and 0.0922. The KM adjustment forces survival to one before any lapse is possible. It does not otherwise recalibrate the curve.

`online_retail_selection.json` records the choice before test evaluation. Read `online_retail_survival_metrics.json` for model choice, the grid and horizon checks. `online_retail_split_assignment.parquet` records membership. `online_retail_backtest.csv` contains historical test predictions and outcomes. `online_retail_km.png` is descriptive training KM. See [the worked example](../customer-survival-analysis.ipynb) for the calibration shortfall and a distinct three-date replay.

## 2. Will a first observed invoice lead to another within 90 days?

At first checkout, predict a second distinct invoice, including same-day invoices. Train on outcomes completed before December 1, 2010. Validate from then with outcomes completed before June 1, 2011. Test from June 1 with complete 90-day follow-up. That leaves 3,324 / 286 / 348 customers. Gaps are intentional. The validation AUC winner is XGBoost (0.538 validation, 0.573 test). Its weak ranking is not evidence that a discount will change buying.

The [conversion notebook](../stage1-conversion-model.ipynb) and script share the same features and calendar. Read `online_retail_stage1_metrics.json` and `online_retail_stage1_predictions.parquet`. The operating cutoff maximizes the validation true-positive rate minus false-positive rate; this is not an economic optimum. The `pr_auc` field reports average precision.

## 3. What do we know at the final close?

Refit the chosen survival family on historical train plus validation, then rebuild features at December 9. `online_retail_today.parquet` holds the projection and snapshot date. The last script checks the date and eligible IDs before producing `online_retail_scorecard.csv`:

- 2,073 active customers receive estimated no-lapse probabilities at +30, +60, +90 and +180 days. Risk at +30 is one minus survival. The illustrative review bands start at 30% and 60%.
- 3,805 dormant customers have intentionally missing probabilities. Their question is **time to return**, not prevention of a first lapse while active.
- `ever_reactivated` records an observed prior gap followed by a purchase. It is not a forecast.

These are projections without subsequent validation. A new customer mix or seasonal change could affect them. Never use historical exam outcomes to fill today's scorecard.

## A separate revenue question

[The revenue notebook](../clv-prediction-benchmark.ipynb) uses [revenue.py](revenue.py) to compare forward-looking 180-day sales on disjoint customer groups. It writes `revenue_backtest.csv` and two overlapping earlier replays in `revenue_date_sensitivity.csv`. Its target is gross positive receipts, not discounted customer profit. See the [BTYD notes](../btyd_analysis/LESSONS_LEARNED.md) for purchase-day conventions.
