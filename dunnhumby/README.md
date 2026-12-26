# The grocery case: a household returns after a long break

Ask three questions before running the code. Did the family cross the inactivity threshold at least once? Is it dormant today? How much will it spend next season? The same receipts can give three different answers.

Read [the EDA notebook](00_EDA_and_Business_Problem.ipynb) first. Full-panel exploration describes the file; **it is not a feature table**. Days are anonymized. January 1, 2017 is a synthetic date for software that expects timestamps, not the actual start of shopping.

## Run

After [setup](../README.md#run-locally), place `transaction_data.csv`, `product.csv`, `hh_demographic.csv`, `campaign_table.csv`, `campaign_desc.csv`, `coupon.csv` and `coupon_redempt.csv` under `../data/dunnhumby/` relative to the repository root. From the root:

```bash
for stage in dunnhumby/scripts/[0-9][0-9]_*.py; do
  python "$stage" || break
done
python dunnhumby/tests/test_leakage_and_smoke.py
```

The notebook is the source of the EDA lesson. To refresh it separately, use `python dunnhumby/build_eda_notebook.py --kernel survival-analysis-venv`. Generated tables and plots are local to `processed/` and `artifacts/` inside this directory.

## Follow the dates

| Stage | What to inspect |
|---|---|
| 00, 01 | Positive transactions, baskets and descriptive summaries. One household can have several checkouts on the same day. |
| 02 | Gap distributions and snapshot sensitivity through day 500. Completed gaps leave out unfinished waits. A bend is not evidence of permanent loss. |
| 03 | Feature tables at days 500 and 711. No undated demographic attributes. We assume product classifications and campaign assignments are available by their use dates. Verify this in a live system. |
| 04 | Separate BG/NBD diagnostic. Fit through day 450 and assess counts through day 630. The full-history six-month discounted exercise is for repeat spenders, not the revenue benchmark. 90.5% of repeat shoppers have activity estimates above 0.99; we do not use them to declare lapses. |
| 05 | Watch the first 90 calendar days including the first basket. Predict **status** 15 days later: no purchases in the next 15 days means dormant at the close of day 105. First seen through panel day 40 / days 56-75 / day 91 onward, with mature labels. The 702 / 425 / 741 split selects a forest (validation AUC 0.855, test 0.863). This is not a first-lapse model. |
| 06 | Estimate **first lapse** after day 500. Compare Cox, CoxNet, survival forest, gradient boosting and XGBoost AFT by validation IBS. Report test performance and separately refit on train plus validation for the day-711 projection. |
| 07 | Forecast positive sales from day 531 through the next 180 days. Compare unadjusted receipts on the same test households; include households with no repeat purchase. |
| 08 | Produce a review list at day 711. Dormant households belong in a reactivation study, not in the active risk ranking. |

## Read the survival exam

A household last seen on day 486 is still eligible at day 500. Without a purchase by the close of day 501 its first lapse is one day away. [The shared clock](../scripts/lapse.py) records the first crossing, even if a purchase later resets current status. Of 1,794 eligible households, 1,332 lapse during 211 days of follow-up. The other 462 are right-censored at day 711.

`processed/survival_split.parquet` contains the customer split. `processed/survival_predictions.parquet` is test only. On 359 test households, validation-selected XGBoost AFT (131 rounds) scores 0.796 concordance and 0.1308 IBS versus plain training KM 0.2220. At day 30 the model forecasts 35.9% lapsing versus 40.1% observed. The model still needs a later-date test before operational use.

![Ranking by future horizon](../assets/dunnhumby_td_auc.png)

`artifacts/survival/selection.json` records the validation decision before the test is graded. Read `artifacts/survival/metrics.json` for the full comparison. Paired 95% bootstrap intervals suggest an IBS improvement of 0.072 to 0.109 versus plain KM. The interval versus the survival forest includes zero. This quantifies test household variation, not changes across seasons. Segment curves and the separate Cox association table use training rows. The proportional hazards screen flags inactivity and median gap; a single constant multiplier may be misleading. A campaign coefficient is not a causal lift estimate.

## Read the money exam

The supervised training snapshot is day 171, with labels through 351. Validation predicts days 352 to 531. Test predicts days 532 to 711. The purchase models update training-customer histories to each origin; the supervised models stay fixed. A longer history changes the distribution of totals, which can hurt extrapolation. Check the linear model's large negative bias rather than assuming every historical feature transfers well.

The run rate (last 150 days scaled to 180) won validation. Its test MAE is 352.63 and total bias +2.68%. The forest has lower RMSE (528.27 versus 551.82). Its paired 95% interval for MAE saved versus run rate spans -30.60 to +13.50. It is not a decisive victory for either. See `artifacts/clv/metrics.json`, `processed/clv_split_assignment.parquet` and `processed/clv_benchmark.parquet`.

If we move the entire calendar back by 10 or 20 days, the recent rate still wins validation. Across all three test origins its MAE ranges from 345.17 to 352.63. These windows overlap heavily. See `artifacts/clv/date_sensitivity.csv` for the two earlier dates.

## Open the review list

`processed/household_survival_scorecard.csv` contains 2,500 households. Of 1,708 active households, 890 are monitored, 470 watched and 348 prioritized under fixed illustrative +30-day risk cutoffs of 30% and 60%. The other 792 are dormant with no first-lapse probability. `processed/survival_today.parquet` supplies only current projections. Do not treat them as evaluated outcomes or the priority queue as evidence that offers work.
