# Survival analysis for business

**A customer has not ordered for six weeks. Have we lost them?**

A subscription manager can check for a cancellation. A shop sees only receipts. A finance team may not need either label: they need to know how much money to expect. This repository teaches how to turn those different questions into models, and how to discover when a promising model would mislead the business.

All 15 notebooks include executed examples and interpretations. Start with the synthetic lessons. You only need the external transaction files to rerun the retail applications.

## Choose a question

| What does the team need? | Start here | What the answer means |
|---|---|---|
| Will a subscriber cancel within 90 days? | [Churn, survival or BTYD?](btyd_analysis/Contractual_Churn_vs_BTYD_and_Survival.ipynb) | Compare a classifier with one minus survival at the same horizon. Wait for 90 days of evidence. |
| When will the event happen? | [Six short survival lessons](survival-analysis-intro/README.md) | Estimate a curve, check its assumptions, then ask what happens next **given the customer is still here**. |
| How long is too quiet? | [Purchase cadence](churn-window-analysis.ipynb) | A review threshold, not a discovery of permanent departure. |
| Will the first invoice lead to a second? | [Online conversion](stage1-conversion-model.ipynb) | A new customer's propensity to repeat within 90 elapsed days. |
| When will a currently active buyer first lapse? | [Online survival](customer-survival-analysis.ipynb) and [grocery pipeline](dunnhumby/README.md) | Probability of avoiding a first lapse since a particular review date. |
| How often will customers buy, and how much? | [BTYD with Lifetimes](btyd_analysis/BTYD_Intro_End_to_End_Project.ipynb) then [the Bayesian version](btyd_analysis/BTYD_Intro_End_to_End_Project_PyMC.ipynb) | A distribution of possible purchase and spending paths, including zero sales. |
| Can that forecast beat a simple baseline? | [180-day revenue challenge](clv-prediction-benchmark.ipynb) | Future positive sales, not discounted profit. |
| What if customers move between states? | [Markov value project](btyd_analysis/LTV_Markov_Intro_End_to_End_Project.ipynb) | Expected discounted margin under stated transition and reward assumptions. |

**Suggested first session:** read the opening of the contractual example, work through lessons 01 and 02, then explain to a colleague why a censored customer is not a permanent success. Continue with 03 and 04 for Cox regression, 05 and 06 for business planning. Return to the contractual comparison for the randomized outreach exercise.

Use the [glossary](SURVIVAL_ANALYSIS_GUIDE.md) while reading, then the [survival review checklist](LESSONS_LEARNED.md) and [BTYD field guide](btyd_analysis/LESSONS_LEARNED.md) before publishing your own results.

## What counts as a lapse?

There is no observed cancellation in these two retail files. We keep the original teaching allowances: 14 quiet days for grocery and 45 for Online Retail. They are **policies to test**, not universal rules. This distinction follows [Fader and Hardie on irregular purchasing](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Fader_hardie_jim_09.pdf). Compare [Amplitude's returning customers](https://www.amplitude.com/books/mastering-retention/the-retention-lifecycle-framework) and [Klaviyo's purchase rhythms](https://www.klaviyo.com/blog/predicting-churn-risk-our-new-model).

Imagine a grocery purchase on day 500. On day 514 the household is still eligible. If no purchase has arrived by the **close of 515**, we record a lapse. A purchase on 515 prevents it. A purchase on 516 is a reactivation; it cannot erase yesterday's event.

- **First lapse:** did the household ever cross the line after our review date? This is the survival target.
- **Current status:** is it over the line at a particular close? A return can change the answer.
- **Permanent dropout:** did it leave for good? The receipts alone cannot establish that.

For example, 585 Online Retail customers crossed the line after June 1 and were active again at the end. A model of final status would answer a different question. See [the daily clock](scripts/lapse.py).

## Read the results

Both survival comparisons use a single historical starting date, different people for training, validation and test, and the same forecast grid for all models within each panel. We choose the family by **lowest validation integrated Brier score** (IBS), then report test results. Lower IBS means better average probability predictions for this task. It is not a universal quality grade.

| Panel | Eligible / first lapses | Selected model | Test C-index | Test IBS | Plain training KM IBS | Predicted / observed 30-day lapse |
|---|---:|---|---:|---:|---:|---:|
| Online Retail II, June 1 to December 9, 2011 | 1,288 / 1,145 | Survival forest | 0.723 | 0.0922 | 0.1484 | 32.3% / 42.6% |
| Dunnhumby, day 500 to 711 | 1,794 / 1,332 | XGBoost AFT | 0.796 | 0.1308 | 0.2220 | 35.9% / 40.1% |

Both beat their KM baselines yet **underestimate the first month's workload**. The C-index measures ranking, not the accuracy of those percentages. These are held-out customers at the same date, not proof of performance next season. The online lesson also replays three later dates with a separate 30-day classifier. The final scorecards use fresh features, not test labels. They have no future outcomes with which to validate their projections.

![Training cohorts and the fraction avoiding a first grocery lapse](assets/dunnhumby_km_by_segment.png)

**Revenue is a separate exam.** In Online Retail, validation chose PyMC. On test its mean absolute error was GBP 527.10 and total bias was -4.54%. The recent sales baseline won on both earlier replays. The overlapping windows are sensitivity checks, not independent seasons. In grocery, the recent sales rate itself won validation and had test MAE 352.63 in sales units. Neither result establishes a universal winner.

## Run locally

Use Python 3.12 from the repository root. The requirements pin the main dependencies. Notebook paths assume the kernel starts beside the notebook.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name survival-analysis-venv
python -m unittest discover -s tests -v
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=survival-analysis-venv survival-analysis-intro/notebooks/*.ipynb
```

The four synthetic customer-value notebooks run without external files. For the other five notebooks, place the following inputs **beside** the clone, not in it:

- [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): `../data/online_retail_II.csv`, combining the two sheets with the original headers. See [scripts and output map](scripts/README.md).
- [Dunnhumby, The Complete Journey](https://www.dunnhumby.com/source-files/): `../data/dunnhumby/`. See the [EDA notebook](dunnhumby/00_EDA_and_Business_Problem.ipynb) and [run instructions](dunnhumby/README.md).

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=survival-analysis-venv btyd_analysis/*.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=survival-analysis-venv *.ipynb dunnhumby/*.ipynb
```

If PyTensor on macOS reports a linker error for the obsolete `-ld64` option, prefix just the affected command with `CCC_OVERRIDE_OPTIONS='#x-ld64'`. This workaround is not a global installation step.

## Read further

- **First textbook:** Kleinbaum and Klein, [Survival Analysis: A Self-Learning Text](https://link.springer.com/book/10.1007/978-1-4419-6646-9). Pair it with the [ISLP Python survival lab](https://islp.readthedocs.io/en/stable/labs/Ch11-surv-lab.html).
- **Model criticism:** Frank Harrell's [Regression Modeling Strategies](https://hbiostat.org/rmsc/) and the [scikit-survival evaluation tutorial](https://scikit-survival.readthedocs.io/en/v0.27.0/user_guide/evaluating-survival-models.html). For forecasts that update over time, see [van Houwelingen and Putter](https://www.routledge.com/Dynamic-Prediction-in-Clinical-Survival-Analysis/Putter-van-Houwelingen/p/book/9781439835333).
- **Customer-base analysis:** Fader, Hardie and Ross, [The Customer-Base Audit](https://www.pennpress.org/9781613631607/the-customer-base-audit/), [Bruce Hardie's technical notes](https://brucehardie.com/notes/) and [PyMC-Marketing's BG/NBD walkthrough](https://www.pymc-marketing.io/en/stable/notebooks/clv/bg_nbd.html).
- **Campaign decisions:** Eva Ascarza, [Retention Futility](https://journals.sagepub.com/doi/10.1509/jmr.16.0163). Customers at highest risk need not benefit most from contact.

[MIT license](LICENSE) for repository code. External data sources have their own terms.
