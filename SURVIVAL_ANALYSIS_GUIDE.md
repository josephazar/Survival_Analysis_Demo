# Survival Analysis — Glossary & Definitions Guide

A practical reference for understanding survival analysis concepts, metrics, and how they differ from standard machine learning. Written for readers encountering survival analysis for the first time.

---

## Table of Contents

1. [What Is Survival Analysis?](#1-what-is-survival-analysis)
2. [Core Concepts](#2-core-concepts)
3. [How Survival Models Differ from Standard ML](#3-how-survival-models-differ-from-standard-ml)
4. [The Target Variable — What Are We Predicting?](#4-the-target-variable--what-are-we-predicting)
5. [Key Functions](#5-key-functions)
6. [Models Used in This Project](#6-models-used-in-this-project)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [How to Judge If a Model Is Trustworthy](#8-how-to-judge-if-a-model-is-trustworthy)
9. [Plain-English Cheat Sheet for Notebook Review Terms](#9-plain-english-cheat-sheet-for-notebook-review-terms)
10. [Glossary — Quick Reference](#10-glossary--quick-reference)

---

## 1. What Is Survival Analysis?

Survival analysis models **time until an event occurs**. Originally developed in medicine (time until death or relapse), it applies to any duration outcome:

| Domain | Event | Duration |
|--------|-------|----------|
| Medicine | Patient death | Days since diagnosis |
| Engineering | Machine failure | Hours of operation |
| HR | Employee resignation | Months since hire |
| **Customer analytics** | **Customer churn** | **Days since first purchase** |

The key question is not *"will the customer churn?"* (binary yes/no), but *"when will the customer churn, and what is their probability of still being active at day 30, 90, or 180?"*

A single deadline with mature labels may only need a classifier. Multiple deadlines or incomplete follow-up often favor survival analysis.

---

## 2. Core Concepts

Imagine four subscribers on Monday. One cancels Tuesday. One transfers out of our system Wednesday. Two remain through Friday. How many survived until Friday?

We know about **two** for sure. The transferred subscriber is not a known success or a known cancellation. We need some vocabulary to use what we did observe.

| Word | What it means | Question to ask |
|---|---|---|
| Origin or time zero | The instant the clock starts. | Signup, the end of onboarding, or today's close? |
| Event | A change we can define and observe. | Which timestamp would prove it happened? |
| Duration | Time from the origin to the event or the last confirmed event-free time. | Days or months? Calendar time or account age? |
| Right censoring | The event has not been observed by the end of follow-up. | Until when do we know the person was event-free? |
| Administrative censoring | A common cutoff stops observation. | Did later signups have less time to show the event? |
| Informative censoring | People disappearing from observation differ in future risk in ways the analysis does not account for. | Are struggling accounts more likely to migrate away? |
| Risk set | People being followed and still eligible just before an event. | Who could have an event right now? |
| Delayed entry | A person's clock started before we could observe them. | Can we reconstruct their age at entry? If not, consider a new clock. |
| Horizon | The length of the forecast. | Does everyone have enough potential follow-up to grade it? |
| Competing event | An exit that prevents the event of interest from happening first. | Did nonpayment already close the account before voluntary cancellation? |

**Censoring is an assumption as well as a column.** Standard KM assumes independent censoring within the population being estimated. With meaningful differences by cohort or covariates, consider stratification, conditional weighting or a sensitivity analysis. If a transfer itself ends the subscription, it may be an event instead. Decide before fitting.

## 3. How Survival Models Differ from Standard ML

| Team question | Target | What to do with a customer observed for just 20 days |
|---|---|---|
| Cancel by day 90? | Fixed-horizon binary outcome | Without a known event the label is not ready. In our simple classifier use fully matured cohorts, including successes and failures from the same dates. |
| When will they cancel? | Time and event indicator | Use the 20 observed days; censor there if event-free. |
| How much will they spend? | Money in a named future window | Wait for that complete window. No purchase during an observed window means zero, not missing. |
| Are they inactive now? | A dated status | Apply the agreed quiet-period rule to known transaction history. |

Survival analysis can use statistics **or** machine learning. A survival forest is both. For an explicit cancellation, a classifier and one minus a survival curve can address the same 90-day question. Compare them on the same eligible people. When renewals happen only at anniversaries, a discrete-time model of cancellation at renewal can be more natural than a smooth daily rate.

## 4. The Target Variable — What Are We Predicting?

### The pair to store

Store `(duration, event_observed)`. A value of `(30, 1)` means an event on day 30. A value of `(30, 0)` means follow-up stopped then without an observed event. It does **not** mean an event on day 30 or that one can never occur.

### Three retail timelines

At the end of grocery day 500, buyers last seen on days 486 to 500 inclusive are eligible. Let W = 14. Going forward, on each close check whether the gap since the latest purchase is **greater than W**. If the last receipt is on L, the first possible crossing is L + W + 1. A purchase that day resets the gap before the check. Once a crossing has happened, stop that customer's first-event clock.

| Receipts | First result | What to write |
|---|---|---|
| 486, then none | Day 501 is the fifteenth quiet day. | `(1, 1)` |
| 500, then 516 | Day 515 crossed the line. The return does not erase it. | `(15, 1)` |
| 500, then every 15 days through 710 | Each purchase arrives just in time. Observation ends on 711. | `(211, 0)` |

**Check yourself:** what if day 500 is followed by 515 and then nothing? The next possible crossing moves to day 530. The answer is `(30, 1)`. The [clock implementation](scripts/lapse.py) uses sorted gaps to avoid building a huge daily table.

A 30-day lapse probability concerns **any crossing within** those 30 days. It does not answer who is dormant **on** day 30. In a business that permits reactivation, use status labels or multiple states for that second question.

### Age-conditioned scoring

For a fixed-feature model whose clock started some time ago, let `a` be the customer's current age on that model's clock. Survival through another `h` days is:

```text
S_forward(h) = S(a + h) / S(a)
risk in next h days = 1 - S_forward(h)
```

If 80 of 100 comparable accounts survive to today and 60 of those original 100 make it through next month, then **60 / 80 = 75%** of today's survivors make it. Forecast risk is 25%, not 40%.

If the model starts **30 days after signup**, a 100-day subscriber has model age 70. For a model trained at a fresh landmark across eligible customers, the forecast starts at that landmark, so read `S(h)` directly. A ratio cannot update stale usage data. Rebuild appropriate features or use a dynamic model. Require a positive denominator and evidence at both times; show missing coverage instead of extending a flat tail.

## 5. Key Functions

- **Survival S(t):** probability of remaining free of the specified first event beyond t. It cannot increase. A flat tail with few people at risk does not prove a loyal subgroup.
- **Hazard h(t):** instantaneous event rate among people still at risk. A rate is not a probability. A weekly hazard cannot be read as a percentage of all original accounts.
- **Cumulative hazard H(t):** accumulated rate up to t. In continuous time, `S(t) = exp(-H(t))`.
- **Kaplan-Meier (KM):** start at one. At each event time multiply by `1 - events / people at risk`. In the Monday example the first step is `1 - 1/4 = 75%`. The transfer removes one from later risk sets without another step down. Under independent censoring the Friday estimate remains 75%, not a claim that we observed three successes.
- **Median:** first time estimated survival reaches or falls below half. If it never gets there, say “not reached”. A median is not a mean.
- **Restricted mean survival time (RMST):** area under the survival curve through a stated limit. Lesson 01 estimates 19.44 active days in the first 30. This answers a service-budget question even if the full lifetime mean cannot be estimated.
- **Cumulative incidence:** probability of one particular first event by a deadline in the presence of competing exits. Use Aalen-Johansen, not one minus a KM curve that censors competing exits, for the real-world probability. With a single event type, cumulative incidence is one minus survival.

## 6. Models Used in This Project

### Cox proportional hazards

A Cox model uses `h(t given X) = h0(t) × exp(beta · X)`. The baseline hazard carries the time pattern. The fitted coefficients describe how the rate compares with a reference profile. Libraries may center predictors, so check which profile defines the baseline.

**Example:** suppose comparable accounts have 10% risk by day 90. A hazard ratio of 1.24 corresponds under proportional hazards to `1 - 0.90^1.24`, about 12.2% risk. It is not a 24-point increase. The comparison holds other included variables fixed and does not tell us what would happen if we intervened.

**Proportional** means the hazard ratio is assumed constant over time, not that the baseline hazard is constant. Inspect residual trends and functional form. Stratify a troublesome category if it can have its own baseline; use time interactions if the association changes. A changing predictor (monthly usage) and a changing coefficient (usage matters more near renewal) are different ideas.

### Other families

| Family | What it learns | What to check |
|---|---|---|
| CoxNet | Cox coefficients with lasso and ridge shrinkage | Choose the penalty on validation data. Coefficient selection is not evidence of causality. |
| Random survival forest | An ensemble of survival trees | Nonlinearity and interactions are possible, but sparse leaves and drift can hurt calibration. |
| Gradient boosting survival | Trees added in sequence to improve a survival objective | Tune complexity before testing. A ranking score is not itself a probability. |
| Accelerated failure time (AFT) | `log(T) = f(X) + scale × noise` | Specify the noise distribution. Here XGBoost learns f with trees. A censoring time is a lower bound, not a known failure. |
| BG/NBD and Gamma-Gamma | Expected future transactions and spend per transaction | For irregular purchasing, not an observed cancellation date. See the [BTYD guide](btyd_analysis/LESSONS_LEARNED.md). |
| Markov reward model | Transitions among states and their economic rewards | Does the current state capture enough history? Can inactive shoppers return? |

## 7. Evaluation Metrics

### Who tends to go first?

**Harrell's C-index** compares orderable pairs. An exit at day 10 can be compared with someone censored on day 30. A censoring at day 5 and an exit at day 10 do not tell us who exited first. Censored customers therefore contribute to some pairs. Credit a tied prediction by half. Scores below 0.5 are possible; check the sign of the scores. High C says nothing about whether an offer works.

**IPCW** stands for inverse probability of censoring weighting. The denominator is the probability of **remaining uncensored**, not the probability of being censored. Under marginal independent censoring, if `G(t)` is the probability of remaining observable through t, Uno's comparable-pair weights use `1/G(t)^2` at the earlier event time. At 80% observability the weight is about 1.56, because both people need to be observable. Estimate the censoring distribution on training data; avoid a nearly zero denominator. Marginal weights are not a cure for informative censoring.

**Cumulative/dynamic AUC** compares people with an event by a horizon to those still event-free beyond it. The summary returned by scikit-survival weights the curve using changes in survival, not a simple average of displayed AUCs. Plot the horizons your team actually uses.

### Can we trust the percentages?

**Calibration** asks: among accounts given about 30% risk, do about 30% experience the event by the deadline? Compare the average prediction with an estimate on the **same people and horizon**. Use raw fractions with complete follow-up, or appropriate censoring-aware estimates otherwise. Check both the portfolio and meaningful subgroups.

**Brier score** is the mean squared error of the probability against a zero or one outcome. For an uncensored binary outcome:

| Forecast | Outcome | Squared error |
|---|---:|---:|
| 0.50 | 0 or 1 | 0.25 |
| 1.00 | 0 | 1.00 |
| 0.20 | 1 | 0.64 |

If 20 of 100 customers leave and everyone was given 20% risk, the overall rate matches exactly but Brier error is `0.2 × 0.64 + 0.8 × 0.04 = 0.16`. It measures **probability accuracy**, reflecting both calibration and discrimination. With censoring use suitable weights.

**Integrated Brier score (IBS)** summarizes that error over a stated time interval. Lower is better on the same endpoint, people and grid. Compare with training KM and a business baseline. There is no universal excellent cutoff. A rare event can make a weak forecast look impressive.

See [scikit-survival's worked examples](https://scikit-survival.readthedocs.io/en/v0.27.0/user_guide/evaluating-survival-models.html) and [lifelines recipes](https://lifelines.readthedocs.io/en/latest/Examples.html).

## 8. How to Judge If a Model Is Trustworthy

1. Write down who qualifies, when, the event, horizon and intended decision. Work out three timelines by hand.
2. Remove data after the decision. Recreate features, available training outcomes and preprocessing. Nothing that could affect the forecast should change.
3. Pick model family, parameters and thresholds before the exam. A random split of customers at one date tests different people, not a new season.
4. Check ranking, calibration, probability error, coverage, uncertainty and performance relative to a simple baseline. Explain every excluded row.
5. Freeze the model and replay later months. Repeated customers need customer-level uncertainty estimates.
6. Measure incremental margin with a randomized holdout before scaling outreach. [Review the practical checklist](LESSONS_LEARNED.md).

## 9. Plain-English Cheat Sheet for Notebook Review Terms

This section translates the exact phrases used in the intro notebooks and review notes. Read it as a "what does this mean, and what do I do with it?" guide.

| Phrase | Plain English | How to use it | Watch out |
|---|---|---|---|
| **Numerical claim** | Any number written in markdown, a title, or a conclusion: "C-index = 0.72", "median = 8 days", "tier churn = 75%". | Every number in the story should be produced by a nearby code cell or artifact. If the notebook is rerun, the text should still be true. | Stale markdown is common after reruns. Treat hard-coded numbers as promises that need checking. |
| **Notebook output** | The printed tables, plots, and metrics saved inside a Jupyter notebook after code execution. | Use outputs to make the notebook readable on GitHub without forcing the reader to rerun everything. | Outputs can be old. A publish pass should execute notebooks top-to-bottom and check for error outputs. |
| **Markdown claim** | Explanatory text in a notebook, not code. | Use markdown to interpret results in business language: what changed, why it matters, and what decision follows. | Markdown can overclaim. If it says "the model is calibrated", there should be calibration evidence below it. |
| **Spot-check** | A quick targeted verification that important numbers in the prose match the code outputs. | Use it after edits to catch obvious drift: p-values, C-index, medians, tier counts, and risk estimates. | Spot-checking is not a full test suite. It complements, but does not replace, executing notebooks and running tests. |
| **KM shortcut example** | A teaching example that compares Kaplan-Meier against naive shortcuts like "drop censored rows" or "treat censored as non-events". | Use it to show why survival analysis is needed: censored customers still contain partial information. | Shortcuts often look reasonable but bias durations or event rates. |
| **Kaplan-Meier (KM)** | A simple step-by-step estimate of "what fraction are still event-free over time?" | Use KM for baseline survival curves, segment comparisons, and censoring-aware observed rates by risk tier. | KM is descriptive. It does not control for covariates unless you split into groups manually. |
| **Activation median / median survival time** | The time when the survival curve crosses 50%. For activation, it is the day when half the users have activated. | Use it as a simple business summary: "half of users activate by day 8." | If the curve never reaches 50%, the median is not observed. Do not invent it. |
| **Log-rank test** | A statistical test asking whether two or more survival curves are different. | Use it after plotting KM curves by segment to check whether the gap is larger than random noise. | It is not an effect size and not causal. Pair it with medians, survival probabilities, or business impact. |
| **p-value** | Under a "no real difference" assumption, the chance of seeing a result this extreme or more extreme. | Use it as a signal to look closer, especially in log-rank and PH diagnostics. | It is not "the probability the model is right." Tiny p-values can come from huge samples and trivial effects. |
| **Cox model / Cox PH** | A survival model that estimates how features multiply the current event rate. | Use it when you need interpretable drivers and a survival curve per customer. | It assumes proportional hazards. Check that assumption before quoting hazard ratios too confidently. |
| **C-index** | A ranking score: did the model assign higher risk to the customer who churned sooner? | Use it to judge whether risk ordering is useful for prioritization. Compare with a realistic baseline. | It is not calibration. A model can rank well but give bad probabilities. Audit timing at any score. |
| **PH test / proportional hazards test** | A diagnostic for whether a Cox feature's effect stays roughly constant over time. | Use it before treating hazard ratios as stable business drivers. A small p-value means "inspect this feature." | It is a screen, not a verdict. Multiple features mean multiple tests, so one small p-value can happen by chance. |
| **Leakage** | A feature accidentally knows the answer because it uses future information or encodes the target. | Audit every feature by asking: "Would I know this at prediction time?" If not, remove or rebuild it around a landmark. | Leakage can look like a genuine model improvement. Too-good C-index jumps are a major warning sign. |
| **C-index jump from leakage** | The model score improves sharply after adding a forbidden future-looking feature. | Use deliberate leakage examples as teaching tests: they show what a suspicious metric looks like. | A small jump can still be dangerous. Mild leakage can ship because it looks plausible. |
| **End-to-end project** | A complete modeling story: define cohort, split data, fit/tune model, evaluate, score customers, explain the decision. | Use it as the template for real work, not just a demo. The final output should be an action table or scorecard. | Do not optimize every step on the test set. Use train for fitting, validation for choices, test once for reporting. |
| **Tier table / risk tiers** | A scorecard summary that groups customers into action buckets such as Monitor, Watchlist, Priority review. | Use tiers to turn survival predictions into operational decisions and capacity planning. | Freeze cutoffs on train. Do not recompute percentiles separately on each scoring batch or the meaning of a tier will drift. |
| **Calibration table** | A table comparing predicted event risk with observed event rates at a horizon. | Use it to answer: "When the model says 30% risk, does about 30% happen?" | With censoring, use Kaplan-Meier or IPCW methods. Complete-case rates can be biased. |

### Minimal Workflow for Using These Terms

1. Start with **KM** to understand the raw time pattern and censoring.
2. Use **median survival / activation** only if the curve actually crosses 50%.
3. Use a **log-rank test** to compare raw segment curves, but report effect size too.
4. Fit **Cox PH** when you want interpretable feature effects and survival curves.
5. Check **PH tests** before quoting hazard ratios as stable drivers.
6. Evaluate ranking with **C-index**, then evaluate probability quality with calibration/Brier-style checks.
7. Hunt for **leakage** whenever metrics jump too high or features reference the study end.
8. Convert predictions into a **tier table** only after thresholds are chosen without touching test data.

## 10. Glossary — Quick Reference

| Term | Simple definition |
|------|-----------|
| **AFT (Accelerated Failure Time)** | A survival model that directly models log(survival time) as a function of features plus noise. Features "speed up" or "slow down" the time to event. |
| **Age-Conditioned Survival Scoring** | Scoring future survival for a customer who is already alive today. If the model clock starts at signup and the customer is age `a`, use `S(a + Δ) / S(a)`, not `S(Δ)`. |
| **Activation Median** | In an activation notebook, the time by which 50% of users have activated. Same idea as median survival time, but the event is activation instead of churn. |
| **Baseline Hazard h₀(t)** | The hazard function when all feature values are zero. In Cox models, individual hazards are this baseline multiplied by exp(βX). |
| **BG/NBD Model** | Beta-Geometric/Negative Binomial Distribution — a probabilistic model for predicting customer purchase frequency and alive probability. |
| **Brier Score** | A probability accuracy metric measuring the squared difference between predicted survival probabilities and actual outcomes at a specific time. Lower is better. |
| **BTYD (Buy Till You Die)** | A family of probabilistic models (BG/NBD, Pareto/NBD) for non-contractual customer behavior. Models when customers are "alive" vs "dead." |
| **Calibration Table** | A table comparing predicted risk with observed risk at a fixed horizon. In survival analysis, observed risk should handle censoring, often with Kaplan-Meier. |
| **C-index (Concordance Index)** | The proportion of comparable pairs where the model correctly identifies who churns first. Measures ranking accuracy. Range: 0 to 1; random ranking averages 0.5. |
| **Censoring** | When the true survival time is unknown because the study ended or the customer was lost to follow-up. The customer was observed to survive *at least* this long. |
| **Churn Window** | A policy allowance: 45 quiet days online or 14 in grocery. The next quiet close triggers a lapse. |
| **CLV (Customer Lifetime Value)** | Usually discounted expected net contribution. A finite revenue forecast is only a proxy. |
| **Conditional Survival** | The probability of surviving an additional period given survival up to a previous time. Formula: `Forward survival = S(s + t) / S(s)`. |
| **Cox PH (Cox Proportional Hazards)** | A semi-parametric survival model that assumes features multiply the baseline hazard by constant factors (hazard ratios). |
| **CoxNet** | Cox PH with elastic net regularization (L1 + L2 penalty) to handle correlated features and perform feature selection. |
| **Duration** | Synonym for survival time — the time from the chosen origin to event (churn) or censoring. |
| **Event Indicator** | Binary variable: 1 if the event (churn) was observed, 0 if censored. |
| **Feature Leakage** | When a model input encodes information about the target variable, inflating apparent performance. Example: using a final purchase gap to forecast an earlier lapse. A past-only model feature is not automatically leakage. |
| **Gamma-Gamma Model** | A probabilistic model for predicting the monetary value of future transactions, conditional on the customer being alive. |
| **Gradient Boosting Survival** | An ensemble method that sequentially builds weak models to correct previous errors, adapted for censored survival outcomes. |
| **Hazard Function h(t)** | The instantaneous rate of the event occurring at time t, conditional on surviving to time t. Higher hazard = higher immediate risk. |
| **Hazard Ratio (HR)** | exp(β) from a Cox model. Above 1 indicates a higher fitted event rate, not a causal effect. |
| **IBS (Integrated Brier Score)** | Probability error integrated over a defined time interval. Compare to a baseline on the same grid. |
| **IPCW (Inverse Probability of Censoring Weighting)** | A correction technique that up-weights observations that are less likely to be observed (more likely censored), reducing bias in evaluation metrics. |
| **Kaplan-Meier (KM) Estimator** | A non-parametric estimator of the survival function. Makes no distributional assumptions. Plotted as a step function. |
| **KM Shortcut Example** | A teaching comparison showing why naive shortcuts, such as dropping censored rows, give biased answers compared with Kaplan-Meier. |
| **Log-rank Test** | A test for whether two or more survival curves differ. It compares observed vs expected events over time. It is evidence of a difference, not a business effect size or causal proof. |
| **Markdown Claim** | A number or interpretation written in notebook text. It should be backed by nearby code output and updated after reruns. |
| **Median Survival Time** | The time when S(t) first reaches or falls below 0.5 — the point where half the population has experienced the event. |
| **Notebook Output** | The saved printed tables, plots, and metrics from executed notebook cells. Outputs make notebooks readable on GitHub but must be refreshed before publishing. |
| **One-Timer** | A customer with exactly one observed purchase so far. We cannot know they never return. |
| **Partial Likelihood** | The likelihood function used by Cox models. It considers only the *order* of events, not exact event times, and naturally accounts for censored observations. |
| **PCA (Principal Component Analysis)** | Dimensionality reduction technique used to visualize the training clusters. |
| **PH Test** | A proportional-hazards diagnostic. It checks whether a Cox feature's hazard ratio appears to change over time. A small p-value means inspect the feature. |
| **p-value** | A measure of how surprising the data would be if the null hypothesis were true. It is not the probability that the model or hypothesis is true. |
| **Proportional Hazards Assumption** | The assumption that hazard ratios are constant over time. If violated, time-varying coefficients or stratification may be needed. |
| **Random Survival Forest (RSF)** | An ensemble of survival trees. Each tree splits data to maximize survival difference between groups. No proportional hazards assumption required. |
| **RFM (Recency, Frequency, Monetary)** | A customer segmentation framework based on how recently, how often, and how much a customer has purchased. |
| **Right Censoring** | The most common type of censoring: the event has not yet occurred by the end of the study. The true survival time is somewhere beyond the observed time. |
| **Risk Score** | A model's predicted relative risk for a customer. Higher scores indicate higher churn risk. Used for ranking, not as a probability. |
| **Risk Set** | At any time t, the set of all customers who have not yet experienced the event or been censored. This is the denominator in survival calculations. |
| **Risk Tier / Tier Table** | An operational grouping of scored customers, such as Monitor or Priority review. Cutoffs should be chosen on train/validation data and then frozen for test or production scoring. |
| **S(t) — Survival Function** | P(T > t) — the probability of surviving beyond time t. Starts at 1.0 and decreases over time. |
| **Spot-check** | A targeted manual check that key markdown numbers match code outputs. Useful before publishing, but not a replacement for full notebook execution and tests. |
| **Survival Curve** | A plot of S(t) over time. A steep initial drop indicates high early churn; a flat tail may just have few people left. |
| **TD-AUC (Time-Dependent AUC)** | AUC computed at a specific time point, measuring how well the model separates those who experienced the event by that time from those who did not. |
| **Temporal Split** | A train/test split based on time (train on earlier data, test on later data) rather than random splitting. Still check label maturity. |
| **Two-Stage Model** | A design with two linked predictions. Our conversion and survival exercises are separate, not a cascade. |

---

*This guide accompanies the Customer Churn Survival Analysis project. For implementation details, see `customer-survival-analysis.ipynb` and the project `README.md`.*
