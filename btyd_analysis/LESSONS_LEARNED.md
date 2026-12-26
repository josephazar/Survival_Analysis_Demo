# Field guide: is this customer still buying?

A customer orders coffee every Friday, then goes quiet for a month. Another buyer orders once each winter. We see the same month of silence. Should we draw the same conclusion?

**Buy Till You Die (BTYD)** models treat permanent dropout as hidden. They infer a buying rhythm and a probability of continued activity from the history we actually see. They do not observe cancellation. For an explicit exit, start with [the subscription comparison](Contractual_Churn_vs_BTYD_and_Survival.ipynb). For an alert after a specified number of quiet days, use [the retail lapse definition](../customer-survival-analysis.ipynb).

## 1. Draw a timeline before computing RFM

A customer buys twice on day 1, again on day 8 and once more on day 18. We score at day 28. With daily aggregation:

| Quantity | Value | Why |
|---|---:|---|
| Purchase occasions | 3 | Collapse orders on the same day. |
| Frequency | 2 | Exclude the first purchase day. |
| Recency | 17 | Last purchase minus first purchase, **not** days since last purchase. |
| T | 27 | End of history minus first purchase. |
| Silence | 10 | T minus recency. |
| Monetary value | Average spend on days 8 and 18 | Sum within day first, then omit the acquisition day. |

Check these units when comparing packages. The [Lifetimes story](BTYD_Intro_End_to_End_Project.ipynb) uses a library helper. The [Bayesian story](BTYD_Intro_End_to_End_Project_PyMC.ipynb) reconstructs the same columns by hand.

## 2. Read BG/NBD as two hidden customer habits

While active, each person has their own buying rate. After a repeat purchase they can permanently stop, with a personal dropout probability. The model describes variation across customers using Gamma and Beta distributions. The two processes are assumed independent. Scheduled invoices, holidays, promotional bursts and changes in the business can violate the story.

- **P(alive)** is the probability that the buying process has not stopped given observed history. It is not the chance of a purchase next month. A slow buyer can be active without ordering.
- **Expected purchases** is a count averaged across possible futures. A forecast of 0.6 purchases is not a 60% chance of buying.
- **No new purchases** is a conditional scenario. Hold frequency and recency fixed and let T grow. A new purchase requires a new calculation. The chart is not a conventional survival curve.

For a customer with no repeats, classic BG/NBD gives P(alive) = 1 by construction. Do not rank that customer as certain to buy. Keep one-time buyers in the transaction fit. In repeat-only action examples, report how many people were excluded. In the shared revenue benchmark they are included and borrow a population spend estimate.

Selecting only active buyers can suppress apparent dropout. Do not remove histories simply because the buyer appears to have stopped. Conversely, observing concentrated scores is not proof of permanent loyalty. The grocery diagnostic reports the share of repeat buyers above 0.99; check ranking and calibration rather than treating a small fitted parameter as a mathematical disqualification.

## 3. Check mathematics and numerics separately

**Gamma-Gamma** uses repeat-purchase values to estimate a customer's average spend, shrinking sparse histories toward the population. The population mean `p × v / (q - 1)` requires q greater than one. Check this before borrowing that mean. Near-zero linear correlation between frequency and average spend does not establish independence. Plot spend by frequency and tenure, and compare realized revenue by segment.

**BG/NBD** has no universal minimum acceptable a of 0.05. Some parameter combinations can cause nonfinite predictions for one-time buyers in a particular implementation. Never silently drop those buyers. The [shared revenue code](../scripts/revenue.py) computes expected counts by averaging over the customer's dropout probability using numerical integration. [Small tests](../tests/test_clocks.py) compare the calculation to the package on a well-behaved example and exercise a difficult case.

**Regularization** can stabilize a fit but also move it. A squared penalty depends on the scale of the parameters inside the optimizer. Lifetimes rescales time in the BG/NBD fit. Do not reconstruct that penalty by squaring the printed alpha in days. Compare solutions on validation data. Simulation lets us check planted parameters; one successful recovery experiment does not establish real-world validity.

## 4. Give finance a fair exam

Think of three envelopes: earlier sales for supervised training labels, later sales to select the method, final sales for grading. Never give the model the last envelope, even for different customers.

1. State the outcome: 180 days of positive receipts here. Returns are excluded rather than netted. This is neither profit nor discounted lifetime contribution.
2. Assign customers to stable groups. At each origin include buyers already seen. A customer's lack of observed sales during a complete future window is a zero.
3. Fit supervised models with labels already mature. In the two real-panel challenges, BTYD updates population parameters using training buyers' histories available at each origin. The supervised fits remain fixed. This compares two stated deployment recipes, not just algorithms.
4. Compare with a recent spending rate. Report mean absolute error, sensitivity to large misses (RMSE), aggregate bias and the share of actual revenue captured by the highest-ranked tenth. The last measure is about prioritization, not incremental revenue.
5. Resample the same customers for each competing forecast. A paired interval crossing zero is a reason for caution, not proof the methods are equivalent. Replay more seasons.

**Three different answers:** in the synthetic story, Lifetimes has lower average error than the forest but higher aggregate bias. The [Online Retail](../clv-prediction-benchmark.ipynb) validation choice is PyMC, narrowly ahead of Lifetimes. In [grocery](../dunnhumby/README.md), repeating the recent rate wins validation. Do not teach “ML always wins” or its reverse.

## 5. Separate expected value from actual receipts

MAP gives the mode of the posterior. MCMC produces draws representing uncertainty under the chosen likelihood and priors. Priors need plausible units. Assess divergences, chain agreement, effective sample sizes, traces and sensitivity. Four chains, R-hat below 1.01 and bulk ESS above 400 are practical checks here, not proof of adequate prediction.

There are two different intervals:

- An interval for **expected revenue** varies the fitted parameters. Even very narrow uncertainty about the mean does not make an individual receipt predictable.
- A **posterior predictive interval** also draws whether the buyer is active, their buying rate, the potential number of purchases, dropout and spend. Simulate zeros. Sum within a simulated future before computing portfolio percentiles.

The PyMC lesson sees 72.5% with zero future sales versus 70.7% simulated. Actual sales of 52,258 fall inside the simulated portfolio interval. One period cannot establish long-run coverage. A common external shock might move customers together.

Units matter: in these examples expected purchases use days, while the CLV helpers apply monthly discounting over six months. The revenue exam uses an explicit 180-day count times expected spend without a discount. To estimate profit, account for margin, fulfillment, service costs and the timing of cash flows.

## 6. Compare implementations, not two versions of the truth

From the repository root with [Online Retail II installed](../README.md#run-locally):

```bash
python btyd_analysis/01_data_prep.py
python btyd_analysis/02_lifetimes_analysis.py
python btyd_analysis/03_pymc_analysis.py
python btyd_analysis/04_comparison.py
```

These scripts compare the same 5,878 histories. Of these, 4,189 have repeats. Compare P(alive) among repeat customers separately so identical one-time scores do not mask disagreement. Treat distributions as paired observations, not two independent samples. Full-history forecasts are illustrations. The separate Lifetimes count check holds out 180 days. For a common forward revenue comparison, use the revenue notebook instead.

![Agreement of the two libraries, not agreement with realized sales](../assets/btyd_library_agreement.png)

The plotted estimates are close. Two implementations can still agree on a bad business assumption. File names and API fields that refer to “profit” contain spend here because the inputs contain sales, not margin.

## 7. Make the Markov model earn its keep

The [Markov story](LTV_Markov_Intro_End_to_End_Project.ipynb) uses monthly engagement states and gross margin rewards. The next state is assumed to depend on the current state, not the whole past. Test that simplification by comparing transitions for long-standing and newly arrived members of the same state.

- A row summing to one checks arithmetic. Check transition counts, rare states and changes over calendar time. Never replace an unsupported transition row with all zeroes.
- A silent recency bucket and a low-engagement tier are different. A shopper who can return belongs in a nonabsorbing state. The synthetic **Churned** state is terminal by design; a grocery lapse is not.
- Freeze both transitions and margins through month 11. Start from the month-11 mix and project months 12 to 17. Total margin is 2.04% high even though individual months differ by more. Refit all months only after grading.
- Resample whole customers for uncertainty. A discounted infinite-horizon value depends on transition stability, a convergent discounted series and the reward timing convention.
- Subtract campaign costs and vary the assumed response. A transition change on paper is not a measured treatment effect. Test it against randomized controls in the eligible group.

For the underlying formulas, see [Hardie's BG/NBD activity note](https://brucehardie.com/notes/021/palive_for_BGNBD.pdf), [Gamma-Gamma derivation](https://brucehardie.com/notes/025/gamma_gamma.pdf) and [PyMC-Marketing examples](https://www.pymc-marketing.io/en/stable/notebooks/clv/bg_nbd.html).
