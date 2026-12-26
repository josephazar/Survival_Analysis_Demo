"""An out-of-time, out-of-customer 180-day revenue challenge shared by both panels.

Input: one row per customer and calendar day, columns customer_id, day, sales.
Day numbers start at one. At each origin retain all observed history; also build fixed-width trailing features.
"""
import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

HORIZON = 180
LOOKBACK = 150


def split(ids):
    # A stable random assignment per ID, independent of future purchases or future entrants.
    return pd.Series(ids).map(
        lambda uid: np.random.default_rng([42, int(uid)]).choice(
            ["train", "val", "test"], p=[0.6, 0.15, 0.25]))


def features(daily, origin):
    if origin < LOOKBACK:
        raise ValueError("Insufficient history for a complete lookback")
    past = daily[daily.day <= origin]
    by = past.groupby("customer_id")
    x = by.agg(first=("day", "min"), last=("day", "max"), days=("day", "size"),
               total=("sales", "sum"), mean=("sales", "mean"))
    repeats = past[past.day > by.day.transform("min")]
    x["monetary_value"] = repeats.groupby("customer_id").sales.mean()
    x["frequency"] = x.days - 1
    x["recency"] = x["last"] - x["first"]
    x["T"] = origin - x["first"]
    x["silent"] = origin - x["last"]
    for days in (30, 90, LOOKBACK):
        recent = past[past.day > origin - days].groupby("customer_id")
        x[f"sales_{days}"] = recent.sales.sum()
        x[f"days_{days}"] = recent.size()
    return x.drop(columns=["first", "last"]).fillna(0.0)


def realized(daily, origin, ids, available_through):
    if origin + HORIZON > available_through:
        raise ValueError("Unmatured revenue labels")
    future = daily[daily.day.between(origin + 1, origin + HORIZON)]
    return future.groupby("customer_id").sales.sum().reindex(ids, fill_value=0.0)


def expected_count(bg, x, horizon):
    """Integrate over the posterior dropout coin given survival.

    Given rate lambda and dropout probability p, the expected future count
    while alive is (1-exp(-lambda*p*h))/p. Integrate lambda analytically,
    then average over p ~ Beta(a, b+frequency) by Gauss-Jacobi quadrature.
    This avoids the log of a negative hypergeometric term at frequency zero
    for some fits with a+b < 1 in lifetimes 0.11.3.
    """
    from scipy.special import roots_jacobi

    r, alpha, a, b = bg.params_[["r", "alpha", "a", "b"]]
    result = pd.Series(index=x.index, dtype=float)
    for n, rows in x.groupby("frequency"):
        nodes, weights = roots_jacobi(64, b + n - 1, a - 1)
        p = (nodes + 1) / 2
        scaled = horizon / (alpha + rows["T"].to_numpy()[:, None])
        counts = -np.expm1(-(r + n) * np.log1p(scaled * p)) / p
        result.loc[rows.index] = counts @ (weights / weights.sum())
    alive = bg.conditional_probability_alive(x.frequency, x.recency, x["T"])
    return result * np.asarray(alive).reshape(-1)


def btyd(history, scoring, penalty):
    # Include one-time buyers in the transaction model. For their missing repeat
    # value, use the fitted population mean, not a hard-coded zero.
    bg = BetaGeoFitter(penalizer_coef=penalty)
    bg.fit(history.frequency, history.recency, history["T"])
    repeat = history[(history.frequency > 0) & (history.monetary_value > 0)]
    gg = GammaGammaFitter(penalizer_coef=0)
    gg.fit(repeat.frequency, repeat.monetary_value)
    if gg.params_["q"] <= 1:
        raise ValueError("No finite population mean for spend")
    count = expected_count(bg, scoring, HORIZON)
    value = gg.conditional_expected_average_profit(scoring.frequency, scoring.monetary_value)
    return count * value


def evaluate(y, predictions):
    rows = {}
    for name, pred in predictions.items():
        assert pred.index.equals(y.index) and np.isfinite(pred).all()
        top = pred.nlargest(int(np.ceil(0.1 * len(y)))).index
        rows[name] = dict(mae=mean_absolute_error(y, pred),
                          rmse=root_mean_squared_error(y, pred),
                          total=pred.sum(), bias_pct=100 * (pred.sum() / y.sum() - 1),
                          top_decile_pct=100 * y.loc[top].sum() / y.sum())
    return pd.DataFrame.from_dict(rows, orient="index")


def forecast(daily, end, penalty=0.0, extra=None):
    if daily.duplicated(["customer_id", "day"]).any():
        raise ValueError("Aggregate to one row per customer-day first")
    first = daily[daily.day <= end - HORIZON].customer_id.drop_duplicates().sort_values()
    groups = split(first).set_axis(first.to_numpy()).rename("split")
    train_day, val_day, test_day = (end - k * HORIZON for k in (3, 2, 1))
    initial = features(daily, train_day)
    X = initial[groups.loc[initial.index].eq("train")]
    y = realized(daily, train_day, X.index, val_day)
    models = {
        "Linear": LinearRegression(),
        "Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=42, n_jobs=4),
        "XGBoost": XGBRegressor(n_estimators=160, learning_rate=0.04, max_depth=3, random_state=42),
    }
    for model in models.values():
        model.fit(X, y)

    def predict(origin, fold):
        current = features(daily, origin)
        cohort = groups.loc[current.index]
        train = current[cohort.eq("train")]
        scoring = current[cohort.eq(fold)]
        pred = pd.DataFrame(index=scoring.index)
        pred["RunRate"] = scoring[f"sales_{LOOKBACK}"] * HORIZON / LOOKBACK
        for name, model in models.items():
            pred[name] = model.predict(scoring).clip(min=0)
        pred["Lifetimes"] = btyd(train, scoring, penalty)
        if extra is not None:
            pred["PyMC"] = extra(train, scoring)
        return pred

    validation = predict(val_day, "val")
    val_metrics = evaluate(realized(daily, val_day, validation.index, test_day), validation)
    winner = val_metrics.mae.idxmin()
    print("Selected on validation MAE:", winner)
    test = predict(test_day, "test")
    actual = realized(daily, test_day, test.index, end)
    test_metrics = evaluate(actual, test)
    report = test.assign(actual=actual, origin=test_day)
    assignment = groups.rename_axis("customer_id").reset_index()
    return winner, val_metrics, test_metrics, report, assignment


def date_sensitivity(daily, end, penalty=0.0, extra=None):
    """Shift the whole development calendar, including model choice, not just the labels."""
    rows = []
    for shift in (20, 10):
        winner, _, test, report, _ = forecast(daily, end - shift, penalty=penalty, extra=extra)
        for name, result in test.iterrows():
            rows.append(dict(origin=end-shift-HORIZON, customers=len(report), model=name,
                             selected=name == winner, **result.to_dict()))
    return pd.DataFrame(rows)
