"""A common, single-snapshot benchmark for first lapse on either retail panel."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.special import ndtr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv


def aft_data(X, y):
    # A censored time is a lower bound, not an observed failure.
    return xgb.DMatrix(X, label_lower_bound=y["time"],
                       label_upper_bound=np.where(y["event"], y["time"], np.inf))


@dataclass
class Model:
    family: str
    fitted: object
    parameter: float | int | None = None

    def predict(self, X, times=None):
        """Return a ranking score or one survival probability per requested time."""
        if self.family == "XGBoost_AFT":
            median = self.fitted.predict(xgb.DMatrix(X), iteration_range=(0, self.parameter))
            if times is None:
                return -median
            return ndtr((np.log(median[:, None]) - np.log(times)) / 1.2)
        if self.family == "CoxPH":
            if times is None:
                return self.fitted.predict_partial_hazard(pd.DataFrame(X)).to_numpy()
            return self.fitted.predict_survival_function(pd.DataFrame(X), times=times).to_numpy().T
        kwargs = {"alpha": self.parameter} if self.family == "CoxNet" else {}
        if times is None:
            return self.fitted.predict(X, **kwargs)
        functions = self.fitted.predict_survival_function(X, **kwargs)
        return np.stack([fn(times) for fn in functions])


def fit(name, X, y, parameter=None, validation=None):
    if name == "CoxPH":
        frame = pd.DataFrame(X).assign(duration=y["time"], event=y["event"])
        fitted = CoxPHFitter(penalizer=0.1).fit(frame, "duration", "event")
    elif name == "CoxNet":
        fitted = CoxnetSurvivalAnalysis(
            l1_ratio=0.5, fit_baseline_model=True, max_iter=50000,
            alphas=[parameter] if parameter is not None else None, alpha_min_ratio=0.01,
        ).fit(X, y)
    elif name == "RSF":
        fitted = RandomSurvivalForest(n_estimators=300, max_depth=10, min_samples_leaf=10,
                                      n_jobs=4, random_state=42).fit(X, y)
    elif name == "GBSA":
        fitted = GradientBoostingSurvivalAnalysis(n_estimators=parameter, max_depth=3,
                                                   learning_rate=0.05, random_state=42).fit(X, y)
    elif name == "XGBoost_AFT":
        options = {}
        if validation is not None:
            options = dict(evals=[(aft_data(*validation), "validation")], early_stopping_rounds=30)
        fitted = xgb.train(dict(objective="survival:aft", aft_loss_distribution="normal",
                                aft_loss_distribution_scale=1.2, tree_method="hist", seed=42,
                                learning_rate=0.05, max_depth=4, min_child_weight=10,
                                eval_metric="aft-nloglik", nthread=4),
                           aft_data(X, y), num_boost_round=parameter or 500,
                           verbose_eval=False, **options)
        if validation is not None:
            parameter = fitted.best_iteration + 1
    else:
        raise ValueError(name)
    return Model(name, fitted, parameter)


def respect_clock(probs, frame, times, window):
    """The first possible lapse may be weeks away even when no purchase follows."""
    earliest = window + 1 - frame["days_inactive_at_t0"].to_numpy()
    return np.where(times < earliest[:, None], 1.0, probs)


def select(X, y, Xv, yv, raw_val, window, grid, include_aft):
    def score(model):
        survival = respect_clock(model.predict(Xv, grid), raw_val, grid, window)
        return float(integrated_brier_score(y, yv, survival, grid))

    path = fit("CoxNet", X, y).fitted
    net = min((Model("CoxNet", path, float(a)) for a in path.alphas_), key=score)
    boost = min((fit("GBSA", X, y, n) for n in (100, 200, 300)), key=score)
    models = [fit("CoxPH", X, y), net, fit("RSF", X, y), boost]
    if include_aft:
        models.append(fit("XGBoost_AFT", X, y, validation=(Xv, yv)))
    scores = {model.family: score(model) for model in models}
    winner = min(models, key=lambda model: scores[model.family])
    return models, scores, winner


def benchmark(features, outcomes, today, key, followup, window, include_aft=False,
              selection_file=None):
    """Compare customers at one landmark. This does not measure calendar drift."""
    assert features[key].is_unique and today[key].is_unique
    labels = outcomes.set_index(key).loc[features[key]]
    y = Surv.from_arrays(labels.event_observed.astype(bool), labels.event_time.astype(float))
    tv, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y["event"])
    train, val = train_test_split(tv, test_size=0.25, random_state=42, stratify=y["event"][tv])
    X = features.drop(columns=key).replace([np.inf, -np.inf], np.nan)
    assert not set(X).intersection({"event_time", "event_observed", "last_overall", "gap_to_end"})
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    Xt = scale.fit_transform(X.iloc[train])
    # Set the operational horizons before model selection.
    horizons = np.array([30, 60, 90, 180])
    if horizons.max() >= followup or np.sum(y["time"][train] >= horizons.max()) < 10:
        raise ValueError("Insufficient follow-up for the requested horizons")
    grid = np.unique(np.r_[np.linspace(10, followup - 1, 25), horizons])
    models, validation, winner = select(
        Xt, y[train], scale.transform(X.iloc[val]), y[val], X.iloc[val], window, grid, include_aft)
    if selection_file is not None:
        decision = dict(rule="minimum validation IBS", validation=validation,
                        chosen=winner.family, parameter=winner.parameter,
                        horizon_days=horizons.tolist(), grid=grid.tolist(), window=window)
        selection_file.write_text(json.dumps(decision, indent=2))
    print("Selected by validation IBS:", winner.family, validation)
    km = KaplanMeierFitter().fit(y["time"][train], y["event"][train])
    null = np.tile(km.predict(grid).to_numpy(), (len(test), 1))
    baseline = float(integrated_brier_score(y[train], y[test], null, grid))
    clock_null = respect_clock(null, X.iloc[test], grid, window)
    clock_ibs = float(integrated_brier_score(y[train], y[test], clock_null, grid))
    metrics = dict(clock_km_ibs=clock_ibs, best_model=winner.family, selection_rule="minimum validation IBS",
                   km_ibs=baseline, validation=validation, test_metrics={},
                   n_train=len(train), n_val=len(val), n_test=len(test), followup=followup,
                   window=window, endpoint="first_lapse", eval_times=grid.tolist())
    Xtest = scale.transform(X.iloc[test])
    # There is no censoring inside this grid: each test account contributes
    # a known squared error at every time. Integrate first, then resample people.
    if np.any(~y["event"][test] & (y["time"][test] <= grid[-1])):
        raise ValueError("This paired comparison requires complete horizon outcomes")
    truth = (y["time"][test, None] > grid).astype(float)

    def loss(prob):
        return np.trapezoid((prob-truth)**2, grid, axis=1) / (grid[-1] - grid[0])

    losses = {"KM": loss(null), "ClockKM": loss(clock_null)}
    curves = {}
    report = features[[key]].iloc[test].copy()
    report["event_observed"] = y["event"][test]
    report["event_time"] = y["time"][test]
    for model in models:
        risk = model.predict(Xtest)
        probabilities = respect_clock(model.predict(Xtest, grid), X.iloc[test], grid, window)
        auc, mean_auc = cumulative_dynamic_auc(y[train], y[test], risk, grid)
        curves[model.family] = auc
        # The same calendar end applies to everyone, so all four horizon labels are known.
        calibration = {}
        for h in horizons:
            pred = 1 - probabilities[:, np.searchsorted(grid, h)]
            observed = (y["time"][test] <= h) & y["event"][test]
            calibration[int(h)] = {"predicted": float(pred.mean()), "observed": float(observed.mean())}
        metrics["test_metrics"][model.family] = dict(
            c_index=float(concordance_index_ipcw(y[train], y[test], risk)[0]),
            mean_td_auc=float(mean_auc),
            ibs=float(integrated_brier_score(y[train], y[test], probabilities, grid)),
            calibration=calibration, parameter=model.parameter)
        losses[model.family] = loss(probabilities)
        np.testing.assert_allclose(losses[model.family].mean(),
                                   metrics["test_metrics"][model.family]["ibs"], atol=1e-8)
        if model is winner:
            for h in horizons:
                report[f"S_{h}d"] = probabilities[:, np.searchsorted(grid, h)]
    paired = np.random.default_rng(42).integers(len(test), size=(2000, len(test)))
    metrics["ibs_saved_by_winner_95pct"] = {
        name: np.quantile((values-losses[winner.family])[paired].mean(axis=1), [.025, .975]).tolist()
        for name, values in losses.items() if name != winner.family
    }
    print(pd.DataFrame(metrics["test_metrics"]).T, "KM IBS:", baseline)
    assignment = features[[key]].copy()
    assignment["split"] = "test"
    assignment.loc[assignment.index[train], "split"] = "train"
    assignment.loc[assignment.index[val], "split"] = "val"

    # Refit on development households only, using the exact selected parameter.
    final = fit(winner.family, scale.fit_transform(X.iloc[tv]), y[tv], winner.parameter)
    current = today[[key]].copy()
    fresh = scale.transform(today[X.columns].replace([np.inf, -np.inf], np.nan))
    current[[f"S_{h}d" for h in horizons]] = respect_clock(final.predict(fresh, horizons), today, horizons, window)
    current["model"] = winner.family
    return metrics, assignment, report, current, pd.DataFrame(curves, index=grid), Xt, train
