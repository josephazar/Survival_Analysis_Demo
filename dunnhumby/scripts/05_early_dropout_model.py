"""After 90 calendar days, predict inactivity 15 days later (not permanent exit).

The target is status at day 105, not whether a lapse happened along the way.
A 15-day horizon gives three cohorts with complete outcomes in this short panel.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                              precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import (ARTIFACTS_DIR, CHURN_WINDOW, MAX_DAY, PROCESSED_DIR,
                     RANDOM_STATE)

OUT = ARTIFACTS_DIR / "early_dropout"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["figure.dpi"] = 110

EARLY_WINDOW_DAYS = 90
HORIZON = 15


def build_early_features(baskets_all, tx, products):
    first_days = baskets_all.groupby("household_key")["DAY"].min().rename("first_day").reset_index()
    b = baskets_all.merge(first_days, on="household_key")
    b["days_since_first"] = b["DAY"] - b["first_day"]
    b_early = b[b["days_since_first"] < EARLY_WINDOW_DAYS].copy()

    early = b_early.groupby("household_key").agg(
        first_day=("first_day", "first"),
        early_baskets=("BASKET_ID", "nunique"),
        early_spend=("SALES_VALUE", "sum"),
        early_avg_basket_spend=("SALES_VALUE", "mean"),
        early_std_basket_spend=("SALES_VALUE", "std"),
        early_total_qty=("QUANTITY", "sum"),
        early_avg_qty=("QUANTITY", "mean"),
        early_avg_lines=("N_LINES", "mean"),
        early_avg_unique_products=("N_UNIQUE_PRODUCTS", "mean"),
        early_avg_departments=("N_DEPARTMENTS", "mean"),
        early_avg_private_ratio=("PRIVATE_LABEL_RATIO", "mean"),
        early_avg_discount_depth=("DISCOUNT_DEPTH", "mean"),
        early_pct_coupon_baskets=("HAS_COUPON", "mean"),
        early_last_day=("DAY", "max"),
    ).reset_index()
    early["early_active_range"] = early["early_last_day"] - early["first_day"]
    early["early_basket_rate"] = early["early_baskets"] / (early["early_active_range"] + 1)

    tmp = b_early.sort_values(["household_key", "DAY"])[["household_key", "BASKET_ID", "DAY"]].drop_duplicates(["household_key", "BASKET_ID"])
    tmp["prev_day"] = tmp.groupby("household_key")["DAY"].shift(1)
    tmp["gap"] = tmp["DAY"] - tmp["prev_day"]
    gap_stats = tmp.groupby("household_key")["gap"].agg(
        early_avg_gap="mean", early_std_gap="std", early_max_gap="max",
    ).reset_index()
    early = early.merge(gap_stats, on="household_key", how="left")

    tx_first = tx.merge(first_days, on="household_key")
    tx_first = tx_first[tx_first["DAY"] - tx_first["first_day"] < EARLY_WINDOW_DAYS]
    n_unique_total = tx_first.groupby("household_key")["PRODUCT_ID"].nunique().rename("early_unique_products_total").reset_index()
    early = early.merge(n_unique_total, on="household_key", how="left")

    tx_prod = tx_first.merge(products[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID", how="left")
    dept_diversity = tx_prod.groupby("household_key")["DEPARTMENT"].nunique().rename("early_unique_departments").reset_index()
    early = early.merge(dept_diversity, on="household_key", how="left")

    for c in ["early_avg_gap", "early_std_gap", "early_max_gap", "early_std_basket_spend"]:
        early[c] = early[c].fillna(0)
    return early


def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test):
    scaler = StandardScaler()
    Xs_tr, Xs_va, Xs_te = scaler.fit_transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    results, models, probs, val_probs = {}, {}, {}, {}

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    lr.fit(Xs_tr, y_train)
    models["LogReg"] = lr
    val_probs["LogReg"] = lr.predict_proba(Xs_va)[:, 1]
    probs["LogReg"] = lr.predict_proba(Xs_te)[:, 1]

    rf = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                 class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    models["RandomForest"] = rf
    val_probs["RandomForest"] = rf.predict_proba(X_val)[:, 1]
    probs["RandomForest"] = rf.predict_proba(X_test)[:, 1]

    pos, neg = y_train.sum(), (y_train == 0).sum()
    xgb = XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=10, gamma=1,
        scale_pos_weight=max(neg / max(pos, 1), 1),
        random_state=RANDOM_STATE, eval_metric="auc",
        early_stopping_rounds=30,
    )
    # Early stopping on VALIDATION, never test
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"       xgb best iter on val = {xgb.best_iteration}")
    models["XGBoost"] = xgb
    val_probs["XGBoost"] = xgb.predict_proba(X_val)[:, 1]
    probs["XGBoost"] = xgb.predict_proba(X_test)[:, 1]

    for name, p in probs.items():
        # Youden threshold chosen on VALIDATION, applied frozen to test.
        fpr_v, tpr_v, thr_v = roc_curve(y_val, val_probs[name])
        youden = int(np.argmax(tpr_v - fpr_v))
        threshold = float(thr_v[youden])
        results[name] = {
            "auc": float(roc_auc_score(y_test, p)),
            "pr_auc": float(average_precision_score(y_test, p)),
            "val_auc": float(roc_auc_score(y_val, val_probs[name])),
            "f1_at_val_threshold": float(f1_score(y_test, (p >= threshold).astype(int))),
            "threshold_from_val": threshold,
        }

    return models, results, probs


def main():
    print("=" * 64)
    print("STAGE 05: DAY-105 INACTIVITY CLASSIFIER")
    print("=" * 64)

    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    tx = pd.read_parquet(PROCESSED_DIR / "transactions.parquet",
                          columns=["household_key", "DAY", "PRODUCT_ID", "SALES_VALUE"])
    products = pd.read_parquet(PROCESSED_DIR / "product.parquet")
    early = build_early_features(baskets, tx, products)
    features = [c for c in early if c not in ("household_key", "first_day", "early_last_day")]
    early["decision_day"] = early.first_day + EARLY_WINDOW_DAYS - 1
    early["label_day"] = early.decision_day + HORIZON
    eligible = early[early.label_day <= MAX_DAY].copy()
    visits = baskets.merge(eligible[["household_key", "label_day"]], on="household_key")
    last = visits[visits.DAY <= visits.label_day].groupby("household_key").DAY.max()
    eligible["event_observed"] = (
        eligible.label_day - eligible.household_key.map(last) > CHURN_WINDOW
    ).astype(int)
    # First seen through day 40, days 56-75, then day 91 onward.
    train = eligible[eligible.first_day <= 40]
    val = eligible[eligible.first_day.between(56, 75)]
    test = eligible[eligible.first_day >= 91]
    assert train.label_day.max() < val.decision_day.min()
    assert val.label_day.max() < test.decision_day.min()
    print(f"Customers: {len(train)} train, {len(val)} validation, {len(test)} test")
    feature_cols = features
    X_train, y_train = train[feature_cols], train["event_observed"]
    X_val, y_val = val[feature_cols], val["event_observed"]
    X_test, y_test = test[feature_cols], test["event_observed"]

    models, results, probs = train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test)

    print("\n[results on test]")
    print(pd.DataFrame(results).T.round(4))

    # --- Plots ---
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC — day-105 inactivity (test)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "roc.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        pr_auc = average_precision_score(y_test, p)
        ax.plot(rec, prec, label=f"{name} (AP={pr_auc:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall (test)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "pr_curve.png"); plt.close(fig)

    # Winner picked on validation AUC; its test AUC is the reported number.
    best_name = max(results, key=lambda k: results[k]["val_auc"])
    best = models[best_name]
    if hasattr(best, "feature_importances_"):
        imp = pd.Series(best.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(20)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp.index, imp.values, color="#10b981")
        ax.set_title(f"Top features — {best_name}")
        fig.tight_layout(); fig.savefig(OUT / "feature_importance.png"); plt.close(fig)

    out_df = test[["household_key", "first_day", "decision_day", "label_day", "event_observed"]].copy()
    for name, p in probs.items():
        out_df[f"pred_inactivity_score_{name}"] = p
    out_df.to_parquet(PROCESSED_DIR / "early_dropout_predictions.parquet", index=False)

    with open(OUT / "metrics.json", "w") as fh:
        json.dump({
            "train_size": int(len(train)),
            "val_size": int(len(val)),
            "test_size": int(len(test)),
            "train_inactive_rate": float(train["event_observed"].mean()),
            "val_inactive_rate": float(val["event_observed"].mean()),
            "test_inactive_rate": float(test["event_observed"].mean()),
            "n_features": len(feature_cols),
            "results": results,
            "best_model": best_name,
            "selection_rule": "max validation AUC; test reported once",
        }, fh, indent=2)

    print(f"\n[best by val AUC] {best_name}: val={results[best_name]['val_auc']:.4f}  "
          f"test={results[best_name]['auc']:.4f}")
    print(f"[output] {OUT}")


if __name__ == "__main__":
    main()
