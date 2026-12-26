"""First lapse from June 1 close; separate illustrative review list at the last close."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from lapse import first_lapse
from survival_models import benchmark

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
DATA_CSV = ROOT.parent.parent / "data" / "online_retail_II.csv"

LANDMARK_DATE = pd.Timestamp("2011-06-01")
CHURN_WINDOW = 45
RANDOM_STATE = 42
plt.rcParams["figure.dpi"] = 110


def load_and_clean():
    df = pd.read_csv(DATA_CSV, encoding="latin-1")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    # Clean: remove cancellations, zero/negative qty/price, null customer ID
    df = df[df["Invoice"].astype(str).str.startswith("C") == False]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(int)
    df["LineTotal"] = df["Quantity"] * df["Price"]
    print(f"[data] {len(df):,} rows, {df['Customer ID'].nunique():,} customers")
    print(f"[data] date range {df['InvoiceDate'].min()} .. {df['InvoiceDate'].max()}")
    return df



def compute_survival_target(df, landmark, obs_end, window_days):
    visits = df[["Customer ID", "InvoiceDate"]].copy()
    visits["day"] = (visits.InvoiceDate.dt.normalize() - landmark).dt.days
    return first_lapse(visits, "Customer ID", "day", 0, (obs_end - landmark).days, window_days)


def build_landmark_features(df: pd.DataFrame, landmark: pd.Timestamp) -> pd.DataFrame:
    """Features built strictly from transactions with InvoiceDate <= landmark."""
    pre = df[df["InvoiceDate"].dt.normalize() <= landmark].copy()
    # Invoice-level aggregation
    invoice_agg = (pre.groupby(["Customer ID", "Invoice"], as_index=False)
                      .agg(InvoiceDate=("InvoiceDate", "min"),
                            TotalSpend=("LineTotal", "sum"),
                            TotalQty=("Quantity", "sum"),
                            NumItems=("StockCode", "nunique"))
                      .sort_values(["Customer ID", "InvoiceDate"]))

    feat = invoice_agg.groupby("Customer ID").agg(
        num_transactions_pre=("Invoice", "count"),
        total_spend_pre=("TotalSpend", "sum"),
        avg_spend_pre=("TotalSpend", "mean"),
        std_spend_pre=("TotalSpend", "std"),
        total_qty_pre=("TotalQty", "sum"),
        avg_basket_size_pre=("TotalQty", "mean"),
        avg_items_per_visit_pre=("NumItems", "mean"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase_pre=("InvoiceDate", "max"),
    )
    feat["std_spend_pre"] = feat["std_spend_pre"].fillna(0)

    invoice_agg["PrevDate"] = invoice_agg.groupby("Customer ID")["InvoiceDate"].shift(1)
    invoice_agg["Gap"] = (invoice_agg["InvoiceDate"] - invoice_agg["PrevDate"]).dt.days
    gap = invoice_agg.dropna(subset=["Gap"]).groupby("Customer ID")["Gap"].agg(
        avg_gap_pre="mean", std_gap_pre="std",
        min_gap_pre="min", max_gap_pre="max", last_gap_pre="last",
    )
    gap["std_gap_pre"] = gap["std_gap_pre"].fillna(0)
    feat = feat.merge(gap, left_index=True, right_index=True, how="left")
    for c in ["avg_gap_pre", "std_gap_pre", "min_gap_pre", "max_gap_pre", "last_gap_pre"]:
        feat[c] = feat[c].fillna(0)

    # Recency as gap-based (not target-based) ratio
    feat["recency_gap_ratio"] = np.where(
        feat["avg_gap_pre"] > 0, feat["last_gap_pre"] / feat["avg_gap_pre"], 0
    )
    feat["gap_acceleration_pre"] = feat["last_gap_pre"] - feat["avg_gap_pre"]

    last_spend = invoice_agg.groupby("Customer ID")["TotalSpend"].last()
    feat["monetary_trend_pre"] = np.where(
        feat["avg_spend_pre"] > 0, last_spend / feat["avg_spend_pre"], 1
    )
    feat["total_spend_log_pre"] = np.log1p(feat["total_spend_pre"])

    # Windowed features anchored at t0 (not at obs_end)
    for w in [30, 90]:
        sub = invoice_agg[invoice_agg["InvoiceDate"].dt.normalize() > landmark - pd.Timedelta(days=w)]
        agg = sub.groupby("Customer ID").agg(
            **{f"spend_last_{w}d_pre": ("TotalSpend", "sum"),
                f"invoices_last_{w}d_pre": ("Invoice", "count")}
        )
        feat = feat.merge(agg, left_index=True, right_index=True, how="left")
        for c in [f"spend_last_{w}d_pre", f"invoices_last_{w}d_pre"]:
            feat[c] = feat[c].fillna(0)

    # Pre-landmark observation length in days
    feat["T_pre_days"] = (landmark - feat["first_purchase"].dt.normalize()).dt.days.clip(lower=1)
    feat["purchase_rate_pre"] = feat["num_transactions_pre"] / feat["T_pre_days"]

    feat["days_inactive_at_t0"] = (landmark - feat["last_purchase_pre"].dt.normalize()).dt.days
    # Drop non-numeric columns (dates)
    feat = feat.drop(columns=["first_purchase", "last_purchase_pre"])
    return feat.reset_index()



def main():
    df = load_and_clean()
    end = df.InvoiceDate.max().normalize()
    key = "Customer ID"
    labels = compute_survival_target(df, LANDMARK_DATE, end, CHURN_WINDOW)
    history = build_landmark_features(df, LANDMARK_DATE).merge(labels[[key]], on=key)
    today = build_landmark_features(df, end)
    today = today[today.days_inactive_at_t0 <= CHURN_WINDOW]
    metrics, split, report, fresh, _, _, train = benchmark(
        history, labels, today, key, (end - LANDMARK_DATE).days, CHURN_WINDOW,
        selection_file=ART / "online_retail_selection.json")
    metrics.update(landmark=str(LANDMARK_DATE.date()), as_of=str(end.date()))
    (ART / "online_retail_survival_metrics.json").write_text(json.dumps(metrics, indent=2))
    split.to_parquet(ART / "online_retail_split_assignment.parquet", index=False)
    report.assign(as_of=LANDMARK_DATE).to_csv(ART / "online_retail_backtest.csv", index=False)
    fresh.assign(snapshot=end).to_parquet(ART / "online_retail_today.parquet", index=False)
    cohort = history.iloc[train][[key]].merge(labels, on=key)
    km = KaplanMeierFitter().fit(cohort.event_time, cohort.event_observed)
    ax = km.plot_survival_function()
    ax.set(title="Training customers: first lapse", xlabel="Days after June 1", ylabel="No lapse yet")
    plt.tight_layout()
    plt.savefig(ART / "online_retail_km.png")
    plt.close()


if __name__ == "__main__":
    main()
