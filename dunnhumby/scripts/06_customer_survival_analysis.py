"""Benchmark first lapse, inspect training associations and refresh day-711 features."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from config import ARTIFACTS_DIR, CHURN_WINDOW, LANDMARK_DAY, MAX_DAY, PROCESSED_DIR, RANDOM_STATE
from survival_models import benchmark

OUT = ARTIFACTS_DIR / "survival"
OUT.mkdir(exist_ok=True, parents=True)

# Curated low-collinearity subset for hazard-ratio INFERENCE (unpenalized Cox).
# Deliberately avoids nested windows (spend_last_30d ⊂ spend_last_90d) and
# near-duplicates (T_pre / activity_span_pre / activity_span_ratio).
INFERENCE_FEATURES = [
    "days_inactive_at_t0",         # recency at the landmark
    "median_gap_pre",              # typical shopping cadence
    "log_total_spend_pre",         # overall monetary value (log for skew)
    "avg_basket_lines",            # basket size
    "avg_private_label_ratio",     # private-label affinity
    "pct_baskets_with_coupon_pre", # coupon usage
    "n_campaigns_pre",             # marketing exposure
    "dept_hhi_pre",                # shopping-mission concentration
    "spend_trend_pre_t0",          # momentum in the last 30 vs prior 30 days
]



def segment_on_train(X_train_scaled: np.ndarray, train_rows: pd.DataFrame):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca.fit(X_train_scaled)
    km = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    clusters = km.fit_predict(X_train_scaled)
    cluster_spend = pd.Series(clusters).groupby(clusters).apply(lambda g: train_rows["total_spend_pre"].iloc[g.index].median()).sort_values()
    order = cluster_spend.index.tolist()
    label_map = {int(c): name for c, name in zip(order, ["Bronze", "Silver", "Gold"])}
    segments = pd.Series([label_map[c] for c in clusters], index=train_rows.index, name="segment")
    return pca, km, segments, label_map



def main():
    key = "household_key"
    rows = pd.read_parquet(PROCESSED_DIR / "household_features_landmark.parquet")
    features = rows.drop(columns=["last_pre_t0", "event_time", "event_observed",
                                  "first_day", "last_pre_day", "frequency_pre"])
    today = pd.read_parquet(PROCESSED_DIR / "household_features_today.parquet")
    metrics, split, report, fresh, curves, Xtr, idx_train = benchmark(
        features, rows, today, key, MAX_DAY - LANDMARK_DAY, CHURN_WINDOW, include_aft=True,
        selection_file=OUT / 'selection.json')
    split.to_parquet(PROCESSED_DIR / "survival_split.parquet", index=False)
    report.assign(as_of=LANDMARK_DAY).to_parquet(PROCESSED_DIR / "survival_predictions.parquet", index=False)
    metrics.update(landmark=LANDMARK_DAY, as_of=MAX_DAY)
    fresh.assign(snapshot=MAX_DAY).to_parquet(PROCESSED_DIR / "survival_today.parquet", index=False)
    ax = curves.plot(title="Ranking first lapse: cumulative/dynamic AUC on test",
                     xlabel="Days after landmark", ylabel="AUC")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "td_auc.png")
    plt.close()

    pca, _, segments_train, _ = segment_on_train(Xtr, rows.loc[idx_train])
    # KM plot on training set only
    fig, ax = plt.subplots(figsize=(8, 5))
    kmf = KaplanMeierFitter()
    for name in ["Bronze", "Silver", "Gold"]:
        mask = segments_train == name
        if mask.sum() == 0:
            continue
        sub = rows.loc[idx_train].loc[mask]
        kmf.fit(sub["event_time"], sub["event_observed"], label=f"{name} (n={mask.sum()})")
        kmf.plot_survival_function(ax=ax, ci_show=True)
    ax.set_xlabel(f"Days from landmark t0 = {LANDMARK_DAY}")
    ax.set_ylabel("Survival S(t)")
    ax.set_title(f"Kaplan-Meier by segment (train) — first lapse after >{CHURN_WINDOW} quiet days")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "km_by_segment.png"); plt.close(fig)

    # Scatter for PCA
    fig, ax = plt.subplots(figsize=(7, 5))
    pcs_train = pca.transform(Xtr)
    colors = {"Bronze": "#b45309", "Silver": "#9ca3af", "Gold": "#ca8a04"}
    for name in ["Bronze", "Silver", "Gold"]:
        m = segments_train == name
        ax.scatter(pcs_train[m, 0], pcs_train[m, 1], s=10, alpha=0.5, color=colors[name], label=name)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.legend(); ax.set_title("Landmark-only behaviour — PCA segments")
    fig.tight_layout(); fig.savefig(OUT / "pca_segments.png"); plt.close(fig)


    print("\n[inference] unpenalized Cox on curated subset (train fold)")
    inf_df = rows.loc[idx_train, ["event_time", "event_observed"]].copy()
    inf_src = rows.loc[idx_train]
    for c in INFERENCE_FEATURES:
        inf_df[c] = (np.log1p(inf_src["total_spend_pre"])
                     if c == "log_total_spend_pre" else inf_src[c])
    inf_df[INFERENCE_FEATURES] = inf_df[INFERENCE_FEATURES].fillna(
        inf_df[INFERENCE_FEATURES].median())
    for c in INFERENCE_FEATURES:
        sd = inf_df[c].std()
        inf_df[c] = (inf_df[c] - inf_df[c].mean()) / (sd if sd > 0 else 1.0)

    cph_inf = CoxPHFitter()  # Exploratory Wald intervals depend on model assumptions.
    cph_inf.fit(inf_df, duration_col="event_time", event_col="event_observed")
    hr = (cph_inf.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
                 .sort_values("exp(coef)", ascending=False))
    hr.index.name = "feature (HR per +1 SD)"
    hr.to_csv(OUT / "cox_hazard_ratios.csv")
    print(hr.round(4).to_string())

    ph = proportional_hazard_test(cph_inf, inf_df, time_transform="rank").summary
    ph.to_csv(OUT / "ph_assumption_check.csv")
    ph_violations = ph.index[ph["p"] < 0.05].tolist()
    print(f"[PH check] features to investigate at p<0.05: "
          f"{ph_violations if ph_violations else 'none'}")

    metrics["ph_screen"] = ph_violations
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
