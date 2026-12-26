"""Compare equal-horizon revenue forecasts on three disjoint customer cohorts."""
import json

import numpy as np
import pandas as pd

from config import ARTIFACTS_DIR, MAX_DAY, PROCESSED_DIR
from revenue import date_sensitivity, forecast


def main():
    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    daily = baskets.groupby(["household_key", "DAY"], as_index=False).SALES_VALUE.sum()
    daily.columns = ["customer_id", "day", "sales"]
    winner, val, test, predictions, split = forecast(daily, MAX_DAY, penalty=0.001)
    sensitivity = date_sensitivity(daily, MAX_DAY, penalty=0.001)
    print("Overlapping historical replays", sensitivity[sensitivity.selected], sep="\n")
    print("Validation", val.round(2), "Test", test.round(2), sep="\n")
    split.rename(columns={"customer_id": "household_key"}).to_parquet(
        PROCESSED_DIR / "clv_split_assignment.parquet", index=False)
    predictions.rename_axis("household_key").reset_index().to_parquet(
        PROCESSED_DIR / "clv_benchmark.parquet", index=False)
    out = ARTIFACTS_DIR / "clv"
    out.mkdir(exist_ok=True)
    sensitivity.to_csv(out / "date_sensitivity.csv", index=False)
    # Resample paired customer errors, not independent samples for each method.
    rng = np.random.default_rng(42)
    errors = predictions[test.index].sub(predictions.actual, axis=0).abs()
    savings = errors.rsub(errors.RunRate, axis=0)
    intervals = {}
    for model in test.index:
        draws = rng.choice(savings[model], size=(2000, len(errors)), replace=True)
        intervals[model] = np.quantile(draws.mean(axis=1), [.025, .975]).tolist()
    metrics = dict(mae_saved_vs_runrate_95pct=intervals, best_model=winner, validation=val.to_dict("index"), test=test.to_dict("index"))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
