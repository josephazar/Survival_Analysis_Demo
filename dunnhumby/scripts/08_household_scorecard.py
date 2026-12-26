"""Current day-711 review list, not the day-500 evaluation table."""
import pandas as pd

from config import CHURN_WINDOW, MAX_DAY, PROCESSED_DIR
from lapse import current_scores


def main():
    baskets = pd.read_parquet(PROCESSED_DIR / "baskets.parquet")
    predictions = pd.read_parquet(PROCESSED_DIR / "survival_today.parquet")
    if baskets.DAY.max() != MAX_DAY or not predictions.pop("snapshot").eq(MAX_DAY).all():
        raise ValueError("Rebuild predictions for the current snapshot")
    card = current_scores(baskets, "household_key", "DAY", MAX_DAY, CHURN_WINDOW, predictions)
    card.to_csv(PROCESSED_DIR / "household_survival_scorecard.csv", index=False)
    print(card.groupby("review_queue").agg(households=("household_key", "size"),
                                           mean_risk=("risk_30d", "mean")))


if __name__ == "__main__":
    main()
