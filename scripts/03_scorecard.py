"""Build the current review list without future outcomes or historical scores."""
from pathlib import Path
import importlib

import pandas as pd

from lapse import current_scores

pipeline = importlib.import_module("01_survival")
ART = Path(__file__).parent / "artifacts"


def main():
    visits = pipeline.load_and_clean()
    end = visits.InvoiceDate.max().normalize()
    visits["day"] = (visits.InvoiceDate.dt.normalize() - end).dt.days
    scores = pd.read_parquet(ART / "online_retail_today.parquet")
    if not scores.pop("snapshot").eq(end).all():
        raise ValueError("Rebuild predictions for the current snapshot")
    card = current_scores(visits, "Customer ID", "day", 0, pipeline.CHURN_WINDOW, scores)
    for name in ["first_seen", "last_seen", "as_of"]:
        card[name] = end + pd.to_timedelta(card[name], unit="D")
    card.to_csv(ART / "online_retail_scorecard.csv", index=False)
    print(card.review_queue.value_counts())


if __name__ == "__main__":
    main()
