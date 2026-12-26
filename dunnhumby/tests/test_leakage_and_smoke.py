"""Independent data checks. Run after stages 00 to 08 with local grocery files."""
import importlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config import ARTIFACTS_DIR, CHURN_WINDOW, DATA_DIR, LANDMARK_DAY, MAX_DAY, PROCESSED_DIR

KEY = "household_key"
S = ["S_30d", "S_60d", "S_90d", "S_180d"]


def read(name):
    return pd.read_parquet(PROCESSED_DIR / (name + ".parquet"))


class GroceryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baskets = read("baskets")
        cls.rows = read("household_features_landmark").set_index(KEY, verify_integrity=True)
        cls.metrics = json.loads((ARTIFACTS_DIR / "survival/metrics.json").read_text())
        cls.shopping = cls.baskets.groupby(KEY).DAY.apply(set)

    def test_daily_replay(self):
        # Walk the calendar rather than repeating the pipeline's next-purchase formula.
        expected = {}
        for uid, days in self.shopping.items():
            previous = max((d for d in days if d <= LANDMARK_DAY), default=-100)
            quiet = LANDMARK_DAY - previous
            if quiet > CHURN_WINDOW:
                continue
            for day in range(LANDMARK_DAY+1, MAX_DAY+1):
                quiet = 0 if day in days else quiet+1
                if quiet > CHURN_WINDOW:
                    break
            expected[uid] = (day-LANDMARK_DAY, int(quiet > CHURN_WINDOW), previous)
        self.assertSetEqual(set(self.rows.index), set(expected))
        observed = self.rows[["event_time", "event_observed", "last_pre_t0"]]
        np.testing.assert_array_equal(observed, [expected[k] for k in observed.index])

    def test_rebuild_from_truncated_history(self):
        module = importlib.import_module("03_feature_engineering")
        tx = pd.read_parquet(PROCESSED_DIR / "transactions.parquet",
                             columns=[KEY, "DAY", "PRODUCT_ID", "SALES_VALUE"])
        def truncate(df):
            return df[df.DAY <= LANDMARK_DAY]

        desc = pd.read_csv(DATA_DIR / "campaign_desc.csv")
        campaigns = read("campaign_exposure")
        x = module.snapshot(truncate(self.baskets), truncate(tx), read("product"),
                            campaigns[campaigns.START_DAY <= LANDMARK_DAY],
                            truncate(read("coupon_redempt")), desc[desc.START_DAY <= LANDMARK_DAY],
                            LANDMARK_DAY).set_index(KEY)
        stored = self.rows.drop(columns=["event_time", "event_observed", "last_pre_t0"])
        pd.testing.assert_frame_equal(x.sort_index(), stored.sort_index())
        self.assertTrue((stored.last_pre_day <= LANDMARK_DAY).all())
        self.assertTrue((stored.first_day <= stored.last_pre_day).all())

    def check_split(self, table, population):
        self.assertTrue(table[KEY].is_unique)
        self.assertSetEqual(set(table[KEY]), set(population))
        self.assertSetEqual(set(table.split), {"train", "val", "test"})
        return set(table.loc[table.split == "test", KEY])

    def test_forecast_splits_and_actuals(self):
        eligible = self.baskets.loc[self.baskets.DAY <= MAX_DAY-180, KEY].unique()
        test = self.check_split(read("clv_split_assignment"), eligible)
        report = read("clv_benchmark").set_index(KEY, verify_integrity=True)
        self.assertSetEqual(test, set(report.index))
        self.assertTrue(report.origin.eq(MAX_DAY-180).all())
        self.assertTrue(np.isfinite(report).all().all())
        future = self.baskets[self.baskets.DAY > MAX_DAY-180]
        y = future.groupby(KEY).SALES_VALUE.sum().reindex(report.index, fill_value=0)
        np.testing.assert_allclose(report.actual, y)
        metrics = json.loads((ARTIFACTS_DIR / "clv/metrics.json").read_text())
        self.assertEqual(metrics["best_model"], min(metrics["validation"],
                         key=lambda k: metrics["validation"][k]["mae"]))
        for name, result in metrics["test"].items():
            self.assertAlmostEqual(result["mae"], (report[name]-y).abs().mean())

    def test_selected_model_and_exam(self):
        test = self.check_split(read("survival_split"), self.rows.index)
        report = read("survival_predictions").set_index(KEY, verify_integrity=True)
        self.assertSetEqual(test, set(report.index))
        self.assertTrue(report.as_of.eq(LANDMARK_DAY).all())
        val = self.metrics["validation"]
        winner = self.metrics["best_model"]
        decision = json.loads((ARTIFACTS_DIR / "survival/selection.json").read_text())
        self.assertEqual(winner, min(val, key=val.get))
        self.assertEqual(decision["chosen"], winner)
        self.assertEqual(decision["parameter"], self.metrics["test_metrics"][winner]["parameter"])
        for col, h in zip(S, [30,60,90,180]):
            y = self.rows.loc[report.index]
            truth = (y.event_time <= h) & (y.event_observed == 1)
            check = self.metrics["test_metrics"][winner]["calibration"][str(h)]
            self.assertAlmostEqual(check["observed"], truth.mean())
            self.assertAlmostEqual(check["predicted"], (1-report[col]).mean())
        self.assertTrue((np.diff(report[S].values, axis=1) <= 1e-10).all())

    def test_today_not_landmark(self):
        card = pd.read_csv(PROCESSED_DIR / "household_survival_scorecard.csv").set_index(KEY, verify_integrity=True)
        self.assertSetEqual(set(card.index), set(self.shopping.index))
        self.assertTrue(card.as_of.eq(MAX_DAY).all())
        self.assertFalse({"event_time", "event_observed"} & set(card))
        last = self.baskets.groupby(KEY).DAY.max().loc[card.index]
        live = MAX_DAY-last <= CHURN_WINDOW
        np.testing.assert_array_equal(card.active_today, live)
        self.assertTrue(card.loc[~live, S+["risk_30d"]].isna().all().all())
        scored = card.loc[live]
        self.assertTrue(scored.model.eq(self.metrics["best_model"]).all())
        self.assertTrue(((scored[S] >= 0) & (scored[S] <= 1)).all().all())
        self.assertTrue((np.diff(scored[S], axis=1) <= 1e-10).all())
        np.testing.assert_allclose(scored.risk_30d, 1-scored.S_30d)
        today = read("survival_today").set_index(KEY, verify_integrity=True)
        self.assertSetEqual(set(today.index), set(scored.index))
        np.testing.assert_allclose(scored[S], today.loc[scored.index, S])
        queue = np.select([scored.risk_30d >= .6, scored.risk_30d >= .3],
                          ["Priority review", "Watch"], default="Monitor")
        np.testing.assert_array_equal(scored.review_queue, queue)

    def test_day_105_is_status(self):
        data = read("early_dropout_predictions")
        self.assertTrue((data.decision_day == data.first_day+89).all())
        self.assertTrue((data.label_day == data.decision_day+15).all())
        self.assertTrue((data.label_day <= MAX_DAY).all())
        for row in data.itertuples():
            recent = range(row.label_day-CHURN_WINDOW, row.label_day+1)
            self.assertEqual(row.event_observed, int(self.shopping[row.household_key].isdisjoint(recent)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
