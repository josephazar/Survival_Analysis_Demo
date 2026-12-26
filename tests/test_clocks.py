"""Small, data-free counterexamples for the pipeline and CI."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lapse import first_lapse, current_scores
from revenue import expected_count, features, realized, split
from survival_models import Model, respect_clock

online = importlib.import_module("01_survival")
conversion = importlib.import_module("02_stage1")


class ClockTests(unittest.TestCase):
    def follow(self, days, end=20):
        rows = pd.DataFrame({"id": 1, "day": days})
        answer = first_lapse(rows, "id", "day", 10, end, 2)
        return list(zip(answer.event_time, answer.event_observed))

    def test_boundary_and_censoring(self):
        self.assertEqual(self.follow([7, 11]), [])
        self.assertEqual(self.follow([8]), [(1, 1)])
        self.assertEqual(self.follow([10], 12), [(2, 0)])
        self.assertEqual(self.follow([10], 13), [(3, 1)])

    def test_purchase_wins_close_but_cannot_erase_previous_lapse(self):
        self.assertEqual(self.follow([8, 11, 11]), [(4, 1)])
        for days in ([8], [8, 12], [8, 12, 17, 20], [20, 17, 12, 8]):
            self.assertEqual(self.follow(days), [(1, 1)])

    def test_impossible_horizon(self):
        frame = pd.DataFrame({"days_inactive_at_t0": [0, 45]})
        curves = respect_clock(np.full((2, 3), .4), frame, np.array([1, 45, 46]), 45)
        np.testing.assert_allclose(curves, [[1, 1, .4], [.4, .4, .4]])

    def test_score_eligibility_and_missing_predictions(self):
        data = pd.DataFrame({"id":[1, 2, 1], "day":[8, 7, 2]})
        pred = pd.DataFrame({"id":[1], "S_30d":[.8], "S_60d":[.7], "S_90d":[.6], "S_180d":[.3]})
        card = current_scores(data, "id", "day", 10, 2, pred)
        self.assertTrue(card.loc[0, "ever_reactivated"])
        self.assertTrue(pd.isna(card.loc[1, "risk_30d"]))
        for bad in [pred.iloc[:0], pred.assign(S_30d=np.nan), pred.assign(S_60d=.9)]:
            with self.assertRaises(ValueError):
                current_scores(data, "id", "day", 10, 2, bad)

    def test_no_future_features(self):
        day = pd.Timestamp("2011-06-01")
        tx = pd.DataFrame({"Customer ID":[1, 1, 1], "Invoice":[1, 2, 3], "StockCode":"A",
                           "InvoiceDate":[day - pd.Timedelta(days=6), day + pd.Timedelta(hours=17),
                                          day + pd.Timedelta(days=1)],
                           "Quantity":1, "Price":[2, 3, 99999], "LineTotal":[2, 3, 99999],
                           "Country":"France", "Description":"A"})
        make = online.build_landmark_features
        self.assertEqual(make(tx, day).iloc[0].total_spend_pre, 5)
        pd.testing.assert_frame_equal(make(tx, day), make(tx.iloc[:2], day))
        first = conversion.build_first_invoice_features
        pd.testing.assert_frame_equal(first(tx), first(tx.iloc[:1]))

    def test_conversion_requires_90_complete_days(self):
        day = pd.Timestamp("2010-01-01")
        data = pd.DataFrame({"Customer ID":[1, 1, 2, 2], "Invoice":[1, 2, 3, 4],
                             "InvoiceDate":day + pd.to_timedelta([0, 2160, 0, 2161], unit="h")})
        self.assertTrue(conversion.build_label(data, day + pd.Timedelta(days=89)).empty)
        self.assertEqual(conversion.build_label(data, day + pd.Timedelta(days=91)).label.tolist(), [1,0])

    def test_revenue_origin(self):
        tx = pd.DataFrame({"customer_id":[4,4,4,4,5], "day":[1,150,151,331,180], "sales":[5,9,20,99,1]})
        pd.testing.assert_frame_equal(features(tx,150), features(tx.iloc[:2],150))
        with self.assertRaises(ValueError):
            realized(tx,150,[4],329)
        self.assertEqual(realized(tx,150,[4],330).tolist(), [20])
        self.assertEqual(split([4]).iloc[0], split([2,4,8]).iloc[1])

    def test_quadrature_against_library_and_zero_frequency(self):
        bg = BetaGeoFitter()
        bg.params_ = pd.Series(dict(r=1.2, alpha=45., a=1.3, b=3.0))
        x = pd.DataFrame({"frequency":[0,1,7], "recency":[0,10,95], "T":[20,50,100]})
        standard = bg.conditional_expected_number_of_purchases_up_to_time(180, x.frequency, x.recency, x["T"])
        np.testing.assert_allclose(expected_count(bg,x,180), standard, rtol=1e-8)
        bg.params_.update(pd.Series(dict(a=.1, b=.6)))
        self.assertTrue((expected_count(bg,x,180) > 0).all())

    def test_aft_uses_chosen_iteration_for_scores_and_curves(self):
        booster = Mock()
        booster.predict.return_value = np.array([90.])
        model = Model("XGBoost_AFT", booster, 7)
        X = np.ones((1,1))
        np.testing.assert_allclose(model.predict(X), [-90])
        np.testing.assert_allclose(model.predict(X, np.array([90])), [[.5]])
        for call in booster.predict.call_args_list:
            self.assertEqual(call.kwargs["iteration_range"], (0,7))
