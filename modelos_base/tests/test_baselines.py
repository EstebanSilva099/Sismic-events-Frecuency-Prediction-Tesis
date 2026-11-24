"""Casos sintéticos de causalidad y contrato; no se incorporan al experimento."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import (chronological_split, signal_features, past_counts, interval_covered,
                       predict_catalog_ar1, metrics, time_ns, SECOND)


class TemporalTests(unittest.TestCase):
    def windows(self):
        start = pd.date_range("2019-03-04", periods=1440, freq="min", tz="UTC")
        return pd.DataFrame({"start_utc": start, "end_exclusive_utc": start + pd.Timedelta(minutes=1),
                             "valid_1h": True, "valid_6h": True, "valid_24h": True})

    def test_purge_boundaries_and_insufficient_day(self):
        windows = self.windows()
        for h, expected in [(1, 420), (6, 120), (24, 0)]:
            labels, summary, cuts = chronological_split(windows, h)
            self.assertEqual([s["n"] for s in summary], [expected] * 3)
            end = time_ns(windows.end_exclusive_utc)
            for name, right in zip(["train", "validation", "test"], cuts[1:]):
                self.assertTrue(np.all(end[labels == name] + h * 3600 * SECOND <= right))
        labels, _, _ = chronological_split(windows, 1)
        self.assertEqual(labels[419], "train")  # cierre 07:00, etiqueta hasta 08:00
        self.assertEqual(labels[420], "purgada")
        self.assertEqual(labels[480], "validation")

    def test_common_purge_and_missing_label(self):
        windows = self.windows()
        windows.loc[0, "valid_1h"] = False
        labels, _, _ = chronological_split(windows, 1)
        self.assertEqual(labels[0], "purgada")
        labels, _, _ = chronological_split(windows, 1, purge_hours=24)
        self.assertTrue(np.all(labels == "purgada"))

    def test_persistence_excludes_event_at_issue_time_and_future(self):
        t = 10 * 3600 * SECOND
        event_ns = np.array([t - 3600 * SECOND, t - 1, t, t + 1])
        prediction = past_counts(event_ns, np.array([t]), 1, [(0, 20 * 3600 * SECOND)])
        self.assertEqual(prediction[0], 2)
        missing = past_counts(event_ns, np.array([t]), 24, [(0, 20 * 3600 * SECOND)])
        self.assertTrue(np.isnan(missing[0]))

    def test_gap_in_coverage(self):
        self.assertFalse(interval_covered(0, 100, [(0, 40), (41, 100)]))
        self.assertTrue(interval_covered(0, 100, [(0, 40), (40, 100)]))

    def test_ar1_forecast_matches_recursion_and_ignores_future(self):
        t = 10 * 3600 * SECOND
        model = {"bin_seconds": 60, "train_start_ns": 0, "train_end_ns": t,
                 "params": {"intercept": .2, "ar.L1": .5}}
        events = np.array([t - 1, t, t + 1])
        forecast = predict_catalog_ar1(model, events, np.array([t]), 1, [(0, 20 * 3600 * SECOND)])
        current, total = 1., 0.
        for _ in range(60):
            current = .2 + .5 * current
            total += current
        self.assertAlmostEqual(forecast[0], total)
        np.testing.assert_equal(forecast, predict_catalog_ar1(model, events[:1], np.array([t]), 1, [(0, 20 * 3600 * SECOND)]))


class SignalTests(unittest.TestCase):
    def test_features_are_window_local_and_flat_signal_is_finite(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 3, 240))
        a, names = signal_features(x, 40, ["BHE", "BHN", "BHZ"])
        x[1:] = 999
        b, _ = signal_features(x, 40, ["BHE", "BHN", "BHZ"])
        np.testing.assert_equal(a[0], b[0])
        self.assertEqual(len(names), 30)
        self.assertTrue(np.isfinite(b).all())

    def test_metrics_allow_zero_targets_and_do_not_invent_r2(self):
        result = metrics(np.zeros(4), np.zeros(4))
        self.assertEqual(result["mae"], 0)
        self.assertIsNone(result["r2"])
        self.assertTrue(np.isfinite(result["poisson_deviance"]))

    def test_rnn_fit_and_scaler_do_not_read_test_values(self):
        import torch
        from recurrentes import fit_rnn, predict_checkpoint
        rng = np.random.default_rng(8)
        x = rng.normal(size=(12, 3, 40))
        y = np.arange(12) % 3
        train, val = np.arange(6), np.arange(6, 9)
        cfg = {"seed": 42, "recurrent": {"threads": 1, "patch_samples": 4, "hidden_size": 4,
               "learning_rate": .001, "epochs": 2, "patience": 2, "batch_size": 3}}
        for kind in ["lstm", "gru"]:
            pred, a, _ = fit_rnn(kind, x, y, train, val, cfg)
            changed, changed_y = x.copy(), y.copy()
            changed[9:] = 1e6
            changed_y[9:] = 999
            _, b, _ = fit_rnn(kind, changed, changed_y, train, val, cfg)
            torch.testing.assert_close(a["mean"], b["mean"])
            torch.testing.assert_close(a["scale"], b["scale"])
            for key in a["state_dict"]:
                torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key])
            np.testing.assert_allclose(predict_checkpoint(a, x[:2]), pred[:2], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
