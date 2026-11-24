"""Pruebas del objetivo SSL, causalidad, contrato de señales y checkpoints."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent / "modelos_base" / "src"))
sys.path.insert(0, str(BASE / "src"))

import numpy as np
import pandas as pd
import torch

from baselines import chronological_split
from datos import prepare_waveforms, validate_indices
from entrenamiento import (fit_experiment, predict_checkpoint, seed_everything,
                            fit_counts, predict_tensor)
from modelo import ModelConfig, SeismicCountTransformer, negative_indices, span_mask


def small_config():
    return {"seed": 7, "target_rate_hz": 100, "matched_lstm": True, "lstm_hidden_size": 4,
        "model": {"dim": 8, "heads": 2, "layers": 2, "feedforward": 16, "dropout": 0.,
                  "conv_kernels": [5, 2], "conv_strides": [5, 2],
                  "position_kernel": 3, "codebook_groups": 2, "codebook_entries": 4},
        "pretraining": {"epochs": 1, "batch_size": 3, "learning_rate": .001,
            "mask_probability": .5, "mask_span": 2, "negatives": 3,
            "temperature": .1, "diversity_weight": .1, "threads": 1},
        "finetuning": {"epochs": 2, "patience": 2, "batch_size": 3,
                       "learning_rate": .001, "threads": 1}}


class WaveformTests(unittest.TestCase):
    def test_resampling_is_window_local_and_flat_signals_are_finite(self):
        x = np.random.default_rng(1).normal(size=(3, 3, 80))
        original = x.copy()
        a = prepare_waveforms(x, 40)
        self.assertEqual(a.shape, (3, 3, 200))
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(a.mean(-1), 0, atol=1e-6)
        np.testing.assert_allclose(a.std(-1), 1, atol=1e-6)
        x[1:] = 999
        b = prepare_waveforms(x, 40)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(prepare_waveforms(np.ones((2, 3, 80)), 40, 40), 0)

    def test_rejects_invalid_signals_and_overlapping_indices(self):
        for x in [np.ones((2, 2, 80)), np.full((2, 3, 80), np.nan)]:
            with self.assertRaises(ValueError):
                prepare_waveforms(x, 40)
        with self.assertRaises(ValueError):
            validate_indices([0, 1], [1, 2], 3)
        with self.assertRaises(ValueError):
            validate_indices([1, 0], [2], 3)

    def test_24h_purge_prevents_pilot_training(self):
        starts = pd.date_range("2019-03-04", periods=1440, freq="min", tz="UTC")
        windows = pd.DataFrame({"start_utc": starts, "end_exclusive_utc": starts + pd.Timedelta(minutes=1),
                                "valid_1h": True, "valid_6h": True, "valid_24h": True})
        for h in [1, 6, 24]:
            _, summary, _ = chronological_split(windows, h, purge_hours=24)
            self.assertEqual([s["n"] for s in summary], [0, 0, 0])


class ModelTests(unittest.TestCase):
    def setUp(self):
        seed_everything(7, 1)

    def test_ssl_has_finite_loss_and_learns_encoder_and_quantizer(self):
        model = SeismicCountTransformer(ModelConfig(**small_config()["model"]))
        x = torch.randn(3, 3, 200)
        loss, detail = model.ssl_loss(x, negatives=4, mask_span=2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for tensor in [model.frontend[0].weight, model.blocks[0].linear1.weight,
                       model.quantizer.assignment.weight, model.quantizer.codebooks]:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(float(tensor.grad.abs().sum()), 0)
        self.assertGreater(detail["valid_negative_fraction"], 0)
        pred = model(x)
        self.assertEqual(pred.shape, (3,))
        self.assertTrue((pred > 0).all())

    def test_masks_have_context_and_negatives_exclude_positive(self):
        for length in [2, 20, 60]:
            mask = span_mask(4, length, .5, 3, "cpu")
            self.assertTrue(mask.any(1).all())
            self.assertTrue((~mask).any(1).all())
            indices = negative_indices(4, length, 20, "cpu")
            self.assertTrue((indices != torch.arange(length)[None, :, None]).all())
            self.assertTrue(((indices >= 0) & (indices < length)).all())

    def test_blocks_have_distinct_initial_weights_and_validate_config(self):
        model = SeismicCountTransformer(ModelConfig(**small_config()["model"]))
        self.assertFalse(torch.equal(model.blocks[0].linear1.weight, model.blocks[1].linear1.weight))
        for kwargs in [{"heads": 3}, {"codebook_groups": 0}, {"position_kernel": 2}]:
            with self.assertRaises(ValueError):
                ModelConfig(**kwargs)

    def test_fit_does_not_use_held_out_samples_or_labels_and_reload_matches(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(12, 3, 80))
        y = np.arange(12, dtype=float) % 3
        train, val = np.arange(6), np.arange(6, 9)
        config = small_config()
        with contextlib.redirect_stdout(io.StringIO()):
            a, ssl_a, history_a = fit_experiment(x, y, train, val, 40, config)
            changed_x, changed_y = x.copy(), y.copy()
            changed_x[9:], changed_y[9:] = 1e6, 999
            b, ssl_b, history_b = fit_experiment(changed_x, changed_y, train, val, 40, config)
        self.assertEqual(history_a, history_b)
        for key in ssl_a["state_dict"]:
            torch.testing.assert_close(ssl_a["state_dict"][key], ssl_b["state_dict"][key], rtol=0, atol=0)
        for name in a:
            checkpoint, history, prediction = a[name]
            for key in checkpoint["state_dict"]:
                torch.testing.assert_close(checkpoint["state_dict"][key], b[name][0]["state_dict"][key], rtol=0, atol=0)
            self.assertEqual(history, b[name][1])
            self.assertEqual(checkpoint["best_epoch"], min(history, key=lambda r: r["validation_mae"])["epoch"])
            checkpoint.update(channels=["BHE", "BHN", "BHZ"], horizon_hours=1)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                torch.save(checkpoint, path)
                restored = torch.load(path, map_location="cpu", weights_only=True)
                actual = predict_checkpoint(restored, x[val], 40, checkpoint["channels"])
            np.testing.assert_allclose(actual, prediction, rtol=1e-5, atol=1e-6)
            with self.assertRaises(ValueError):
                predict_checkpoint(checkpoint, x[val], 100, checkpoint["channels"])
            with self.assertRaises(ValueError):
                predict_checkpoint(checkpoint, x[val], 40, ["BHZ", "BHN", "BHE"])
        with self.assertRaises(ValueError):
            predict_checkpoint(ssl_a, x[val], 40, ["BHE", "BHN", "BHZ"])

    def test_ssl_checkpoint_is_independent_of_all_count_labels(self):
        x = np.random.default_rng(9).normal(size=(9, 3, 80))
        with contextlib.redirect_stdout(io.StringIO()):
            _, a, _ = fit_experiment(x, np.zeros(9), np.arange(6), np.arange(6, 9), 40, small_config())
            _, b, _ = fit_experiment(x, np.ones(9) * 4, np.arange(6), np.arange(6, 9), 40, small_config())
        for key in a["state_dict"]:
            torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
