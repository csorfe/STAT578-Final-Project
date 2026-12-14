"""Test statistical identities, calibration selection, and both evaluation modes."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from risk_ssl.evaluation import (
    evaluate_runs, paired_date_block_interval, risk_metrics, scale_response, select_ridge,
)
from risk_ssl.training import run_training
from test_training import create_fixture


class MetricTests(unittest.TestCase):
    def test_common_error_can_change_without_changing_rank(self):
        rows = pd.DataFrame({"date": np.repeat(pd.date_range("2000-01-01", periods=3), 3),
                             "industry": ["A", "B", "C"] * 3,
                             "target_log_vol": np.tile([-5., -4., -3.], 3)})
        summary, _ = risk_metrics(rows, rows["target_log_vol"].to_numpy() + np.log(2))
        self.assertAlmostEqual(summary["rank_ic"], 1.)
        self.assertAlmostEqual(summary["relative_log_mse"], 0.)
        self.assertAlmostEqual(summary["absolute_log_mse"], np.log(2) ** 2)
        self.assertAlmostEqual(summary["common_log_mse"], summary["absolute_log_mse"])

    def test_norm_change_is_not_hidden_by_constant_direction(self):
        a = np.array([[1., 2.], [2., 4.], [3., 6.]])
        result = scale_response(a, 2 * a)
        self.assertAlmostEqual(result["mean_cosine_change"], 0.)
        self.assertGreater(result["raw_rms_change"], 0.)
        self.assertAlmostEqual(result["mean_norm_ratio"], 2.)

    def test_ridge_uses_training_preprocessing_and_validation_selection(self):
        x = np.arange(30, dtype=float).reshape(10, 3)
        model, info = select_ridge(x, x[:, 0] * .2, x + 100, (x[:, 0] + 100) * .2)
        np.testing.assert_allclose(model.mean, x.mean(axis=0))
        self.assertIn(info["selected_alpha"], [.01, 1., 100.])

    def test_paired_block_bootstrap_is_deterministic_and_paired(self):
        loss = np.arange(120, dtype=float)
        first = paired_date_block_interval(loss, loss + 2)
        second = paired_date_block_interval(loss, loss + 2)
        self.assertEqual(first, second)
        np.testing.assert_allclose(first["ci_95"], [-2., -2.])


class EvaluationIntegrationTests(unittest.TestCase):
    def test_full_synthetic_protocol_and_validation_only_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            cfg = json.loads(config.read_text())
            cfg["evaluation"] = {"tree_iterations": 3, "bootstrap_resamples": 20}
            config.write_text(json.dumps(cfg))
            runs = []
            for augmentation in ["reference", "common_scale"]:
                run = root / augmentation
                run_training(config, "infonce", augmentation, run, device="cpu", project_root=root)
                runs.append(run)
            with patch("risk_ssl.evaluation.ROOT", root):
                full = evaluate_runs(config, runs, root / "full_evaluation", device="cpu")
                smoke = evaluate_runs(config, [], root / "smoke_evaluation", device="cpu", smoke=True)
            self.assertEqual(full["evaluation_splits"], ["validation", "test"])
            self.assertIn("infonce [h]", full["paired_augmentation_test_loss_intervals"])
            self.assertEqual(smoke["evaluation_splits"], ["validation"])
            self.assertEqual(smoke["paired_test_loss_intervals_vs_raw_ridge"], {})
            self.assertTrue(all("test" not in metrics for metrics in smoke["metrics"].values()))
            for name in ["summary", "predictions", "key_figure"]:
                self.assertTrue(Path(full["artifact_paths"][name]).is_file())
            saved = pd.read_csv(smoke["artifact_paths"]["predictions"])
            self.assertEqual(set(saved["split"]), {"validation"})


if __name__ == "__main__":
    unittest.main()
