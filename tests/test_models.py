import unittest

import torch

from risk_ssl.diagnostics import describe_features
from risk_ssl.models import TabularSSLModel
from risk_ssl.objectives import info_nce, vicreg


class ObjectiveTests(unittest.TestCase):
    def test_infonce_prefers_correct_correspondences(self):
        z = torch.eye(8)
        correct = info_nce(z, z, temperature=0.1)
        mismatched = info_nce(z, z.roll(1, dims=0), temperature=0.1)
        self.assertLess(float(correct), float(mismatched))

    def test_vicreg_penalizes_a_constant_representation(self):
        torch.manual_seed(578)
        healthy = torch.randn(1024, 8)
        constant = torch.zeros_like(healthy)
        healthy_loss, _ = vicreg(healthy, healthy)
        collapsed_loss, components = vicreg(constant, constant)
        self.assertGreater(float(collapsed_loss), float(healthy_loss))
        self.assertAlmostEqual(float(components["invariance"]), 0)
        self.assertGreater(float(components["variance"]), 0.9)

    def test_both_objectives_backpropagate_through_shared_architecture(self):
        torch.manual_seed(578)
        for method in ["infonce", "vicreg"]:
            model = TabularSSLModel(11)
            x = torch.randn(32, 11)
            first, second = model(x), model(x + 0.01 * torch.randn_like(x))
            self.assertEqual(first["h"].shape, (32, 64))
            self.assertEqual(first["z"].shape, (32, 32))
            loss = info_nce(first["z"], second["z"]) if method == "infonce" else (
                vicreg(first["z"], second["z"])[0]
            )
            loss.backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())


class DiagnosticTests(unittest.TestCase):
    def test_norms_can_retain_information_when_directions_are_constant(self):
        scales = torch.arange(1, 33).float().unsqueeze(1)
        report = describe_features(scales * torch.ones(1, 8))
        self.assertGreater(report["raw_covariance_trace"], 0)
        self.assertGreater(report["norm_std"], 0)
        self.assertAlmostEqual(report["normalized_std_mean"], 0, places=12)
        self.assertAlmostEqual(report["effective_rank_cov"], 1, places=6)

    def test_constant_raw_features_are_marked_degenerate(self):
        report = describe_features(torch.ones(32, 8))
        self.assertTrue(report["zero_raw_variance"])
        self.assertEqual(report["effective_rank_cov"], 0)
        self.assertEqual(report["near_constant_coordinate_fraction"], 1)
        self.assertAlmostEqual(report["uniformity_log_mean_exp_neg_two_squared_distance"], 0, places=5)

    def test_equal_spectrum_uses_all_available_directions(self):
        x = torch.cat([torch.eye(8), -torch.eye(8)])
        report = describe_features(x)
        self.assertAlmostEqual(report["effective_rank_cov"], 8, places=6)
        self.assertAlmostEqual(report["raw_spectrum"]["participation_ratio"], 8, places=6)
        self.assertAlmostEqual(report["raw_spectrum"]["top_eigenvalue_fraction"], 1 / 8)
        self.assertAlmostEqual(report["mean_absolute_coordinate_correlation"], 0)


if __name__ == "__main__":
    unittest.main()
