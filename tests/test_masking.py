"""Mask semantics, exact recovery, and new probe paths."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from risk_ssl.configuration import load_config
from risk_ssl.evaluation import evaluate_runs
from risk_ssl.masking import mask_schedule, mask_indices, paired_masks
from risk_ssl.provenance import atomic_json
from risk_ssl.training import run_training
from test_training import create_fixture


class MaskTests(unittest.TestCase):
    def test_shared_and_independent_masks_have_matched_marginals(self):
        names = [f"{kind}_{w}" for w in (5, 20, 60)
                 for kind in ("mean_return", "vol", "mean_abs_return")]
        names += ["common_log_vol_20", "relative_log_vol_20"]
        x = torch.arange(1, 12, dtype=torch.float32).repeat(10000, 1)
        a, b = mask_schedule(578, 0, len(x), .2)
        first, second = paired_masks(x, a, b, names, (5, 60), "shared_mask")
        left, right = paired_masks(x, a, b, names, (5, 60), "independent_mask")
        self.assertTrue(torch.equal(first, second) and torch.equal(first, left))
        self.assertFalse(torch.equal(left, right))
        for ids, views in [(a, left), (b, right)]:
            count = torch.bincount(ids, minlength=3).float() / len(ids)
            torch.testing.assert_close(count, torch.tensor([.2, .4, .4]), atol=.02, rtol=0)
            for group, indices in enumerate(mask_indices(names, (5, 60)), 1):
                rows = ids == group
                self.assertTrue((views[rows][:, indices] == 0).all())
                self.assertTrue((views[rows][:, 11 + group - 1] == 1).all())
                kept = [i for i in range(11) if i not in indices]
                self.assertTrue(torch.equal(views[rows][:, kept], x[rows][:, kept]))
            self.assertTrue(torch.equal(views[ids == 0, :11], x[ids == 0]))
            self.assertTrue((views[ids == 0, 11:] == 0).all())

    def test_mask_training_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root, (5, 20, 60))
            cfg = load_config(config)
            cfg["augmentation"].update(mask_windows=[5, 60], mask_clean_probability=.2)
            cfg["training"]["geometry_every_epochs"] = 1
            cfg["evaluation"] = {"tree_iterations": 3, "bootstrap_resamples": 20}
            atomic_json(config, cfg)
            shared = root / "shared"
            run_training(config, "vicreg", "shared_mask", shared, device="cpu", project_root=root)
            full, partial = root / "full", root / "partial"
            run_training(config, "vicreg", "independent_mask", full, device="cpu", project_root=root)
            stopped = run_training(config, "vicreg", "independent_mask", partial, device="cpu",
                                   project_root=root, _interrupt_after_steps=2)
            self.assertFalse(stopped["complete"])
            run_training(config, "vicreg", "independent_mask", partial, device="cpu",
                         project_root=root, resume=True)
            left = torch.load(full / "last.pt", weights_only=True)
            right = torch.load(partial / "last.pt", weights_only=True)
            self.assertEqual(left["model_config"]["input_dim"], 13)
            for name, tensor in left["model_state_dict"].items():
                torch.testing.assert_close(tensor, right["model_state_dict"][name], atol=0, rtol=0)
            self.assertEqual(left["geometry_history"], right["geometry_history"])
            self.assertEqual([x["epoch"] for x in left["geometry_history"]], [0, 1, 2])
            with patch("risk_ssl.evaluation.ROOT", root):
                summary = evaluate_runs(config, [shared, full], root / "evaluation", device="cpu")
            self.assertIn("vicreg [h]", summary["paired_masking_test_loss_intervals"])
            name = "vicreg/independent_mask"
            self.assertIn("test", summary["historical_retention_probes"][name]["log_vol_5_minus_60"]["h"]["scores"])
            self.assertEqual(set(summary["masked_input_forecast_metrics"][name + " [h]"]), {"5", "60"})
            self.assertIn("mask", summary["validation_feature_diagnostics"][name]["positive_pair_alignment"])


if __name__ == "__main__":
    unittest.main()
