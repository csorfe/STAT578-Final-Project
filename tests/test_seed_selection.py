"""Seed overrides, reproducible execution, and the narrow legacy exemption."""

import argparse
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from risk_ssl import checkpoint_compatibility
from risk_ssl.checkpoint_compatibility import contracts_match, implementation_is_compatible
from risk_ssl.configuration import (
    load_config, parse_seed, seed_output_directory, validate_seed,
)
from risk_ssl.diagnostics import describe_features
from risk_ssl.evaluation import _load_encoder, evaluate_runs, paired_date_block_interval
from risk_ssl.provenance import canonical_hash, load_verified_dataset
from risk_ssl.training import implementation_fingerprint, run_training, seed_everything
from test_training import create_fixture


class SeedConfigurationTests(unittest.TestCase):
    def test_seed_validation_supports_numpy_and_sklearn_range(self):
        for seed in [0, 578, 2**32 - 1]:
            self.assertEqual(validate_seed(seed), seed)
            self.assertEqual(parse_seed(str(seed)), seed)
        for seed in [-1, 2**32, True, False, 1.5, "578", None]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                validate_seed(seed)
        for value in ["-1", str(2**32), "1.5", "abc"]:
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                parse_seed(value)

    def test_override_preserves_config_file_and_isolates_other_seed_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"seed": 578, "data": {"horizon": 20}}))
            original = config.read_bytes()
            self.assertEqual(load_config(config)["seed"], 578)
            overridden = load_config(config, seed=7)
            self.assertEqual(overridden["seed"], 7)
            self.assertEqual(overridden["data"], {"horizon": 20})
            self.assertEqual(config.read_bytes(), original)
            for mode in ["full", "smoke", "runs", "evaluation"]:
                self.assertEqual(seed_output_directory(root, mode, 578), root / "outputs" / mode)
                self.assertEqual(seed_output_directory(root, mode, 7),
                                 root / "outputs" / f"{mode}_seed7")
            config.write_text('{"data": {}}')
            self.assertEqual(load_config(config)["seed"], 578)

    def test_every_global_rng_repeats_for_selected_seed(self):
        def draws(seed):
            seed_everything(seed)
            return random.random(), np.random.random(8), torch.rand(8)

        first, second, changed = draws(7), draws(7), draws(8)
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
        self.assertNotEqual(first[0], changed[0])
        self.assertFalse(np.array_equal(first[1], changed[1]))
        self.assertFalse(torch.equal(first[2], changed[2]))

    def test_diagnostic_and_bootstrap_streams_use_explicit_seed(self):
        features = torch.randn(150, 5, generator=torch.Generator().manual_seed(99))
        first = describe_features(features, seed=7)
        self.assertEqual(first, describe_features(features, seed=7))
        self.assertEqual(first["uniformity_seed"], 7)
        self.assertNotEqual(first["uniformity_log_mean_exp_neg_two_squared_distance"],
                            describe_features(features, seed=8)[
                                "uniformity_log_mean_exp_neg_two_squared_distance"])
        loss = np.random.default_rng(99).normal(size=120)
        interval = paired_date_block_interval(loss, np.zeros_like(loss), seed=7)
        self.assertEqual(interval, paired_date_block_interval(loss, np.zeros_like(loss), seed=7))
        self.assertEqual(interval["seed"], 7)
        self.assertNotEqual(interval["ci_95"], paired_date_block_interval(
            loss, np.zeros_like(loss), seed=8)["ci_95"])


class SeedTrainingTests(unittest.TestCase):
    def test_nondefault_seed_repeats_exactly_after_resume_and_rejects_other_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            original = config.read_bytes()
            run_training(config, "infonce", "common_scale", root / "full", device="cpu",
                         project_root=root, seed=7)
            stopped = run_training(config, "infonce", "common_scale", root / "resumed",
                                   device="cpu", project_root=root, seed=7,
                                   _interrupt_after_steps=3)
            self.assertFalse(stopped["complete"])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_training(config, "infonce", "common_scale", root / "resumed",
                             device="cpu", project_root=root, seed=8, resume=True)
            run_training(config, "infonce", "common_scale", root / "resumed",
                         device="cpu", project_root=root, seed=7, resume=True)
            full = torch.load(root / "full" / "last.pt", weights_only=True)
            resumed = torch.load(root / "resumed" / "last.pt", weights_only=True)
            for value in [full, resumed]:
                self.assertEqual(value["seed"], 7)
                self.assertEqual(value["config_state"]["seed"], 7)
                self.assertEqual(value["contract"]["seed"], 7)
                self.assertEqual(value["config_sha256"], canonical_hash(load_config(config, 7)))
            for name, tensor in full["model_state_dict"].items():
                torch.testing.assert_close(tensor, resumed["model_state_dict"][name], rtol=0, atol=0)
            torch.testing.assert_close(full["rng_state"]["torch"], resumed["rng_state"]["torch"],
                                       rtol=0, atol=0)
            self.assertEqual(full["rng_state"]["python"], resumed["rng_state"]["python"])
            self.assertEqual(full["rng_state"]["numpy"], resumed["rng_state"]["numpy"])
            run_training(config, "infonce", "common_scale", root / "other", device="cpu",
                         project_root=root, seed=8)
            changed = torch.load(root / "other" / "last.pt", weights_only=True)
            self.assertTrue(any(not torch.equal(tensor, changed["model_state_dict"][name])
                                for name, tensor in full["model_state_dict"].items()))
            self.assertEqual(config.read_bytes(), original)

    def test_completed_legacy_resume_preserves_artifacts_and_all_other_contract_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            run = root / "run"
            run_training(config, "vicreg", "reference", run, device="cpu", project_root=root)
            checkpoint_path = run / "last.pt"
            checkpoint = torch.load(checkpoint_path, weights_only=True)
            manifest = json.loads((Path(checkpoint_compatibility.__file__).parent /
                                   "seed_interface_compatibility.json").read_text())
            checkpoint["contract"]["implementation_sha256"] = manifest["previous_implementation_sha256"]
            checkpoint["contract_hash"] = canonical_hash(checkpoint["contract"])
            torch.save(checkpoint, checkpoint_path)
            before = {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()}
            result = run_training(config, "vicreg", "reference", run, device="cpu",
                                  project_root=root, seed=578, resume=True)
            self.assertTrue(result["complete"] and result["resumed"])
            self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir()
                                      if path.is_file()})
            changed = load_config(config)
            changed["training"]["learning_rate"] = .2
            config.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_training(config, "vicreg", "reference", run, device="cpu",
                             project_root=root, resume=True)


class SeedEvaluationTests(unittest.TestCase):
    def test_effective_seed_reaches_evaluation_diagnostics_and_both_bootstrap_families(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            cfg = load_config(config)
            cfg["evaluation"] = {"tree_iterations": 3, "bootstrap_resamples": 20}
            config.write_text(json.dumps(cfg))
            original = config.read_bytes()
            runs = []
            for augmentation in ["reference", "common_scale"]:
                run = root / augmentation
                run_training(config, "infonce", augmentation, run, device="cpu",
                             project_root=root, seed=7)
                runs.append(run)
            with patch("risk_ssl.evaluation.ROOT", root):
                summary = evaluate_runs(config, runs, root / "evaluation", device="cpu", seed=7)
            self.assertEqual(summary["seed"], 7)
            self.assertEqual(summary["config_sha256"], canonical_hash(load_config(config, 7)))
            self.assertEqual(summary["validation_selections"]["Raw-feature boosted trees"][
                "parameters"]["random_state"], 7)
            for report in summary["validation_feature_diagnostics"].values():
                for kind in ["h", "z", "normalized_z"]:
                    self.assertEqual(report[kind]["uniformity_seed"], 7)
            for comparisons in summary["paired_test_loss_intervals_vs_raw_ridge"].values():
                for interval in comparisons.values():
                    self.assertEqual(interval["seed"], 7)
            contrasts = summary["paired_augmentation_test_loss_intervals"]
            self.assertTrue(contrasts)
            for metrics in contrasts.values():
                for blocks in metrics.values():
                    for interval in blocks.values():
                        self.assertEqual(interval["seed"], 7)
            _, metadata, scaler = load_verified_dataset(root, config)
            with self.assertRaisesRegex(ValueError, "seed differs"):
                _load_encoder(runs[0], load_config(config, 8), metadata, scaler,
                              metadata["panel_sha256"], torch.device("cpu"), False)
            self.assertEqual(config.read_bytes(), original)


class LegacySeedCompatibilityTests(unittest.TestCase):
    def test_legacy_exemption_is_seed_specific_and_rejects_later_source_changes(self):
        current = implementation_fingerprint()
        manifest = json.loads((Path(checkpoint_compatibility.__file__).parent /
                               "seed_interface_compatibility.json").read_text())
        legacy = manifest["previous_implementation_sha256"]
        self.assertTrue(implementation_is_compatible(legacy, current, 578))
        self.assertFalse(implementation_is_compatible(legacy, current, 7))
        self.assertFalse(implementation_is_compatible("unrecognized", current, 578))
        with patch("risk_ssl.checkpoint_compatibility.sha256", return_value="changed source"):
            self.assertFalse(implementation_is_compatible(legacy, current, 578))
        saved = {"seed": 578, "implementation_sha256": legacy, "training": {"epochs": 2}}
        expected = {**saved, "implementation_sha256": current}
        self.assertTrue(contracts_match(saved, expected))
        self.assertFalse(contracts_match(saved, {**expected, "training": {"epochs": 3}}))


if __name__ == "__main__":
    unittest.main()
