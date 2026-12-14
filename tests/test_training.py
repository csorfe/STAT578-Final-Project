import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from risk_ssl.augmentations import apply_common_scale, paired_views
from risk_ssl.data import ARCHIVE_NAME, DEFINITIONS_NAME, sha256
from risk_ssl.features import fit_standardizer
from risk_ssl.training import (
    _epoch_batches, _epoch_scale_schedule, canonical_hash, run_training, select_device,
)


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.names = ["vol_20", "common_log_vol_20", "relative_log_vol_20"]
        self.rules = {
            self.names[0]: {"under_common_positive_return_scaling": "multiply_by_a"},
            self.names[1]: {"under_common_positive_return_scaling": "add_log_a"},
            self.names[2]: {"under_common_positive_return_scaling": "unchanged"},
        }
        self.scaler = {
            "fit_split": "train", "features": self.names,
            "mean": dict(zip(self.names, [0.02, -4.0, 0.1])),
            "scale": dict(zip(self.names, [0.01, 0.5, 0.3])),
        }
        self.raw = torch.tensor([[0.01, -4.0, -0.2], [0.02, -4.0, 0.3],
                                 [0.04, -3.0, -0.1], [0.05, -3.0, 0.1]])
        self.dates = torch.tensor([0, 0, 1, 1])

    def test_transform_obeys_feature_homogeneity_before_centering(self):
        transformed = apply_common_scale(self.raw, torch.full((4,), math.log(2)),
                                         self.names, self.rules)
        torch.testing.assert_close(transformed[:, 0], self.raw[:, 0] * 2)
        torch.testing.assert_close(transformed[:, 1], self.raw[:, 1] + math.log(2))
        torch.testing.assert_close(transformed[:, 2], self.raw[:, 2])

    def test_pair_conditions_match_first_marginal_and_have_date_shared_scales(self):
        a, b, shared = paired_views(
            self.raw, self.dates, self.names, self.rules, self.scaler, "reference",
            generator=torch.Generator().manual_seed(578))
        c, d, independent = paired_views(
            self.raw, self.dates, self.names, self.rules, self.scaler, "common_scale",
            generator=torch.Generator().manual_seed(578))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, c)
        self.assertFalse(torch.equal(c, d))
        self.assertEqual(float(shared["mean_absolute_log_scale_difference"]), 0)
        for state in [shared, independent]:
            for key in ["log_scale_1", "log_scale_2"]:
                self.assertEqual(float(state[key][0]), float(state[key][1]))
                self.assertEqual(float(state[key][2]), float(state[key][3]))
        expected = (apply_common_scale(self.raw, shared["log_scale_1"], self.names,
                                       self.rules) - torch.tensor([0.02, -4, 0.1])) / (
                                           torch.tensor([0.01, 0.5, 0.3]))
        torch.testing.assert_close(a, expected)


def create_fixture(root: Path, windows=(5, 20)) -> Path:
    from risk_ssl.data import ARCHIVE_NAME, DEFINITIONS_NAME, sha256
    from risk_ssl.features import build_panel, fit_standardizer
    from risk_ssl.provenance import atomic_json

    processed = root / "data" / "processed"
    raw = root / "data" / "raw"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)
    for name in [ARCHIVE_NAME, DEFINITIONS_NAME]:
        (raw / name).write_bytes(b"fixture source for hash verification")
    atomic_json(root / "data" / "source_snapshot.json", {"files": {
        name: {"sha256": sha256(raw / name)} for name in [ARCHIVE_NAME, DEFINITIONS_NAME]
    }})
    dates = pd.bdate_range("2000-01-03", periods=160)
    data_config = {
        "windows": list(windows), "horizon": 3, "start": str(dates[25].date()),
        "end": str(dates[-1].date()), "train_end": str(dates[79].date()),
        "validation_end": str(dates[119].date()), "test_end": str(dates[-1].date()),
        "highlight": "BusEq",
    }
    frame = pd.DataFrame(np.random.default_rng(578).normal(0, .02, (160, 30)),
                         index=pd.DatetimeIndex(dates, name="date"),
                         columns=["BusEq", *[f"I{i}" for i in range(29)]])
    table, metadata = build_panel(frame, data_config)
    table.to_csv(processed / "panel.csv.gz", index=False, float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0})
    atomic_json(processed / "standardizer.json", fit_standardizer(table, metadata["feature_columns"]))
    metadata.update({
        "schema_version": 2, "data_config_sha256": canonical_hash(data_config),
        "source_archive_sha256": sha256(raw / ARCHIVE_NAME),
        "panel_sha256": sha256(processed / "panel.csv.gz"),
        "standardizer_sha256": sha256(processed / "standardizer.json"),
    })
    metadata["data_fingerprint"] = canonical_hash({k: metadata[k] for k in [
        "data_config_sha256", "source_archive_sha256", "panel_sha256", "standardizer_sha256"]})
    atomic_json(processed / "metadata.json", metadata)
    cfg = {
        "seed": 578, "data": data_config,
        "model": {"hidden_dims": [8], "embedding_dim": 4,
                  "projector_hidden_dim": 8, "projection_dim": 3},
        "objectives": {"infonce_temperature": 0.2, "vicreg": {
            "invariance_weight": 25.0, "variance_weight": 25.0,
            "covariance_weight": 1.0, "variance_floor": 1.0, "epsilon": 1e-4}},
        "training": {"epochs": 2, "batch_size": 257, "checkpoint_every_steps": 2,
                     "learning_rate": 1e-3, "cpu_threads": 1},
        "augmentation": {"scale_log_bound": math.log(2)},
    }
    path = root / "config.json"
    atomic_json(path, cfg)
    return path


class ResumeTests(unittest.TestCase):
    def _check_resume(self, method, augmentation):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            full = run_training(config, method, augmentation, root / "full",
                                device="cpu", project_root=root)
            stopped = run_training(config, method, augmentation, root / "resumed",
                                   device="cpu", project_root=root, _interrupt_after_steps=3)
            self.assertFalse(stopped["complete"])
            self.assertEqual(stopped["global_step"], 3)
            # Simulate log records written after the last durable checkpoint.
            log = root / "resumed" / "training_log.csv"
            with log.open("a") as output:
                output.write("999,999,999,999,,,,0.001,0,0\n")
            resumed = run_training(config, method, augmentation, root / "resumed",
                                   device="cpu", project_root=root, resume=True)
            self.assertTrue(full["complete"] and resumed["complete"])
            left = torch.load(root / "full" / "last.pt", weights_only=True)
            right = torch.load(root / "resumed" / "last.pt", weights_only=True)
            self.assertEqual(left["progress"]["global_step"], right["progress"]["global_step"])
            for key, tensor in left["model_state_dict"].items():
                torch.testing.assert_close(tensor, right["model_state_dict"][key], rtol=0, atol=0)
            def assert_nested(a, b):
                if isinstance(a, torch.Tensor):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                elif isinstance(a, dict):
                    self.assertEqual(set(a), set(b))
                    for key in a:
                        assert_nested(a[key], b[key])
                elif isinstance(a, (list, tuple)):
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        assert_nested(x, y)
                else:
                    self.assertEqual(a, b)
            assert_nested(left["optimizer_state_dict"], right["optimizer_state_dict"])
            assert_nested(left["rng_state"], right["rng_state"])
            with log.open() as source:
                steps = [int(row["global_step"]) for row in csv.DictReader(source)]
            self.assertEqual(steps, list(range(1, resumed["global_step"] + 1)))
            repeated = run_training(config, method, augmentation, root / "resumed",
                                    device="cpu", project_root=root, resume=True)
            self.assertTrue(repeated["complete"])
            self.assertEqual(repeated["global_step"], resumed["global_step"])

    def test_mid_epoch_resume_matches_uninterrupted_cpu_training(self):
        for method in ["infonce", "vicreg"]:
            for augmentation in ["reference", "common_scale"]:
                with self.subTest(method=method, augmentation=augmentation):
                    self._check_resume(method, augmentation)

    def test_resume_rejects_changed_training_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = create_fixture(root)
            run_training(config, "vicreg", "reference", root / "run", device="cpu",
                         project_root=root, _interrupt_after_steps=1)
            cfg = json.loads(config.read_text())
            cfg["training"]["learning_rate"] = 0.1
            config.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_training(config, "vicreg", "reference", root / "run", device="cpu",
                             project_root=root, resume=True)

    def test_unavailable_cuda_errors_explicitly(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA is available.")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            select_device("cuda")


if __name__ == "__main__":
    unittest.main()
