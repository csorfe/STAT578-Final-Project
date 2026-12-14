"""Reject changed snapshots, corrupted prepared files and leaked preprocessing."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from risk_ssl.data import ARCHIVE_NAME, DEFINITIONS_NAME, sha256
from risk_ssl.features import build_panel, fit_standardizer
from risk_ssl.provenance import atomic_json, canonical_hash, load_verified_dataset


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        raw = self.root / "data" / "raw"
        raw.mkdir(parents=True)
        for name in [ARCHIVE_NAME, DEFINITIONS_NAME]:
            (raw / name).write_bytes(b"test snapshot: integrity check does not parse ZIPs")
        atomic_json(self.root / "data" / "source_snapshot.json", {"files": {
            name: {"sha256": sha256(raw / name)} for name in [ARCHIVE_NAME, DEFINITIONS_NAME]
        }})
        dates = pd.bdate_range("2000-01-03", periods=160)
        cfg = {"windows": [5, 20], "horizon": 3, "start": str(dates[25].date()),
               "end": str(dates[-1].date()), "train_end": str(dates[79].date()),
               "validation_end": str(dates[119].date()), "test_end": str(dates[-1].date())}
        self.cfg = {"seed": 578, "data": cfg, "model": {"embedding_dim": 64}}
        self.config_path = self.root / "config.json"
        atomic_json(self.config_path, self.cfg)
        frame = pd.DataFrame(np.random.default_rng(578).normal(0, .02, (160, 30)),
                             index=pd.DatetimeIndex(dates, name="date"),
                             columns=["BusEq", *[f"I{i}" for i in range(29)]])
        self.panel, self.metadata = build_panel(frame, cfg)
        self.processed = self.root / "data" / "processed"
        self.processed.mkdir()
        self.panel.to_csv(self.processed / "panel.csv.gz", index=False, float_format="%.17g")
        atomic_json(self.processed / "standardizer.json", fit_standardizer(self.panel, self.metadata["feature_columns"]))
        self.metadata.update({"schema_version": 2, "data_config_sha256": canonical_hash(cfg),
                              "source_archive_sha256": sha256(raw / ARCHIVE_NAME)})
        self.commit_manifest()

    def commit_manifest(self):
        self.metadata["panel_sha256"] = sha256(self.processed / "panel.csv.gz")
        self.metadata["standardizer_sha256"] = sha256(self.processed / "standardizer.json")
        atomic_json(self.processed / "metadata.json", self.metadata)

    def test_verified_data_survive_model_only_config_edit(self):
        self.cfg["model"]["embedding_dim"] = 16
        atomic_json(self.config_path, self.cfg)
        panel, _, _ = load_verified_dataset(self.root, self.config_path)
        self.assertEqual(len(panel), len(self.panel))

    def test_changed_source_is_rejected(self):
        (self.root / "data" / "raw" / ARCHIVE_NAME).write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            load_verified_dataset(self.root, self.config_path)

    def test_partial_or_tampered_preparation_is_rejected(self):
        path = self.processed / "panel.csv.gz"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            load_verified_dataset(self.root, self.config_path)

    def test_leaked_scaler_rejected_even_with_updated_file_hash(self):
        path = self.processed / "standardizer.json"
        scaler = json.loads(path.read_text())
        scaler["mean"][self.metadata["feature_columns"][0]] += 1
        atomic_json(path, scaler)
        self.commit_manifest()
        with self.assertRaisesRegex(ValueError, "training rows"):
            load_verified_dataset(self.root, self.config_path)


if __name__ == "__main__":
    unittest.main()
