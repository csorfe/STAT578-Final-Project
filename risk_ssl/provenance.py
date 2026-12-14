"""Validate the data snapshot and preprocessing before training or evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ARCHIVE_NAME, DEFINITIONS_NAME, sha256
from .features import fit_standardizer


def canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_snapshot(root: Path) -> dict:
    manifest = root / "data" / "source_snapshot.json"
    if not manifest.exists():
        raise ValueError("Missing data/source_snapshot.json. Run download_data.py first.")
    snapshot = json.loads(manifest.read_text())
    for name in [ARCHIVE_NAME, DEFINITIONS_NAME]:
        source = root / "data" / "raw" / name
        if not source.exists() or sha256(source) != snapshot["files"][name]["sha256"]:
            raise ValueError(f"Source snapshot mismatch: {name}. Restore the recorded archive.")
    return snapshot


def load_verified_dataset(root: Path, config_path: Path) -> tuple[pd.DataFrame, dict, dict]:
    cfg = json.loads(Path(config_path).read_text())
    verify_snapshot(root)
    processed = root / "data" / "processed"
    metadata = json.loads((processed / "metadata.json").read_text())
    if metadata.get("schema_version") != 2:
        raise ValueError("Old or incomplete prepared data. Rerun prepare_data.py.")
    if metadata["data_config_sha256"] != canonical_hash(cfg["data"]):
        raise ValueError("Data configuration changed. Rerun prepare_data.py with this config.")
    if metadata["source_archive_sha256"] != sha256(root / "data" / "raw" / ARCHIVE_NAME):
        raise ValueError("Prepared data use a different source archive. Rerun prepare_data.py.")
    for filename, key in [("panel.csv.gz", "panel_sha256"),
                          ("standardizer.json", "standardizer_sha256")]:
        if sha256(processed / filename) != metadata[key]:
            raise ValueError(f"Prepared artifact mismatch: {filename}. Rerun prepare_data.py.")
    panel = pd.read_csv(processed / "panel.csv.gz", parse_dates=["date", "target_end_date"],
                        float_precision="round_trip")
    scaler = json.loads((processed / "standardizer.json").read_text())
    names = metadata["feature_columns"]
    numeric = names + ["target_vol", "target_log_vol", "target_common_log_vol",
                       "target_relative_log_vol"]
    if not np.isfinite(panel[numeric].to_numpy()).all():
        raise ValueError("Nonfinite feature or target values.")
    if panel.duplicated(["date", "industry"]).any():
        raise ValueError("Duplicate industry/date rows.")
    if panel.groupby("date").size().ne(30).any() or panel["industry"].nunique() != 30:
        raise ValueError("Expected complete 30-industry date cross-sections.")
    if panel.groupby("date")["split"].nunique().ne(1).any():
        raise ValueError("A date appears in multiple splits.")
    if set(panel["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test splits only.")
    if not (panel["target_end_date"] > panel["date"]).all():
        raise ValueError("Targets must be strictly in the future.")
    bounds = [("train", cfg["data"]["start"], cfg["data"]["train_end"]),
              ("validation", str(pd.Timestamp(cfg["data"]["train_end"]) + pd.Timedelta(days=1)),
               cfg["data"]["validation_end"]),
              ("test", str(pd.Timestamp(cfg["data"]["validation_end"]) + pd.Timedelta(days=1)),
               cfg["data"]["test_end"])]
    for split, start, end in bounds:
        rows = panel[panel["split"] == split]
        if rows.empty or not rows["date"].between(start, end).all() or not (rows["target_end_date"] <= end).all():
            raise ValueError(f"Invalid temporal boundary in {split}.")
        if len(rows) != metadata["splits"][split]["rows"]:
            raise ValueError(f"Recorded row count differs for {split}.")
    target = panel["target_log_vol"].to_numpy()
    common = panel.groupby("date")["target_log_vol"].transform("mean").to_numpy()
    if not np.allclose(common, panel["target_common_log_vol"], rtol=1e-10, atol=1e-10):
        raise ValueError("Common target is not the same-date mean log volatility.")
    if not np.allclose(target - common, panel["target_relative_log_vol"], rtol=1e-10, atol=1e-10):
        raise ValueError("Relative target decomposition is inconsistent.")
    expected = fit_standardizer(panel, names)
    if scaler.get("features") != names or scaler.get("fit_split") != "train":
        raise ValueError("Feature/preprocessing metadata mismatch.")
    for key in ["mean", "scale"]:
        a = np.array([scaler[key][name] for name in names])
        b = np.array([expected[key][name] for name in names])
        if not np.allclose(a, b, rtol=1e-9, atol=1e-12) or not np.isfinite(a).all():
            raise ValueError("Preprocessing does not match training rows.")
    if any(value <= 0 for value in scaler["scale"].values()):
        raise ValueError("Standardizer scales must be positive.")
    return panel, metadata, scaler
