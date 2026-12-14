"""Build the past-only feature table and explicitly forward-looking outcomes."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from risk_ssl.data import ARCHIVE_NAME, read_french_returns, sha256
from risk_ssl.features import build_panel, fit_standardizer
from risk_ssl.provenance import atomic_json, canonical_hash, verify_snapshot

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_snapshot(ROOT)
    archive = ROOT / "data" / "raw" / ARCHIVE_NAME
    if not archive.exists():
        raise SystemExit("Run download_data.py first.")
    returns = read_french_returns(archive, cfg["data"]["weighting"])
    panel, metadata = build_panel(returns, cfg["data"])
    metadata.update({
        "source_archive_sha256": sha256(archive),
        "schema_version": 2,
        "data_config_sha256": canonical_hash(cfg["data"]),
        "preparation_config_sha256": canonical_hash(cfg),
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "highlight_industry": cfg["data"]["highlight"],
    })
    destination = ROOT / "data" / "processed"
    destination.mkdir(parents=True, exist_ok=True)
    staged_panel = destination / "panel.csv.gz.tmp"
    panel.to_csv(staged_panel, index=False, float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0})
    scaler = fit_standardizer(panel, metadata["feature_columns"])
    atomic_json(destination / "standardizer.json", scaler)
    staged_panel.replace(destination / "panel.csv.gz")
    metadata["panel_sha256"] = sha256(destination / "panel.csv.gz")
    metadata["standardizer_sha256"] = sha256(destination / "standardizer.json")
    metadata["data_fingerprint"] = canonical_hash({
        key: metadata[key] for key in ["data_config_sha256", "source_archive_sha256",
                                      "panel_sha256", "standardizer_sha256"]
    })
    # Commit the manifest last: interrupted preparation is detected by hash checks.
    atomic_json(destination / "metadata.json", metadata)
    print(json.dumps(metadata["splits"], indent=2))
    print(f"Saved {len(panel)} rows, {len(metadata['feature_columns'])} numeric features.")


if __name__ == "__main__":
    main()
