"""Reference linear historical readouts from all eleven features or five anchors."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _load_data, select_ridge
from risk_ssl.features import standardize
from risk_ssl.provenance import atomic_json

ROOT = Path(__file__).resolve().parent


def evaluate(config_path: Path, output: Path) -> dict:
    cfg = load_config(config_path)
    tables, metadata, scaler, data_hash = _load_data(config_path, cfg, False)
    columns = metadata["feature_columns"]
    arrays = {split: standardize(table, scaler) for split, table in tables.items()}
    anchor = [columns.index(name) for name in ("mean_return_20", "vol_20", "mean_abs_return_20",
                                              "common_log_vol_20", "relative_log_vol_20")]
    targets = {target: {split: table[target].to_numpy() for split,table in tables.items()}
               for target in ("common_log_vol_20", "relative_log_vol_20")}
    for window in (5,60):
        if not all((table[f"vol_{window}"] > 0).all() for table in tables.values()):
            raise ValueError("Log-volatility target requires positive historical volatility.")
        targets[f"log_vol_{window}"] = {split: np.log(table[f"vol_{window}"].to_numpy())
                                          for split,table in tables.items()}
    targets["log_vol_5_minus_60"] = {split: targets["log_vol_5"][split]-targets["log_vol_60"][split]
                                   for split in tables}
    results = {}
    for name, x in (("Raw eleven features", arrays), ("20-day anchor features", {s:a[:,anchor] for s,a in arrays.items()})):
        results[name] = {}
        for quantity,y in targets.items():
            readout, choice = select_ridge(x["train"], y["train"], x["validation"], y["validation"],
                                          cfg["evaluation"]["ridge_alphas"])
            scores = {}
            for split in ("validation", "test"):
                mse = float(np.mean((readout.predict(x[split])-y[split])**2))
                variance = float(np.var(y[split]))
                scores[split] = {"mse":mse,"r2":1-mse/variance if variance>0 else None}
            results[name][quantity] = {"scores":scores,"selected_alpha":choice["selected_alpha"]}
    summary = {"seed":cfg["seed"],"panel_sha256":data_hash,"results":results,
               "interpretation":"Historical accessibility reference using the same training and validation ridge protocol; anchor-only results are linear, not upper bounds for all nonlinear predictors."}
    output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(output,summary)
    print(output)
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/masking_100.json")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/extended_historical_baselines.json")
    args=parser.parse_args()
    evaluate(args.config,args.output)
