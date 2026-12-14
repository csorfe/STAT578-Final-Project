"""Label-free forecast response to historical amplitude perturbation.

Freeze encoders and fit the same clean-input ridge readouts as the main evaluation.
On the original validation dates, compare predictions with predictions after
positive scaling of historical inputs. No synthetic future labels are assumed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from risk_ssl.augmentations import apply_common_scale
from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _embed, _load_data, _load_encoder, resolve_device, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows
from risk_ssl.provenance import atomic_json
from risk_ssl.training import seed_everything


ROOT = Path(__file__).resolve().parent


def response(reference: np.ndarray, transformed: np.ndarray, factor: float,
             industries: int) -> dict:
    """Decompose forecast *changes*, not errors against a synthetic target."""
    delta = np.asarray(transformed, dtype=float) - np.asarray(reference, dtype=float)
    if delta.ndim != 1 or not len(delta) or len(delta) % industries or factor <= 0 or factor == 1:
        raise ValueError("A nontrivial positive scale and complete date cross-sections are required.")
    changes = delta.reshape(-1, industries)
    common = changes.mean(axis=1)
    relative = changes - common[:, None]
    common_msd = float(np.mean(common**2))
    relative_msd = float(np.mean(relative**2))
    total = float(np.mean(changes**2))
    if not np.isclose(total, common_msd + relative_msd, atol=1e-10, rtol=1e-8):
        raise ArithmeticError("Forecast-change decomposition failed.")
    return {
        "mean_signed_log_forecast_change": float(delta.mean()),
        "mean_common_log_forecast_change_per_log_scale": float(common.mean() / math.log(factor)),
        "root_mean_square_change": float(np.sqrt(total)),
        "common_root_mean_square_change": float(np.sqrt(common_msd)),
        "relative_root_mean_square_change": float(np.sqrt(relative_msd)),
        "mean_absolute_log_forecast_change": float(np.abs(delta).mean()),
    }


def describe_features(embeddings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    values = dict(embeddings)
    for kind in ("h", "z"):
        norm = np.linalg.norm(values[kind], axis=1, keepdims=True)
        values[f"{kind}_norm"] = norm
        if kind == "h":
            values["normalized_h"] = values[kind] / np.maximum(norm, 1e-12)
    return values


def evaluate(directory: Path, output: Path, device: str = "cpu") -> dict:
    base = directory.resolve()
    config_path = base / "config.json"
    config = load_config(config_path)
    seed = config["seed"]
    seed_everything(seed)
    torch.set_num_threads(config.get("evaluation", {}).get("cpu_threads", 1))
    target_device = resolve_device(device)
    # Existing smoke=False loader verifies chronological data and prepared hashes.
    # Immediately discard the test table: this diagnostic uses validation only.
    tables, metadata, scaler, data_hash = _load_data(config_path, config, False)
    del tables["test"]
    columns = metadata["feature_columns"]
    windows = mask_windows(config)
    arrays = {split: standardize(table, scaler) for split, table in tables.items()}
    labels = {split: table["target_log_vol"].to_numpy() for split, table in tables.items()}
    clean = {split: clean_input(torch.from_numpy(array), windows).numpy() for split, array in arrays.items()}
    alphas = config["evaluation"]["ridge_alphas"]
    raw = torch.from_numpy(tables["validation"][columns].to_numpy(dtype=np.float32))
    count = tables["validation"].groupby("date").size()
    if count.nunique() != 1:
        raise ValueError("Validation must have complete fixed-size cross-sections.")
    industries = int(count.iloc[0])
    factors = (.5, 2.)
    transformed = {}
    for factor in factors:
        transformed_raw = apply_common_scale(raw, torch.full((len(raw),), math.log(factor)), columns,
                                             metadata["feature_scaling_rules"])
        # Apply the original training standardizer after the financial transform.
        centers = torch.tensor([scaler["mean"][c] for c in columns], dtype=raw.dtype)
        scales = torch.tensor([scaler["scale"][c] for c in columns], dtype=raw.dtype)
        transformed[factor] = ((transformed_raw - centers) / scales).numpy()

    results = {}

    def readout_responses(train: np.ndarray, validation: np.ndarray, variants: dict[float, np.ndarray]) -> dict:
        probe, choice = select_ridge(train, labels["train"], validation, labels["validation"], alphas)
        pred = probe.predict(validation)
        return {"selected_alpha": choice["selected_alpha"], "factors": {
            str(factor): response(pred, probe.predict(array), factor, industries)
            for factor, array in variants.items()
        }}

    results["Raw-feature ridge"] = {"raw": readout_responses(arrays["train"], arrays["validation"], transformed)}
    anchor = [columns.index(name) for name in ("mean_return_20", "vol_20", "mean_abs_return_20",
                                              "common_log_vol_20", "relative_log_vol_20")]
    results["20-day anchor ridge"] = {"raw": readout_responses(arrays["train"][:, anchor],
        arrays["validation"][:, anchor], {factor: x[:, anchor] for factor, x in transformed.items()})}
    for run in sorted((base / "runs").iterdir()):
        if not (run / "last.pt").is_file():
            continue
        model, source = _load_encoder(run, config, metadata, scaler, data_hash, target_device, False)
        name = f"{source['method']}/{source['augmentation']}"
        embedded = {split: describe_features(_embed(model, x, target_device)) for split, x in clean.items()}
        variants = {factor: describe_features(_embed(model, clean_input(torch.from_numpy(array), windows).numpy(),
                                                     target_device)) for factor, array in transformed.items()}
        results[name] = {kind: readout_responses(embedded["train"][kind], embedded["validation"][kind],
            {factor: values[kind] for factor, values in variants.items()}) for kind in embedded["train"]}
        print(f"Scale-response readouts: {name}", flush=True)
    summary = {"seed": seed, "split": "validation", "rows": len(raw), "dates": len(count),
               "definition": "Changes in clean-input forecasts under historical scale factors; no transformed labels or accuracy claims.",
               "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, summary)
    print(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, default=ROOT / "outputs" / "extended_full")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "extended_scale_sensitivity.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    evaluate(args.run_directory, args.output, args.device)
