"""Check polar equivariance precision in h/z and uniform-in-time label scarcity."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
EXT = CODE / "outputs" / "extended_full"
REV = CODE / "outputs" / "followups"
REV.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))

from risk_ssl.augmentations import apply_common_scale
from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _embed, _load_data, _load_encoder, risk_metrics, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows, model_input_dim
from risk_ssl.models import TabularSSLModel
from risk_ssl.training import seed_everything


def polar_features(arr: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.hstack([np.log(np.maximum(norm, 1e-12)), arr / np.maximum(norm, 1e-12)])


def main() -> None:
    torch.set_num_threads(1)
    cfg_path = EXT / "config.json"
    cfg = load_config(cfg_path)
    seed_everything(cfg["seed"])
    tables, metadata, scaler, data_hash = _load_data(cfg_path, cfg, False)
    columns = metadata["feature_columns"]
    windows = mask_windows(cfg)
    arrays = {s: standardize(t, scaler) for s, t in tables.items()}
    clean = {s: clean_input(torch.from_numpy(a), windows).numpy() for s, a in arrays.items()}
    y_targets = {s: t["target_log_vol"].to_numpy(dtype=np.float64) for s, t in tables.items()}
    alphas = cfg["evaluation"]["ridge_alphas"]
    device = torch.device("cpu")

    # 1. Exact log-norm shift and cosine change under a=0.5, 2.0 on ALL validation rows
    raw_val = torch.from_numpy(tables["validation"][columns].to_numpy(dtype=np.float32))
    centers = torch.tensor([scaler["mean"][c] for c in columns], dtype=torch.float32)
    scales = torch.tensor([scaler["scale"][c] for c in columns], dtype=torch.float32)
    val_scaled = {}
    for a in (0.5, 2.0):
        tr = apply_common_scale(raw_val, torch.full((len(raw_val),), math.log(a)), columns,
                                metadata["feature_scaling_rules"])
        st = ((tr - centers) / scales)
        val_scaled[a] = clean_input(st, windows).numpy()

    print("=== 1. EXACT POLAR EQUIVARIANCE UNDER a=0.5, 2.0 (ALL 29,580 VAL ROWS) ===")
    scale_equiv = {}
    for arm in ["infonce/reference", "infonce/common_scale", "vicreg/reference", "vicreg/common_scale"]:
        method, aug = arm.split("/")
        mod, _ = _load_encoder(EXT / "runs" / f"{method}_{aug}_seed{cfg['seed']}",
                               cfg, metadata, scaler, data_hash, device, False)
        base_emb = _embed(mod, clean["validation"], device)
        scale_equiv[arm] = {}
        for a in (0.5, 2.0):
            s_emb = _embed(mod, val_scaled[a], device)
            scale_equiv[arm][str(a)] = {}
            for rep in ("h", "z"):
                v0, v1 = base_emb[rep], s_emb[rep]
                n0 = np.linalg.norm(v0, axis=1)
                n1 = np.linalg.norm(v1, axis=1)
                dlog = np.log(n1) - np.log(n0)
                cos_sim = np.sum(v0 * v1, axis=1) / (n0 * n1)
                cos_chg = 1.0 - np.clip(cos_sim, -1.0, 1.0)
                scale_equiv[arm][str(a)][rep] = {
                    "target_log_a": math.log(a),
                    "mean_delta_log_norm": float(dlog.mean()),
                    "std_delta_log_norm": float(dlog.std()),
                    "mean_cosine_change": float(cos_chg.mean()),
                    "max_cosine_change": float(cos_chg.max()),
                }
        d2_h = scale_equiv[arm]["2.0"]["h"]
        d2_z = scale_equiv[arm]["2.0"]["z"]
        print(f"{arm:22s} (a=2, log2={math.log(2):.4f}) | "
              f"h: dlog={d2_h['mean_delta_log_norm']:.4f}±{d2_h['std_delta_log_norm']:.4f}, cos_chg={d2_h['mean_cosine_change']:.2e} | "
              f"z: dlog={d2_z['mean_delta_log_norm']:.4f}±{d2_z['std_delta_log_norm']:.4f}, cos_chg={d2_z['mean_cosine_change']:.2e}")

    # 2. Uniformly-sampled N_dates across 1990-2015 (mean over 5 seeds)
    models = {}
    seed_everything(cfg["seed"])
    models["Random encoder"] = TabularSSLModel(input_dim=model_input_dim(columns, cfg), **cfg["model"])
    for arm in ["infonce/reference", "infonce/common_scale", "vicreg/reference",
                "vicreg/common_scale", "infonce/independent_mask", "vicreg/independent_mask"]:
        method, aug = arm.split("/")
        mod, _ = _load_encoder(EXT / "runs" / f"{method}_{aug}_seed{cfg['seed']}",
                               cfg, metadata, scaler, data_hash, device, False)
        models[arm] = mod
    embeds = {name: {s: _embed(mod, clean[s], device)["h"] for s in tables} for name, mod in models.items()}

    train_dates = tables["train"]["date"].to_numpy()
    unique_dates = np.unique(train_dates)
    uniform_scarcity = {}
    print("\n=== 2. UNIFORM-IN-TIME LABEL SCARCITY (MEAN TEST MSE ACROSS 5 SUBSAMPLE SEEDS) ===")
    for n_dates in (30, 100, 300, 1000):
        uniform_scarcity[str(n_dates)] = {}
        per_model = {}
        for sd in range(5):
            rng = np.random.default_rng(1000 + sd)
            chosen = set(rng.choice(unique_dates, n_dates, replace=False))
            mask = np.isin(train_dates, list(chosen))
            for mname in ["Raw 11 features", "Random encoder", "infonce/reference", "infonce/common_scale",
                          "infonce/common_scale [polar h]", "vicreg/reference", "vicreg/common_scale",
                          "infonce/independent_mask", "vicreg/independent_mask"]:
                if mname == "Raw 11 features":
                    xtr, xva, xte = arrays["train"][mask], arrays["validation"], arrays["test"]
                elif mname == "infonce/common_scale [polar h]":
                    xtr = polar_features(embeds["infonce/common_scale"]["train"][mask])
                    xva = polar_features(embeds["infonce/common_scale"]["validation"])
                    xte = polar_features(embeds["infonce/common_scale"]["test"])
                else:
                    xtr = embeds[mname]["train"][mask]
                    xva = embeds[mname]["validation"]
                    xte = embeds[mname]["test"]
                rd, _ = select_ridge(xtr, y_targets["train"][mask], xva, y_targets["validation"], alphas)
                sc, _ = risk_metrics(tables["test"], rd.predict(xte))
                per_model.setdefault(mname, []).append(sc["absolute_log_mse"])
        row_items = []
        for mname, vals in per_model.items():
            uniform_scarcity[str(n_dates)][mname] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            short = mname.replace("infonce/", "NCE/").replace("vicreg/", "VIC/")
            row_items.append(f"{short}: {np.mean(vals):.4f}")
        print(f"N_dates={n_dates:4d}: " + " | ".join(row_items))

    (REV / "extra_theoretical_checks_results.json").write_text(
        json.dumps({"scale_equivariance": scale_equiv, "uniform_scarcity": uniform_scarcity}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
