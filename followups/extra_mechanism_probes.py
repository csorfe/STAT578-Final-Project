"""Independent Gemini-Review mechanism extensions (read-only on Final Project).

Tests four new diagnostic hypotheses on the frozen 100-epoch checkpoints:
1. Frozen encoder + mask-aware ridge readout (does shared_mask [h] retain
   missing-mask adaptability once the readout adapts to missingness flags, and
   how does Random encoder [h] + mask-aware ridge perform?)
2. First-layer weight norms across financial groups (5d, 20d-raw, 60d,
   common/rel 20d, mask flags) across all 8 models to inspect physical pruning.
3. Polar coordinates [log||h||, h/||h||] and [log||z||, z/||z||] across all 8
   models (not just infonce/common_scale) for both m- and future target y.
4. Label-scarcity downstream regime (subsampling 30, 100, 300, 1000, 6533
   training dates chronologically/uniformly) comparing Raw ridge, Anchor ridge,
   Random encoder [h], and SSL [h] (and polar [log||h||, h/||h||]).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
EXT = CODE / "outputs" / "extended_full"
REV = CODE / "outputs" / "followups"
REV.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))

from evaluate_supplemental import fit_views_ridge, scores
from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _embed, _load_data, _load_encoder, risk_metrics, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows, masked_input, model_input_dim
from risk_ssl.models import TabularSSLModel
from risk_ssl.training import seed_everything


ARMS = [
    "infonce/reference",
    "infonce/common_scale",
    "vicreg/reference",
    "vicreg/common_scale",
    "infonce/shared_mask",
    "infonce/independent_mask",
    "vicreg/shared_mask",
    "vicreg/independent_mask",
]


def polar_features(arr: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    log_norm = np.log(np.maximum(norm, 1e-12))
    unit = arr / np.maximum(norm, 1e-12)
    return np.hstack([log_norm, unit])


def r2_mse(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((pred - truth) ** 2))
    var = float(np.var(truth))
    return 1.0 - mse / var, mse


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
    hide5 = {
        s: masked_input(
            torch.from_numpy(a), torch.ones(len(a), dtype=torch.long), columns, windows
        ).numpy()
        for s, a in arrays.items()
    }
    hide60 = {
        s: masked_input(
            torch.from_numpy(a), torch.full((len(a),), 2, dtype=torch.long), columns, windows
        ).numpy()
        for s, a in arrays.items()
    }
    y_targets = {s: t["target_log_vol"].to_numpy(dtype=np.float64) for s, t in tables.items()}
    m_targets = {s: t["common_log_vol_20"].to_numpy(dtype=np.float64) for s, t in tables.items()}
    d_targets = {s: t["relative_log_vol_20"].to_numpy(dtype=np.float64) for s, t in tables.items()}
    q_targets = {
        s: np.log(t["vol_5"].to_numpy(dtype=np.float64)) - np.log(t["vol_60"].to_numpy(dtype=np.float64))
        for s, t in tables.items()
    }
    alphas = cfg["evaluation"]["ridge_alphas"]
    device = torch.device("cpu")

    models: dict[str, TabularSSLModel] = {}
    seed_everything(cfg["seed"])
    models["Random encoder"] = TabularSSLModel(
        input_dim=model_input_dim(columns, cfg), **cfg["model"]
    )
    for arm in ARMS:
        method, aug = arm.split("/")
        run_dir = EXT / "runs" / f"{method}_{aug}_seed{cfg['seed']}"
        mod, _ = _load_encoder(run_dir, cfg, metadata, scaler, data_hash, device, False)
        models[arm] = mod

    results: dict = {}

    # 1. Input-layer weight RMS by feature group
    groups = {
        "5d (mean,vol,abs)": [columns.index(f"{k}_5") for k in ("mean_return", "vol", "mean_abs_return")],
        "20d_raw (mean,vol,abs)": [columns.index(f"{k}_20") for k in ("mean_return", "vol", "mean_abs_return")],
        "60d (mean,vol,abs)": [columns.index(f"{k}_60") for k in ("mean_return", "vol", "mean_abs_return")],
        "20d_log (m-,d-)": [columns.index("common_log_vol_20"), columns.index("relative_log_vol_20")],
        "mask_flags (5d,60d)": [11, 12],
    }
    weight_rms = {}
    for name, mod in models.items():
        w = mod.encoder[0].weight.detach().numpy()  # (128, 13)
        weight_rms[name] = {
            gname: float(np.sqrt(np.mean(w[:, idxs] ** 2)))
            for gname, idxs in groups.items()
        }
    results["first_layer_weight_rms"] = weight_rms

    # 2. Frozen encoder + mask-aware ridge (comparing clean-only vs mask-aware readout)
    mask_aware_frozen = {}
    mask_arms = ["Random encoder", "infonce/shared_mask", "infonce/independent_mask",
                 "vicreg/shared_mask", "vicreg/independent_mask"]
    for name in mask_arms:
        mod = models[name]
        emb_clean = {s: _embed(mod, clean[s], device)["h"] for s in tables}
        emb_h5 = {s: _embed(mod, hide5[s], device)["h"] for s in tables}
        emb_h60 = {s: _embed(mod, hide60[s], device)["h"] for s in tables}

        # Clean-fitted ridge (baseline)
        r_clean, ch_clean = select_ridge(
            emb_clean["train"], y_targets["train"],
            emb_clean["validation"], y_targets["validation"], alphas
        )
        # Mask-aware ridge on frozen h (0.2, 0.4, 0.4)
        pred_fn, ch_mix = fit_views_ridge(
            [emb_clean["train"], emb_h5["train"], emb_h60["train"]],
            y_targets["train"],
            [emb_clean["validation"], emb_h5["validation"], emb_h60["validation"]],
            y_targets["validation"],
        )
        clean_res = {
            cond: scores(tables["test"], r_clean.predict(arr["test"]))[0]["absolute_log_mse"]
            for cond, arr in [("clean", emb_clean), ("hide5", emb_h5), ("hide60", emb_h60)]
        }
        clean_res["mixture"] = 0.2 * clean_res["clean"] + 0.4 * clean_res["hide5"] + 0.4 * clean_res["hide60"]
        mix_res = {
            cond: scores(tables["test"], pred_fn(arr["test"]))[0]["absolute_log_mse"]
            for cond, arr in [("clean", emb_clean), ("hide5", emb_h5), ("hide60", emb_h60)]
        }
        mix_res["mixture"] = 0.2 * mix_res["clean"] + 0.4 * mix_res["hide5"] + 0.4 * mix_res["hide60"]

        # Also test mask-aware ridge for q recovery across clean/hide5/hide60
        q_fn, _ = fit_views_ridge(
            [emb_clean["train"], emb_h5["train"], emb_h60["train"]],
            q_targets["train"],
            [emb_clean["validation"], emb_h5["validation"], emb_h60["validation"]],
            q_targets["validation"],
        )
        q_clean_r2 = r2_mse(q_fn(emb_clean["test"]), q_targets["test"])[0]
        q_mix_r2 = 0.2 * r2_mse(q_fn(emb_clean["test"]), q_targets["test"])[0] + \
                   0.4 * r2_mse(q_fn(emb_h5["test"]), q_targets["test"])[0] + \
                   0.4 * r2_mse(q_fn(emb_h60["test"]), q_targets["test"])[0]

        mask_aware_frozen[name] = {
            "clean_fitted_ridge": {**clean_res, "alpha": ch_clean["selected_alpha"]},
            "mask_aware_fitted_ridge": {
                **mix_res, "alpha": ch_mix["selected_alpha"],
                "q_clean_r2": q_clean_r2, "q_mixture_r2": q_mix_r2,
            },
        }
    results["mask_aware_frozen_readout"] = mask_aware_frozen

    # 3. Polar coordinates [log||rep||, rep/||rep||] across ALL models (h and z)
    polar_all = {}
    clean_embeds_all: dict[str, dict] = {}
    for name, mod in models.items():
        emb = {s: _embed(mod, clean[s], device) for s in tables}
        clean_embeds_all[name] = emb
        polar_all[name] = {}
        for rep in ("h", "z"):
            cart_y, _ = select_ridge(emb["train"][rep], y_targets["train"],
                                     emb["validation"][rep], y_targets["validation"], alphas)
            pol_tr = polar_features(emb["train"][rep])
            pol_va = polar_features(emb["validation"][rep])
            pol_te = polar_features(emb["test"][rep])
            pol_y, pol_ch = select_ridge(pol_tr, y_targets["train"], pol_va, y_targets["validation"], alphas)
            pol_m, _ = select_ridge(pol_tr, m_targets["train"], pol_va, m_targets["validation"], alphas)
            pol_d, _ = select_ridge(pol_tr, d_targets["train"], pol_va, d_targets["validation"], alphas)
            pol_q, _ = select_ridge(pol_tr, q_targets["train"], pol_va, q_targets["validation"], alphas)

            cart_sc, _ = risk_metrics(tables["test"], cart_y.predict(emb["test"][rep]))
            pol_sc, _ = risk_metrics(tables["test"], pol_y.predict(pol_te))
            polar_all[name][rep] = {
                "cartesian_y_test_mse": cart_sc["absolute_log_mse"],
                "polar_y_test_mse": pol_sc["absolute_log_mse"],
                "polar_y_common_mse": pol_sc["common_log_mse"],
                "polar_y_relative_mse": pol_sc["relative_log_mse"],
                "polar_y_rank_ic": pol_sc["rank_ic"],
                "polar_y_alpha": pol_ch["selected_alpha"],
                "polar_m_r2": r2_mse(pol_m.predict(pol_te), m_targets["test"])[0],
                "polar_d_r2": r2_mse(pol_d.predict(pol_te), d_targets["test"])[0],
                "polar_q_r2": r2_mse(pol_q.predict(pol_te), q_targets["test"])[0],
            }
    results["polar_coordinates_all_models"] = polar_all

    # 4. Label scarcity curve (subsampling recent N training dates right before validation)
    # Using the most recent N_dates of train simulates recent-regime labeled data scarcity
    # while SSL was pretrained on all 6,533 unlabeled training dates.
    train_dates = tables["train"]["date"].to_numpy()
    unique_dates = np.unique(train_dates)
    scarcity_dates = [30, 100, 300, 1000, len(unique_dates)]
    scarcity_models = ["Raw 11 features", "Random encoder", "infonce/reference", "infonce/common_scale",
                       "vicreg/reference", "vicreg/common_scale", "infonce/independent_mask", "vicreg/independent_mask"]
    scarcity_results = {}
    for n_dates in scarcity_dates:
        kept_dates = set(unique_dates[-n_dates:])
        mask = np.isin(train_dates, list(kept_dates))
        scarcity_results[str(n_dates)] = {}
        for mname in scarcity_models:
            if mname == "Raw 11 features":
                xtr, xva, xte = arrays["train"][mask], arrays["validation"], arrays["test"]
            else:
                xtr = clean_embeds_all[mname]["train"]["h"][mask]
                xva = clean_embeds_all[mname]["validation"]["h"]
                xte = clean_embeds_all[mname]["test"]["h"]
            rd, ch = select_ridge(xtr, y_targets["train"][mask], xva, y_targets["validation"], alphas)
            sc, _ = risk_metrics(tables["test"], rd.predict(xte))
            scarcity_results[str(n_dates)][mname] = {
                "test_abs_mse": sc["absolute_log_mse"],
                "test_common_mse": sc["common_log_mse"],
                "test_rel_mse": sc["relative_log_mse"],
                "alpha": ch["selected_alpha"],
            }
            if mname == "infonce/common_scale":
                ptr = polar_features(xtr)
                pva = polar_features(xva)
                pte = polar_features(xte)
                prd, pch = select_ridge(ptr, y_targets["train"][mask], pva, y_targets["validation"], alphas)
                psc, _ = risk_metrics(tables["test"], prd.predict(pte))
                scarcity_results[str(n_dates)]["infonce/common_scale [polar h]"] = {
                    "test_abs_mse": psc["absolute_log_mse"],
                    "test_common_mse": psc["common_log_mse"],
                    "test_rel_mse": psc["relative_log_mse"],
                    "alpha": pch["selected_alpha"],
                }
    results["label_scarcity_recent_dates"] = scarcity_results

    out_path = REV / "extra_mechanism_probes_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("=== 1. FIRST-LAYER WEIGHT RMS BY FEATURE GROUP ===")
    for name, w in weight_rms.items():
        print(f"{name:26s} | 5d={w['5d (mean,vol,abs)']:.3f} | 20d={w['20d_raw (mean,vol,abs)']:.3f} | "
              f"60d={w['60d (mean,vol,abs)']:.3f} | 20log={w['20d_log (m-,d-)']:.3f} | flags={w['mask_flags (5d,60d)']:.3f}")

    print("\n=== 2. MASK-AWARE READOUT ON FROZEN ENCODERS (h) ===")
    for name, res in mask_aware_frozen.items():
        c = res["clean_fitted_ridge"]
        m = res["mask_aware_fitted_ridge"]
        print(f"{name:25s} | clean-fit: clean={c['clean']:.4f} h5={c['hide5']:.4f} h60={c['hide60']:.4f} mix={c['mixture']:.4f}")
        print(f"{'':25s} | mask-fit : clean={m['clean']:.4f} h5={m['hide5']:.4f} h60={m['hide60']:.4f} mix={m['mixture']:.4f} | q_mix_R2={m['q_mixture_r2']:.3f}")

    print("\n=== 3. POLAR COORDINATES [log||rep||, unit(rep)] (h & z) ===")
    for name in models:
        ph, pz = polar_all[name]["h"], polar_all[name]["z"]
        print(f"{name:25s} | h: {ph['cartesian_y_test_mse']:.4f} -> {ph['polar_y_test_mse']:.4f} (m- R2={ph['polar_m_r2']:.3f}) | "
              f"z: {pz['cartesian_y_test_mse']:.4f} -> {pz['polar_y_test_mse']:.4f} (m- R2={pz['polar_m_r2']:.3f})")

    print("\n=== 4. LABEL SCARCITY (RECENT N TRAINING DATES FOR RIDGE PROBE) ===")
    for n_dates in scarcity_dates:
        row_str = " | ".join(
            f"{k.replace('infonce/', 'NCE/').replace('vicreg/', 'VIC/')}: {v['test_abs_mse']:.4f}"
            for k, v in scarcity_results[str(n_dates)].items()
        )
        print(f"N_dates={n_dates:4d}: {row_str}")


if __name__ == "__main__":
    main()
