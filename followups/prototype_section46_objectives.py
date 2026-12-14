"""Prototype test of the Section 4.6 task-aligned SSL directions (Gemini Review).

Runs completely inside `Final Project - Gemini Review/extra_experiments/` without
touching `Final Project/`. Uses the exact 100-epoch config (`masking_100.json`),
seed=578, batch_size=512, AdamW(lr=1e-3, wd=1e-4), and 39,008-param
TabularSSLModel architecture (plus a linear reconstruction head for masked
feature prediction).

Compares:
1. Equivariant VICReg (r, s): z[:, :31] receives VICReg invariance/var/cov under
   independent common scaling (s1, s2), while s = z[:, 31] receives the
   Section 4.6 equivariance loss 25 * E[(s(T_a X) - s(T_b X) - (log a - log b))^2].
2. Masked Prediction (MAE/SubTab-style): single masked view (0.2 clean / 0.4 hide5
   / 0.4 hide60) -> encoder h -> linear decoder predicting standardized clean
   features (MSE on all 11 features, weighted 1.0 on masked cols + 0.25 on visible)
   plus VICReg variance/covariance on z to keep matched projector regularization.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CODE = Path(__file__).resolve().parents[1]
REV = CODE / "outputs" / "followups"
REV.mkdir(parents=True, exist_ok=True)
OUT = REV
sys.path.insert(0, str(CODE))

from evaluate_supplemental import scores
from risk_ssl.augmentations import apply_common_scale, paired_views
from risk_ssl.configuration import load_config
from risk_ssl.diagnostics import describe_features
from risk_ssl.evaluation import _embed, _load_data, risk_metrics, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_indices, mask_schedule, mask_windows, masked_input, model_input_dim, standardize_tensor
from risk_ssl.models import TabularSSLModel
from risk_ssl.objectives import vicreg
from risk_ssl.training import _epoch_batches, _epoch_scale_schedule, seed_everything


def r2_mse(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((pred - truth) ** 2))
    var = float(np.var(truth))
    return 1.0 - mse / var, mse


def train_equivariant_vicreg(cfg, raw_tr, date_ids, names, rules, scaler, device):
    seed = cfg["seed"]
    seed_everything(seed)
    torch.set_num_threads(1)
    windows = mask_windows(cfg)
    bound = float(cfg["augmentation"]["scale_log_bound"])
    model = TabularSSLModel(input_dim=model_input_dim(names, cfg), **cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                            weight_decay=cfg["training"]["weight_decay"])
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    vcfg = cfg["objectives"]["vicreg"]
    n_dates = int(date_ids.max()) + 1

    t0 = time.monotonic()
    model.train()
    for epoch in range(epochs):
        gen = torch.Generator().manual_seed(seed + epoch)
        batches = _epoch_batches(torch.randperm(len(raw_tr), generator=gen), batch_size)
        s1_sched, s2_sched = _epoch_scale_schedule(seed, epoch, n_dates, bound)
        for idx in batches:
            x = raw_tr[idx].to(device)
            ls1 = s1_sched[date_ids[idx]]
            ls2 = s2_sched[date_ids[idx]]
            v1, v2, _ = paired_views(x, date_ids[idx], names, rules, scaler, "common_scale",
                                     log_scale_bound=bound, log_scale_pair=(ls1, ls2))
            v1, v2 = clean_input(v1, windows), clean_input(v2, windows)
            opt.zero_grad(set_to_none=True)
            z1, z2 = model(v1)["z"], model(v2)["z"]
            # Split z: 31 invariant dims via VICReg, 1 equivariant coordinate s = z[:, 31]
            v_loss, _ = vicreg(z1[:, :-1], z2[:, :-1], **vcfg)
            s1, s2 = z1[:, -1], z2[:, -1]
            eq_loss = F.mse_loss(s1 - s2, (ls1 - ls2).to(device=device, dtype=s1.dtype))
            # Match VICReg invariance weight (25.0)
            loss = v_loss + 25.0 * eq_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip_norm"])
            opt.step()
        if (epoch + 1) in {1, 25, 50, 75, 100}:
            print(f"  [equivariant_vicreg] epoch {epoch+1}/{epochs}, loss={float(loss.detach()):.4f} (eq={float(eq_loss.detach()):.5f})", flush=True)
    print(f"  [equivariant_vicreg] finished in {time.monotonic()-t0:.1f}s", flush=True)
    return model


def train_masked_prediction(cfg, raw_tr, names, scaler, device):
    seed = cfg["seed"]
    seed_everything(seed)
    torch.set_num_threads(1)
    windows = mask_windows(cfg)
    model = TabularSSLModel(input_dim=model_input_dim(names, cfg), **cfg["model"]).to(device)
    decoder = nn.Linear(cfg["model"]["embedding_dim"], len(names)).to(device)
    params = list(model.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["training"]["learning_rate"],
                            weight_decay=cfg["training"]["weight_decay"])
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    vcfg = cfg["objectives"]["vicreg"]
    m_idxs = mask_indices(names, windows)  # [5d_cols, 60d_cols]

    t0 = time.monotonic()
    model.train()
    decoder.train()
    for epoch in range(epochs):
        gen = torch.Generator().manual_seed(seed + epoch)
        batches = _epoch_batches(torch.randperm(len(raw_tr), generator=gen), batch_size)
        m_first, _ = mask_schedule(seed, epoch, len(raw_tr), cfg["augmentation"]["mask_clean_probability"])
        for idx in batches:
            std_x = standardize_tensor(raw_tr[idx].to(device), names, scaler)
            g = m_first[idx].to(device)
            xm = masked_input(std_x, g, names, windows)
            # Construct mask weight matrix: 1.0 on hidden cols, 0.25 on clean/anchor cols
            w = torch.full_like(std_x, 0.25)
            for grp_id, cols in enumerate(m_idxs, 1):
                rows = g == grp_id
                for c in cols:
                    w[rows, c] = 1.0
            opt.zero_grad(set_to_none=True)
            out = model(xm)
            pred_x = decoder(out["h"])
            recon_loss = ((pred_x - std_x).square() * w).mean()
            # Keep VICReg variance/covariance regularizer on projector z (without cross-view invariance)
            _, comps = vicreg(out["z"], out["z"].detach(),
                              invariance_weight=0.0,
                              variance_weight=vcfg["variance_weight"],
                              covariance_weight=vcfg["covariance_weight"],
                              variance_floor=vcfg["variance_floor"],
                              epsilon=vcfg["epsilon"])
            loss = 25.0 * recon_loss + vcfg["variance_weight"] * comps["variance"] + vcfg["covariance_weight"] * comps["covariance"]
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["training"]["gradient_clip_norm"])
            opt.step()
        if (epoch + 1) in {1, 25, 50, 75, 100}:
            print(f"  [masked_prediction] epoch {epoch+1}/{epochs}, loss={float(loss.detach()):.4f} (recon={float(recon_loss.detach()):.5f})", flush=True)
    print(f"  [masked_prediction] finished in {time.monotonic()-t0:.1f}s", flush=True)
    return model


def evaluate_model(name, mod, tables, arrays, clean, hide5, hide60, columns, metadata, scaler, cfg, device):
    alphas = cfg["evaluation"]["ridge_alphas"]
    y_t = {s: t["target_log_vol"].to_numpy(dtype=np.float64) for s, t in tables.items()}
    hist_t = {
        "common_log_vol_20": {s: t["common_log_vol_20"].to_numpy(dtype=np.float64) for s, t in tables.items()},
        "relative_log_vol_20": {s: t["relative_log_vol_20"].to_numpy(dtype=np.float64) for s, t in tables.items()},
        "q": {s: np.log(t["vol_5"].to_numpy(dtype=np.float64)) - np.log(t["vol_60"].to_numpy(dtype=np.float64))
              for s, t in tables.items()},
    }

    emb_c = {s: _embed(mod, clean[s], device) for s in tables}
    emb_5 = {s: _embed(mod, hide5[s], device) for s in tables}
    emb_60 = {s: _embed(mod, hide60[s], device) for s in tables}

    res = {"clean": {}, "masked_h": {}, "historical_h": {}, "scale_response": {}, "extra": {}}
    for rep in ("h", "z"):
        rd, ch = select_ridge(emb_c["train"][rep], y_t["train"], emb_c["validation"][rep], y_t["validation"], alphas)
        sc, _ = risk_metrics(tables["test"], rd.predict(emb_c["test"][rep]))
        res["clean"][rep] = {
            "abs": sc["absolute_log_mse"], "com": sc["common_log_mse"],
            "rel": sc["relative_log_mse"], "ic": sc["rank_ic"], "alpha": ch["selected_alpha"],
        }
        if rep == "h":
            m5, _ = scores(tables["test"], rd.predict(emb_5["test"]["h"]))
            m60, _ = scores(tables["test"], rd.predict(emb_60["test"]["h"]))
            res["masked_h"] = {
                "clean": sc["absolute_log_mse"],
                "hide5": m5["absolute_log_mse"],
                "hide60": m60["absolute_log_mse"],
                "mixture": 0.2 * sc["absolute_log_mse"] + 0.4 * m5["absolute_log_mse"] + 0.4 * m60["absolute_log_mse"],
            }

    for tname, tvals in hist_t.items():
        rd, _ = select_ridge(emb_c["train"]["h"], tvals["train"], emb_c["validation"]["h"], tvals["validation"], alphas)
        r2, _ = r2_mse(rd.predict(emb_c["test"]["h"]), tvals["test"])
        res["historical_h"][tname] = r2

    # Check equivariance of s = z[:, -1] if equivariant model, plus scale response of h/z
    raw_val = torch.from_numpy(tables["validation"][columns].to_numpy(dtype=np.float32))
    centers = torch.tensor([scaler["mean"][c] for c in columns], dtype=torch.float32)
    scales = torch.tensor([scaler["scale"][c] for c in columns], dtype=torch.float32)
    tr2 = apply_common_scale(raw_val, torch.full((len(raw_val),), math.log(2.0)), columns, metadata["feature_scaling_rules"])
    x2 = clean_input((tr2 - centers) / scales, mask_windows(cfg)).numpy()
    emb_2 = _embed(mod, x2, device)
    for rep in ("h", "z"):
        n0 = np.linalg.norm(emb_c["validation"][rep], axis=1)
        n2 = np.linalg.norm(emb_2[rep], axis=1)
        res["scale_response"][rep] = {"mean_norm_ratio_2x": float(np.mean(n2 / n0))}
    ds = emb_2["z"][:, -1] - emb_c["validation"]["z"][:, -1]
    res["extra"]["s_shift_mean_vs_log2"] = float(ds.mean())
    res["extra"]["s_shift_std"] = float(ds.std())
    # Test linear recovery of m- from s = z[:, -1] alone
    s_tr = emb_c["train"]["z"][:, -1:]
    s_va = emb_c["validation"]["z"][:, -1:]
    s_te = emb_c["test"]["z"][:, -1:]
    rd_s, _ = select_ridge(s_tr, hist_t["common_log_vol_20"]["train"], s_va, hist_t["common_log_vol_20"]["validation"], alphas)
    res["extra"]["s_alone_m_r2"] = r2_mse(rd_s.predict(s_te), hist_t["common_log_vol_20"]["test"])[0]
    res["extra"]["h_rank"] = describe_features(torch.from_numpy(emb_c["validation"]["h"][:1920]), seed=cfg["seed"])["effective_rank_cov"]
    res["extra"]["z_rank"] = describe_features(torch.from_numpy(emb_c["validation"]["z"][:1920]), seed=cfg["seed"])["effective_log_rank"] if False else describe_features(torch.from_numpy(emb_c["validation"]["z"][:1920]), seed=cfg["seed"])["effective_rank_cov"]
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_path = CODE / "configs" / "masking_100.json"
    cfg = load_config(cfg_path)
    tables, metadata, scaler, _ = _load_data(cfg_path, cfg, False)
    columns = metadata["feature_columns"]
    windows = mask_windows(cfg)
    arrays = {s: standardize(t, scaler) for s, t in tables.items()}
    clean = {s: clean_input(torch.from_numpy(a), windows).numpy() for s, a in arrays.items()}
    hide5 = {s: masked_input(torch.from_numpy(a), torch.ones(len(a), dtype=torch.long), columns, windows).numpy() for s, a in arrays.items()}
    hide60 = {s: masked_input(torch.from_numpy(a), torch.full((len(a),), 2, dtype=torch.long), columns, windows).numpy() for s, a in arrays.items()}

    raw_tr = torch.from_numpy(tables["train"][columns].to_numpy(dtype=np.float32))
    import pandas as pd
    dates_tr, _ = pd.factorize(tables["train"]["date"], sort=True)
    date_ids = torch.from_numpy(dates_tr)
    device = torch.device("cpu")

    print("Training Section 4.5 Prototype 1: Equivariant VICReg (r, s)...", flush=True)
    m_eq = train_equivariant_vicreg(cfg, raw_tr, date_ids, columns, metadata["feature_scaling_rules"], scaler, device)
    print("Training Section 4.5 Prototype 2: Masked Feature Prediction...", flush=True)
    m_mp = train_masked_prediction(cfg, raw_tr, columns, scaler, device)

    res = {
        "equivariant_vicreg_rs": evaluate_model("equivariant_vicreg", m_eq, tables, arrays, clean, hide5, hide60, columns, metadata, scaler, cfg, device),
        "masked_prediction_ssl": evaluate_model("masked_prediction", m_mp, tables, arrays, clean, hide5, hide60, columns, metadata, scaler, cfg, device),
    }
    (OUT / "section46_prototypes.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
