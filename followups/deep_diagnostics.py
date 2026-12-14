"""Fast deep scientific diagnostics (read-only on Final Project checkpoints & data).

Tests:
1. Nonlinear 2-layer MLP probes (plus fast GBDT on masking q) on frozen h
   for q = log(sigma_5) - log(sigma_60) in masking runs + anchor features,
   and for common_log_vol_20 & future target_log_vol in independent-scale runs.
2. Why z_norm only gets R^2 = 0.118 on common_log_vol_20 despite 1.996x norm scaling:
   checks log(||z||), cross-sectional vs temporal variation of ||z||, and log||z|| + unit_dir.
3. Inspects [h + historical common scale] and random-encoder seed sensitivity (5 seeds).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "outputs"
EXT = OUT / "extended_full"
sys.path.insert(0, str(CODE))

from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _embed, _load_data, _load_encoder, risk_metrics, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows, model_input_dim
from risk_ssl.models import TabularSSLModel
from risk_ssl.training import seed_everything


def r2_score(pred, y):
    mse = float(np.mean((pred - y) ** 2))
    var = float(np.var(y))
    return 1.0 - mse / var, mse


def fit_torch_mlp(train_x, train_y, val_x, val_y, test_x, test_y, seed=578, epochs=25):
    seed_everything(seed)
    sc = StandardScaler().fit(train_x)
    tx = torch.from_numpy(sc.transform(train_x).astype(np.float32))
    vx = torch.from_numpy(sc.transform(val_x).astype(np.float32))
    tex = torch.from_numpy(sc.transform(test_x).astype(np.float32))
    mu, sd = float(train_y.mean()), float(train_y.std())
    ty = torch.from_numpy(((train_y - mu) / sd).astype(np.float32))

    net = nn.Sequential(
        nn.Linear(train_x.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(tx), generator=gen)
        for idx in perm.split(4096):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(tx[idx]).squeeze(-1), ty[idx])
            loss.backward()
            opt.step()
        if ep in (5, 10, 15, 20, 25):
            net.eval()
            with torch.no_grad():
                pv = net(vx).squeeze(-1).numpy() * sd + mu
                vmse = float(np.mean((pv - val_y) ** 2))
            if vmse < best_val:
                best_val = vmse
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pt = net(tex).squeeze(-1).numpy() * sd + mu
    return r2_score(pt, test_y)


def fit_probes(train_x, train_y, val_x, val_y, test_x, test_y, with_tree=False, seed=578):
    ridge, _ = select_ridge(train_x, train_y, val_x, val_y, (0.01, 1.0, 100.0))
    ridge_r2, ridge_mse = r2_score(ridge.predict(test_x), test_y)
    mlp_r2, mlp_mse = fit_torch_mlp(train_x, train_y, val_x, val_y, test_x, test_y, seed=seed, epochs=25)
    out = {
        "ridge_r2": round(ridge_r2, 4), "ridge_mse": round(ridge_mse, 4),
        "mlp_r2": round(mlp_r2, 4), "mlp_mse": round(mlp_mse, 4),
    }
    if with_tree:
        m = HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=50, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=False, random_state=seed
        )
        m.fit(train_x, train_y)
        tr2, tmse = r2_score(m.predict(test_x), test_y)
        out["tree_r2"] = round(tr2, 4)
        out["tree_mse"] = round(tmse, 4)
    return out


def main():
    torch.set_num_threads(1)
    cfg_path = EXT / "config.json"
    cfg = load_config(cfg_path)
    seed_everything(cfg["seed"])
    tables, metadata, scaler, data_hash = _load_data(cfg_path, cfg, False)
    columns = metadata["feature_columns"]
    windows = mask_windows(cfg)
    arrays = {s: standardize(t, scaler) for s, t in tables.items()}
    clean = {s: clean_input(torch.from_numpy(a), windows).numpy() for s, a in arrays.items()}

    q_targets = {s: np.log(t["vol_5"].to_numpy()) - np.log(t["vol_60"].to_numpy()) for s, t in tables.items()}
    m_targets = {s: t["common_log_vol_20"].to_numpy() for s, t in tables.items()}
    y_targets = {s: t["target_log_vol"].to_numpy() for s, t in tables.items()}

    anchor_cols = ["mean_return_20", "vol_20", "mean_abs_return_20", "common_log_vol_20", "relative_log_vol_20"]
    anchor_idx = [columns.index(c) for c in anchor_cols]

    print("=== 1. NONLINEAR PROBES FOR HORIZON CONTRAST q = log(sigma_5) - log(sigma_60) ===", flush=True)
    print("5 Anchor features -> q:", fit_probes(
        arrays["train"][:, anchor_idx], q_targets["train"],
        arrays["validation"][:, anchor_idx], q_targets["validation"],
        arrays["test"][:, anchor_idx], q_targets["test"], with_tree=True
    ), flush=True)
    print("Raw 11 features   -> q:", fit_probes(
        arrays["train"], q_targets["train"],
        arrays["validation"], q_targets["validation"],
        arrays["test"], q_targets["test"], with_tree=True
    ), flush=True)

    for arm in ["infonce_shared_mask_seed578", "infonce_independent_mask_seed578",
                "vicreg_shared_mask_seed578", "vicreg_independent_mask_seed578"]:
        model, _ = _load_encoder(EXT / "runs" / arm, cfg, metadata, scaler, data_hash, torch.device("cpu"), False)
        emb = {s: _embed(model, clean[s], torch.device("cpu")) for s in tables}
        rq = fit_probes(
            emb["train"]["h"], q_targets["train"],
            emb["validation"]["h"], q_targets["validation"],
            emb["test"]["h"], q_targets["test"], with_tree=False
        )
        print(f"{arm:35s} [h] -> q: {rq}", flush=True)

    print("\n=== 2. INDEPENDENT AMPLITUDE RUNS: NONLINEAR PROBES & NORM / LOG-NORM DIAGNOSTICS ===", flush=True)
    for arm in ["infonce_common_scale_seed578", "vicreg_common_scale_seed578"]:
        model, _ = _load_encoder(EXT / "runs" / arm, cfg, metadata, scaler, data_hash, torch.device("cpu"), False)
        emb = {s: _embed(model, clean[s], torch.device("cpu")) for s in tables}
        for rep in ("h", "z"):
            rm = fit_probes(
                emb["train"][rep], m_targets["train"],
                emb["validation"][rep], m_targets["validation"],
                emb["test"][rep], m_targets["test"], with_tree=False
            )
            ry = fit_probes(
                emb["train"][rep], y_targets["train"],
                emb["validation"][rep], y_targets["validation"],
                emb["test"][rep], y_targets["test"], with_tree=False
            )
            print(f"{arm:32s} [{rep}] -> m-: R2(ridge={rm['ridge_r2']:.3f}, mlp={rm['mlp_r2']:.3f}) | y_fut: MSE(ridge={ry['ridge_mse']:.4f}, mlp={ry['mlp_mse']:.4f})", flush=True)

        if "infonce_common_scale" in arm:
            for rep in ("h", "z"):
                zn_tr = np.linalg.norm(emb["train"][rep], axis=1, keepdims=True)
                zn_va = np.linalg.norm(emb["validation"][rep], axis=1, keepdims=True)
                zn_te = np.linalg.norm(emb["test"][rep], axis=1, keepdims=True)
                lzn_tr = np.log(np.maximum(zn_tr, 1e-12))
                lzn_va = np.log(np.maximum(zn_va, 1e-12))
                lzn_te = np.log(np.maximum(zn_te, 1e-12))

                r_raw, _ = select_ridge(zn_tr, m_targets["train"], zn_va, m_targets["validation"], (0.01, 1.0, 100.0))
                r_log, _ = select_ridge(lzn_tr, m_targets["train"], lzn_va, m_targets["validation"], (0.01, 1.0, 100.0))
                r_raw_r2, _ = r2_score(r_raw.predict(zn_te), m_targets["test"])
                r_log_r2, _ = r2_score(r_log.predict(lzn_te), m_targets["test"])

                test_df = tables["test"][["date", "industry", "common_log_vol_20", "relative_log_vol_20"]].copy()
                test_df["norm"] = zn_te.ravel()
                test_df["log_norm"] = lzn_te.ravel()
                date_means = test_df.groupby("date")["log_norm"].mean()
                within_var = float((test_df["log_norm"] - test_df.groupby("date")["log_norm"].transform("mean")).var())
                between_var = float(date_means.var())
                corr_date_m = float(np.corrcoef(date_means.to_numpy(), test_df.groupby("date")["common_log_vol_20"].mean().to_numpy())[0, 1])
                corr_within_d = float(np.corrcoef(
                    (test_df["log_norm"] - test_df.groupby("date")["log_norm"].transform("mean")).to_numpy(),
                    test_df["relative_log_vol_20"].to_numpy()
                )[0, 1])

                fy_log, _ = select_ridge(lzn_tr, y_targets["train"], lzn_va, y_targets["validation"], (0.01, 1.0, 100.0))
                _, fy_log_mse = r2_score(fy_log.predict(lzn_te), y_targets["test"])

                n_tr = emb["train"][rep] / np.maximum(zn_tr, 1e-12)
                n_va = emb["validation"][rep] / np.maximum(zn_va, 1e-12)
                n_te = emb["test"][rep] / np.maximum(zn_te, 1e-12)
                comb_tr = np.hstack([lzn_tr, n_tr])
                comb_va = np.hstack([lzn_va, n_va])
                comb_te = np.hstack([lzn_te, n_te])
                fy_comb, _ = select_ridge(comb_tr, y_targets["train"], comb_va, y_targets["validation"], (0.01, 1.0, 100.0))
                _, fy_comb_mse = r2_score(fy_comb.predict(comb_te), y_targets["test"])
                fm_comb, _ = select_ridge(comb_tr, m_targets["train"], comb_va, m_targets["validation"], (0.01, 1.0, 100.0))
                fm_comb_r2, _ = r2_score(fm_comb.predict(comb_te), m_targets["test"])

                print(f"  [NORM ANALYSIS {arm} {rep}]:", flush=True)
                print(f"    ||rep|| -> m- test R2: {r_raw_r2:.4f} | log(||rep||) -> m- test R2: {r_log_r2:.4f}", flush=True)
                print(f"    log(||rep||) -> y_fut test MSE: {fy_log_mse:.4f} | [log||rep|| + unit_dir] -> m- R2: {fm_comb_r2:.4f}, y_fut MSE: {fy_comb_mse:.4f}", flush=True)
                print(f"    log(||rep||) variance: between-date={between_var:.4f}, within-date={within_var:.4f}", flush=True)
                print(f"    corr(date_mean log_norm, m-)={corr_date_m:.4f}, corr(within_date log_norm, d-)={corr_within_d:.4f}", flush=True)

    print("\n=== 3. [h + historical common scale] & RANDOM ENCODER ACROSS 5 SEEDS ===", flush=True)
    summary = json.loads((EXT / "evaluation" / "summary.json").read_text())
    for k in sorted(summary["metrics"]):
        if "[h + historical common scale]" in k or "Random encoder" in k:
            t = summary["metrics"][k]["test"]
            print(f"  {k:48s}: abs={t['absolute_log_mse']:.4f}, com={t['common_log_mse']:.4f}, rel={t['relative_log_mse']:.4f}, ic={t['rank_ic']:.3f}", flush=True)

    print("\n  Random encoder (13 inputs) across 5 seeds:", flush=True)
    for s in [578, 579, 580, 581, 582]:
        seed_everything(s)
        rmod = TabularSSLModel(input_dim=model_input_dim(columns, cfg), **cfg["model"])
        emb = {sp: _embed(rmod, clean[sp], torch.device("cpu")) for sp in tables}
        rd, ch = select_ridge(emb["train"]["h"], y_targets["train"], emb["validation"]["h"], y_targets["validation"], (0.01, 1.0, 100.0))
        sc, _ = risk_metrics(tables["test"], rd.predict(emb["test"]["h"]))
        print(f"    seed={s}: alpha={ch['selected_alpha']}, val_mse={min(c['validation_log_mse'] for c in ch['validation_candidates']):.4f}, test_abs={sc['absolute_log_mse']:.4f}, com={sc['common_log_mse']:.4f}, rel={sc['relative_log_mse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
