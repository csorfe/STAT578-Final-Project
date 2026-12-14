"""Deep audit diagnostics for Random encoder, Supervised MLP early stopping,
SSL validation vs test breakdown, historical retention, and bootstrap stability.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_CODE = Path(__file__).resolve().parents[1]
REVIEW_DIR = PROJECT_CODE / "outputs" / "followups"
sys.path.insert(0, str(PROJECT_CODE))

from evaluate_supplemental import MASK_WEIGHTS, SupervisedMLP
from risk_ssl.configuration import load_config
from risk_ssl.evaluation import _load_data, select_ridge
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows, masked_input
from risk_ssl.models import TabularSSLModel
from risk_ssl.training import seed_everything

SEED = 578


def main():
    cfg = load_config(PROJECT_CODE / "configs" / "masking_100.json")
    tables, meta, scaler, _ = _load_data(PROJECT_CODE / "configs" / "masking_100.json", cfg, False)
    cols = meta["feature_columns"]
    windows = mask_windows(cfg)
    raw_arrays = {s: standardize(tables[s], scaler) for s in ("train", "validation", "test")}
    views = {}
    for s, arr in raw_arrays.items():
        t = torch.from_numpy(arr)
        views[s] = [
            clean_input(t, windows).numpy(),
            masked_input(t, torch.full((len(arr),), 1, dtype=torch.long), cols, windows).numpy(),
            masked_input(t, torch.full((len(arr),), 2, dtype=torch.long), cols, windows).numpy(),
        ]
    labels = {s: tables[s]["target_log_vol"].to_numpy(dtype=np.float64) for s in ("train", "validation", "test")}

    # 1. Inspect Random encoder vs SSL vs Baselines from summary.json & baseline_summary.json
    eval_sum = json.loads((PROJECT_CODE / "outputs" / "extended_full" / "evaluation" / "summary.json").read_text())
    base_sum = json.loads((PROJECT_CODE / "outputs" / "extended_supplemental" / "baseline_summary.json").read_text())

    print("=== Validation vs Test Clean MSE & Components ===")
    key_models = [
        "Historical volatility (20d)",
        "Industry training mean",
        "Historical common scale only",
        "Raw-feature ridge",
        "Raw-feature boosted trees",
        "Random encoder [h]",
        "Random encoder [z]",
        "infonce/reference [h]",
        "infonce/common_scale [h]",
        "infonce/shared_mask [h]",
        "infonce/independent_mask [h]",
        "vicreg/reference [h]",
        "vicreg/common_scale [h]",
        "vicreg/shared_mask [h]",
        "vicreg/independent_mask [h]",
    ]
    for m in key_models:
        v = eval_sum["metrics"][m]["validation"]
        t = eval_sum["metrics"][m]["test"]
        sel = eval_sum["validation_selections"].get(m, {}).get("selected_alpha", "-")
        print(
            f"{m:32s} | alpha={str(sel):5s} | val: abs={v['absolute_log_mse']:.4f} (com={v['common_log_mse']:.4f}, rel={v['relative_log_mse']:.4f}, ic={v['rank_ic'] or 0:.3f}) | "
            f"test: abs={t['absolute_log_mse']:.4f} (com={t['common_log_mse']:.4f}, rel={t['relative_log_mse']:.4f}, ic={t['rank_ic'] or 0:.3f})"
        )

    # 2. Check Random encoder effective degrees of freedom and variance/bias on train/val/test
    seed_everything(SEED)
    rm = TabularSSLModel(input_dim=13, **cfg["model"])
    rm.eval()
    with torch.no_grad():
        h_tr = rm(torch.from_numpy(views["train"][0]))["h"].numpy()
        h_va = rm(torch.from_numpy(views["validation"][0]))["h"].numpy()
        h_te = rm(torch.from_numpy(views["test"][0]))["h"].numpy()
    mu, sd = h_tr.mean(axis=0), np.where(h_tr.std(axis=0) > 0, h_tr.std(axis=0), 1.0)
    hs_tr = (h_tr - mu) / sd
    svals = np.linalg.svd(hs_tr, compute_uv=False)
    for alpha in (0.01, 1.0, 100.0):
        edf = float(np.sum((svals ** 2) / (svals ** 2 + alpha)))
        print(f"Random encoder [h] alpha={alpha:6.2f}: effective_dof = {edf:.2f} / 64")
    # Compare with infonce/reference [h] and vicreg/shared_mask [h]
    for run_name in ("infonce_reference_seed578", "infonce_independent_mask_seed578", "vicreg_shared_mask_seed578"):
        ckpt = torch.load(PROJECT_CODE / "outputs" / "extended_full" / "runs" / run_name / "last.pt", map_location="cpu", weights_only=True)
        m_ssl = TabularSSLModel(input_dim=13, **cfg["model"])
        m_ssl.load_state_dict(ckpt["model_state_dict"])
        m_ssl.eval()
        with torch.no_grad():
            ht = m_ssl(torch.from_numpy(views["train"][0]))["h"].numpy()
            hv = m_ssl(torch.from_numpy(views["validation"][0]))["h"].numpy()
            he = m_ssl(torch.from_numpy(views["test"][0]))["h"].numpy()
        ro, ch = select_ridge(ht, labels["train"], hv, labels["validation"], (0.01, 1.0, 100.0))
        mu_s, sd_s = ht.mean(axis=0), np.where(ht.std(axis=0) > 0, ht.std(axis=0), 1.0)
        sv = np.linalg.svd((ht - mu_s) / sd_s, compute_uv=False)
        edf = float(np.sum((sv ** 2) / (sv ** 2 + ch["selected_alpha"])))
        tr_mse = float(np.mean((ro.predict(ht) - labels["train"]) ** 2))
        print(f"{run_name:32s} | alpha={ch['selected_alpha']:5.2f} | edf={edf:.2f} | train_mse={tr_mse:.5f} | val_mse={eval_sum['metrics'][run_name.replace('_seed578','').replace('_','/',1)+' [h]']['validation']['absolute_log_mse'] if False else ch['validation_candidates']}")

    # 3. Exact SupervisedMLP epoch-by-epoch (1..100) for both clean and mask-aware
    for mixture in (False, True):
        seed_everything(SEED)
        settings = cfg["training"]
        model = SupervisedMLP(13, cfg["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        mean_y, scale_y = float(labels["train"].mean()), float(labels["train"].std())
        yt = torch.from_numpy(((labels["train"] - mean_y) / scale_y).astype(np.float32))
        tensors = [torch.from_numpy(a) for a in views["train"]]
        gen = torch.Generator().manual_seed(SEED)
        n = len(yt)
        best_any = None
        best_10s = None
        curves = []
        for ep in range(1, 25):  # inspect first 24 epochs in detail
            model.train()
            perm = torch.randperm(n, generator=gen)
            for ids in perm.split(settings["batch_size"]):
                if mixture:
                    u = torch.rand(len(ids), generator=gen)
                    g = torch.where(u < MASK_WEIGHTS[0], 0, torch.where(u < sum(MASK_WEIGHTS[:2]), 1, 2))
                    xb = tensors[0][ids].clone()
                    for grp in (1, 2):
                        rows = g == grp
                        xb[rows] = tensors[grp][ids[rows]]
                else:
                    xb = tensors[0][ids]
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(xb), yt[ids])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"])
                opt.step()
            model.eval()
            with torch.no_grad():
                val_losses = [float(np.mean((model(torch.from_numpy(x)).numpy().astype(np.float64) * scale_y + mean_y - labels["validation"]) ** 2)) for x in views["validation"]]
                test_losses = [float(np.mean((model(torch.from_numpy(x)).numpy().astype(np.float64) * scale_y + mean_y - labels["test"]) ** 2)) for x in views["test"]]
            v_sel = float(np.dot(MASK_WEIGHTS, val_losses) if mixture else val_losses[0])
            t_sel = float(np.dot(MASK_WEIGHTS, test_losses) if mixture else test_losses[0])
            curves.append((ep, v_sel, t_sel, val_losses, test_losses))
            if best_any is None or v_sel < best_any[0]:
                best_any = (v_sel, ep, test_losses)
            if ep in (10, 20) and (best_10s is None or v_sel < best_10s[0]):
                best_10s = (v_sel, ep, test_losses)
        print(f"\nSupervised MLP (mask_mixture={mixture}) epochs 1..15:")
        for ep, vs, ts, vl, tl in curves[:15]:
            print(f"  ep={ep:2d}: val_sel={vs:.5f} (clean={vl[0]:.5f}, h5={vl[1]:.5f}, h60={vl[2]:.5f}) | test_sel={ts:.5f} (clean={tl[0]:.5f}, h5={tl[1]:.5f}, h60={tl[2]:.5f})")
        print(f"  Best ep in 1..24: ep={best_any[1]}, val_sel={best_any[0]:.5f}, test_clean/h5/h60={[round(x,5) for x in best_any[2]]}")
        print(f"  Best ep in {{10,20}}: ep={best_10s[1]}, val_sel={best_10s[0]:.5f}, test_clean/h5/h60={[round(x,5) for x in best_10s[2]]}")

    # 4. Check Random encoder across 10 seeds (mean and SD) and with 11 vs 13 inputs
    r_13_vals, r_13_tests, r_11_tests = [], [], []
    for sd_i in range(570, 580):
        seed_everything(sd_i)
        m13 = TabularSSLModel(input_dim=13, **cfg["model"])
        m13.eval()
        with torch.no_grad():
            ht = m13(torch.from_numpy(views["train"][0]))["h"].numpy()
            hv = m13(torch.from_numpy(views["validation"][0]))["h"].numpy()
            he = m13(torch.from_numpy(views["test"][0]))["h"].numpy()
        ro, _ = select_ridge(ht, labels["train"], hv, labels["validation"], (0.01, 1.0, 100.0))
        r_13_vals.append(float(np.mean((ro.predict(hv) - labels["validation"]) ** 2)))
        r_13_tests.append(float(np.mean((ro.predict(he) - labels["test"]) ** 2)))

        seed_everything(sd_i)
        m11 = TabularSSLModel(input_dim=11, **cfg["model"])
        m11.eval()
        with torch.no_grad():
            ht11 = m11(torch.from_numpy(raw_arrays["train"]))["h"].numpy()
            hv11 = m11(torch.from_numpy(raw_arrays["validation"]))["h"].numpy()
            he11 = m11(torch.from_numpy(raw_arrays["test"]))["h"].numpy()
        ro11, _ = select_ridge(ht11, labels["train"], hv11, labels["validation"], (0.01, 1.0, 100.0))
        r_11_tests.append(float(np.mean((ro11.predict(he11) - labels["test"]) ** 2)))
    print(f"\nRandom encoder 10 seeds (570..579):")
    print(f"  input_dim=13 val_mse:  mean={np.mean(r_13_vals):.5f}, std={np.std(r_13_vals):.5f}, min={np.min(r_13_vals):.5f}, max={np.max(r_13_vals):.5f}")
    print(f"  input_dim=13 test_mse: mean={np.mean(r_13_tests):.5f}, std={np.std(r_13_tests):.5f}, min={np.min(r_13_tests):.5f}, max={np.max(r_13_tests):.5f}")
    print(f"  input_dim=11 test_mse: mean={np.mean(r_11_tests):.5f}, std={np.std(r_11_tests):.5f}, min={np.min(r_11_tests):.5f}, max={np.max(r_11_tests):.5f}")


if __name__ == "__main__":
    main()
