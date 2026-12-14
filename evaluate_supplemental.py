"""Independent, report-ready supervised/financial baselines and SSL stress tests.

Run `python evaluate_supplemental.py --phase baselines` while SSL trains, then
`python evaluate_supplemental.py --phase ssl` when the extended suite is complete.
This does not alter checkpointed SSL training or the existing evaluation.
All model/regularization selection uses training and validation only.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from torch import nn

from risk_ssl.configuration import load_config
from risk_ssl.data import ARCHIVE_NAME, read_french_returns
from risk_ssl.evaluation import (
    _embed, _load_data, _load_encoder, paired_date_block_interval, risk_metrics, select_ridge,
)
from risk_ssl.features import standardize
from risk_ssl.masking import clean_input, mask_windows, masked_input
from risk_ssl.models import TabularSSLModel
from risk_ssl.provenance import atomic_json, canonical_hash
from risk_ssl.training import seed_everything

ROOT = Path(__file__).resolve().parent
SPLITS = ("validation", "test")
CONDITIONS = ("clean", "hide5", "hide60")
MASK_WEIGHTS = (0.2, 0.4, 0.4)
LOSS_NAMES = ("absolute_log_mse", "common_log_mse", "relative_log_mse")
RIDGE_ALPHAS = (0.01, 1.0, 100.0)


def scores(table, prediction):
    """Vectorized equivalent of risk_metrics, with a validated date-major panel."""
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    if len(prediction) != len(table) or not np.isfinite(prediction).all():
        raise ValueError("Prediction dimension or finiteness mismatch.")
    if table["industry"].nunique() != 30 or table.groupby("date", sort=False).size().ne(30).any():
        raise ValueError("Expected complete thirty-industry date cross-sections.")
    dates = table["date"].to_numpy().reshape(-1, 30)
    membership = table["industry"].to_numpy().reshape(-1, 30)
    if not (dates == dates[:, :1]).all() or not (membership == membership[:1]).all():
        raise ValueError("Expected the same industry ordering within each date.")
    truth = table["target_log_vol"].to_numpy(dtype=np.float64).reshape(-1, 30)
    prediction = prediction.reshape(-1, 30)
    error = prediction - truth
    common_error = error.mean(axis=1)
    absolute_mse = np.mean(error**2, axis=1)
    common_mse = common_error**2
    relative_mse = np.mean((error - common_error[:, None])**2, axis=1)
    yr, pr = rankdata(truth, axis=1), rankdata(prediction, axis=1)
    yr -= yr.mean(axis=1, keepdims=True)
    pr -= pr.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(yr**2, axis=1) * np.sum(pr**2, axis=1))
    ic = np.divide(np.sum(yr * pr, axis=1), den, out=np.full_like(den, np.nan), where=den > 0)
    max_decomposition_error = float(np.max(np.abs(absolute_mse - common_mse - relative_mse)))
    if max_decomposition_error > 1e-10:
        raise AssertionError("The date-level MSE decomposition failed.")
    per_date = pd.DataFrame({"date": dates[:, 0], "absolute_log_mse": absolute_mse,
                             "common_log_mse": common_mse, "relative_log_mse": relative_mse,
                             "rank_ic": ic})
    result = {"dates": len(per_date), "rows": len(table),
              **{metric: float(per_date[metric].mean()) for metric in LOSS_NAMES},
              "rank_ic": float(np.nanmean(ic)) if np.isfinite(ic).any() else None,
              "mean_log_bias": float(np.mean(error)),
              "decomposition_max_abs_error": max_decomposition_error}
    return result, per_date


def fit_views_ridge(views, labels, validation_views, validation_y, weights=MASK_WEIGHTS):
    """Fit pooled weighted ridge with explicit indicators on all three mask states.

    Rows have total weight one, so regularization matches the clean-input ridge's
    sum-of-squares convention without five-fold row duplication.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isclose(weights.sum(), 1.0) or not (weights > 0).all():
        raise ValueError("Mask-state weights must be positive and sum to one.")
    x64 = [np.asarray(x, dtype=np.float64) for x in views]
    y = np.asarray(labels, dtype=np.float64)
    mean = sum(w * a.mean(axis=0) for w, a in zip(weights, x64))
    variance = sum(w * np.mean((a - mean)**2, axis=0) for w, a in zip(weights, x64))
    scale = np.where(variance > 0, np.sqrt(variance), 1.0)
    standardized = [(a - mean) / scale for a in x64]
    gram = sum(w * (a.T @ a) for w, a in zip(weights, standardized))
    intercept = float(y.mean())
    rhs = sum(w * (a.T @ (y - intercept)) for w, a in zip(weights, standardized))
    candidates = []
    best = None
    for alpha in RIDGE_ALPHAS:
        coef = np.linalg.solve(gram + alpha * np.eye(len(mean)), rhs)
        losses = [float(np.mean((((np.asarray(a, dtype=np.float64) - mean) / scale) @ coef
                                + intercept - validation_y)**2)) for a in validation_views]
        score = float(weights @ losses)
        candidates.append({"alpha": alpha, "weighted_validation_log_mse": score,
                           "validation_by_mask": dict(zip(CONDITIONS, losses))})
        if best is None or score < best[0]:
            best = (score, alpha, coef)
    assert best is not None
    return (lambda x: ((np.asarray(x, dtype=np.float64) - mean) / scale) @ best[2] + intercept,
            {"selected_alpha": best[1], "candidates": candidates, "training_mask_weights": weights.tolist(),
             "selection": "validation mask mixture log-MSE with the same weights"})


def fit_tree(train, labels, validation, validation_y, seed, *, mask_mixture):
    """Small fixed validation grid; no implicit randomized early stopping."""
    grid = [(15, 100, 1.0), (31, 100, 1.0), (31, 200, 1.0), (31, 200, 10.0)]
    if mask_mixture:
        values = np.concatenate(train, axis=0)
        target = np.tile(labels, len(train))
        weights = np.repeat(MASK_WEIGHTS, len(labels))
    else:
        values, target, weights = train[0], labels, None
    best = None
    candidates = []
    for leaves, iterations, reg in grid:
        model = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=iterations, max_leaf_nodes=leaves,
            l2_regularization=reg, early_stopping=False, random_state=seed,
        )
        model.fit(values, target, sample_weight=weights)
        losses = [float(np.mean((model.predict(a) - validation_y)**2)) for a in validation]
        score = float(np.dot(MASK_WEIGHTS, losses) if mask_mixture else losses[0])
        params = {"max_leaf_nodes": leaves, "max_iter": iterations, "l2_regularization": reg,
                  "learning_rate": 0.05}
        candidates.append({**params, "validation_selection_mse": score,
                           "validation_by_mask": dict(zip(CONDITIONS, losses))})
        if best is None or score < best[0]:
            best = (score, model, params)
    assert best is not None
    assert np.isfinite(best[0])
    return best[1].predict, {"selected_parameters": best[2], "validation_candidates": candidates,
                            "selection": "validation weighted mask-mixture MSE" if mask_mixture
                            else "validation clean MSE",
                            "mask_weights": list(MASK_WEIGHTS) if mask_mixture else None,
                            "early_stopping": False}


class SupervisedMLP(nn.Module):
    """Same encoder widths; direct one-dimensional regression head, no projector."""
    def __init__(self, input_dim, cfg):
        super().__init__()
        base = TabularSSLModel(input_dim=input_dim, **cfg)
        self.encoder = base.encoder
        self.head = nn.Linear(cfg["embedding_dim"], 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


def fit_supervised(train, labels, validation, validation_y, cfg, *, mask_mixture,
                   output_checkpoint, epochs):
    """Train-only SGD with checkpoint choice on the corresponding validation distribution."""
    seed = cfg["seed"]
    seed_everything(seed)
    settings = cfg["training"]
    batch_size = settings["batch_size"]
    n = len(labels)
    model = SupervisedMLP(train[0].shape[1], cfg["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    mean_y, scale_y = float(labels.mean()), float(labels.std())
    yt = torch.from_numpy(((labels - mean_y) / scale_y).astype(np.float32))
    tensors = [torch.from_numpy(a) for a in train]
    gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def predict(x):
        model.eval()
        out = [model(torch.from_numpy(x[i:i+4096])).numpy() for i in range(0, len(x), 4096)]
        return np.concatenate(out).astype(np.float64) * scale_y + mean_y

    history = []
    best = None
    start_time = time.monotonic()
    check_epochs = set(range(10, epochs + 1, 10)) | {epochs}
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n, generator=gen)
        sum_loss = 0.0
        for ids in permutation.split(batch_size):
            if mask_mixture:
                uniform = torch.rand(len(ids), generator=gen)
                groups = torch.where(uniform < MASK_WEIGHTS[0], 0,
                                     torch.where(uniform < sum(MASK_WEIGHTS[:2]), 1, 2))
                xb = tensors[0][ids].clone()
                for group in (1, 2):
                    rows = groups == group
                    xb[rows] = tensors[group][ids[rows]]
            else:
                xb = tensors[0][ids]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xb), yt[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Supervised MLP lost numerical finiteness.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"])
            optimizer.step()
            sum_loss += loss.detach().item() * len(ids)
        if epoch in check_epochs:
            losses = [float(np.mean((predict(x) - validation_y)**2)) for x in validation]
            score = float(np.dot(MASK_WEIGHTS, losses) if mask_mixture else losses[0])
            history.append({"epoch": epoch, "training_standardized_target_mse": sum_loss / n,
                            "validation_selection_mse": score,
                            "validation_by_mask": dict(zip(CONDITIONS, losses))})
            if best is None or score < best[0]:
                best = (score, epoch, copy.deepcopy(model.state_dict()))
            print(f"supervised MLP ({'mask-aware' if mask_mixture else 'clean'}): "
                  f"epoch {epoch}/{epochs}; val selection MSE {score:.5f}", flush=True)
    assert best is not None
    model.load_state_dict(best[2])
    torch.save({"state_dict": best[2], "target_training_mean": mean_y, "target_training_std": scale_y,
                "selected_epoch": best[1], "config": cfg, "mask_mixture": mask_mixture}, output_checkpoint)
    return predict, {"selected_epoch": best[1], "max_epochs": epochs, "checkpoint_candidates": history,
                     "parameter_count": sum(p.numel() for p in model.parameters()),
                     "mask_weights": list(MASK_WEIGHTS) if mask_mixture else None,
                     "optimizer": "AdamW", "training_settings": settings,
                     "selection": "validation weighted mask-mixture MSE" if mask_mixture else "validation clean MSE",
                     "elapsed_seconds": time.monotonic() - start_time}


def garch_next_variances(residuals, omega, alpha, beta, initial_variance):
    """Filter q[t+1]=omega+alpha*e[t]^2+beta*q[t] at each dated return."""
    inputs = omega + alpha * np.square(residuals)
    out, _ = lfilter([1.0], [1.0, -beta], inputs, zi=[beta * initial_variance])
    return out


def fit_garch(train_returns):
    """Gaussian per-industry stationary GARCH(1,1), with fixed training mean.

    Returns expressed in percentage points for conditioning. Positive long-run
    variance and rho=alpha+beta in (0,.999) follow from transformed parameters.
    """
    mu = float(np.mean(train_returns))
    eps = np.asarray(train_returns, dtype=np.float64) - mu
    v0 = float(np.var(eps))
    if v0 <= 0 or not np.isfinite(v0):
        raise ValueError("Constant/non-finite training returns.")

    def unpack(theta):
        v = float(np.exp(theta[0]))
        rho = float(.999 * expit(theta[1]))
        share = float(expit(theta[2]))
        return v, rho * share, rho * (1 - share)

    def objective(theta):
        v, alpha, beta = unpack(theta)
        omega = (1 - alpha - beta) * v
        qnext = garch_next_variances(eps, omega, alpha, beta, v0)
        q = np.concatenate([[v0], qnext[:-1]])
        return float(np.mean(.5 * (np.log(q) + eps**2 / q)))

    fits = []
    for initial_alpha, initial_beta in [(0.05, 0.90), (0.15, 0.80)]:
        rho = initial_alpha + initial_beta
        theta = [np.log(v0), logit(rho/.999), logit(initial_alpha/rho)]
        fit = minimize(objective, theta, method="L-BFGS-B",
                       bounds=[(np.log(v0)-8, np.log(v0)+8), (-12, 12), (-12, 12)],
                       options={"maxiter": 300, "ftol": 1e-11})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("Both stationary Gaussian GARCH optimizer starts failed.")
    fit = min(fits, key=lambda value: value.fun)
    v, alpha, beta = unpack(fit.x)
    return {"mu_percent_daily": mu, "initial_variance_percent2": v0,
            "long_run_variance_percent2": v, "omega_percent2": (1-alpha-beta)*v,
            "alpha": alpha, "beta": beta, "mean_gaussian_negative_log_likelihood_no_constant": float(fit.fun),
            "optimizer_success": bool(fit.success), "optimizer_message": str(fit.message)}


def garch_forecasts(tables, cfg):
    returns = read_french_returns(ROOT / "data" / "raw" / ARCHIVE_NAME, cfg["data"]["weighting"])
    frame = returns.loc[cfg["data"]["start"]:cfg["data"]["end"]] * 100.0
    if frame.isna().any().any():
        raise ValueError("Missing return in GARCH filtering interval; do not silently drop dates.")
    training = frame.loc[:cfg["data"]["train_end"]]
    fits, predictions = {}, {}
    horizon = cfg["data"]["horizon"]
    for industry in frame:
        fit = fit_garch(training[industry].to_numpy())
        fits[industry] = fit
        q1 = garch_next_variances(frame[industry].to_numpy() - fit["mu_percent_daily"],
                                  fit["omega_percent2"], fit["alpha"], fit["beta"],
                                  fit["initial_variance_percent2"])
        rho = fit["alpha"] + fit["beta"]
        v = fit["long_run_variance_percent2"]
        mean_next_window_variance = v + (q1 - v) * np.power(rho, np.arange(horizon)).mean()
        # Convert percent-squared expected daily variance into decimal log-daily SD.
        predictions[industry] = .5 * np.log(mean_next_window_variance) - np.log(100.0)
    wide = pd.DataFrame(predictions, index=frame.index)
    out = {}
    for split, rows in tables.items():
        date_pos = wide.index.get_indexer(rows["date"])
        col_pos = wide.columns.get_indexer(rows["industry"])
        if min(date_pos.min(), col_pos.min()) < 0:
            raise ValueError("GARCH dates/industries do not align with the panel.")
        out[split] = wide.to_numpy()[date_pos, col_pos]
    metadata = {"training_returns_first": str(training.index.min().date()),
                "training_returns_last": str(training.index.max().date()),
                "training_trading_dates": len(training), "horizon_trading_days": horizon,
                "industry_parameters": fits,
                "forecast_convention": "0.5 log(mean of the next-20 conditional daily variance forecasts in decimal units). "
                                       "This is a plug-in predictor of log sample SD, not an exact conditional log-SD expectation.",
                "filtering": "Stationary per-industry Gaussian GARCH fitted using returns from 1990 through train-end only; "
                             "recursive forecasts use the observed return through the forecast date, without refits in validation/test."}
    return out, metadata


def view_arrays(tables, columns, scaler, cfg):
    windows = mask_windows(cfg)
    if windows != (5, 60) or cfg["augmentation"]["mask_clean_probability"] != MASK_WEIGHTS[0]:
        raise ValueError("Supplemental comparison expects the registered 5/60-day mask protocol.")
    raw_arrays = {split: standardize(rows, scaler) for split, rows in tables.items()}
    result = {}
    for split, x in raw_arrays.items():
        tensor = torch.from_numpy(x)
        result[split] = [clean_input(tensor, windows).numpy(),
                         *[masked_input(tensor, torch.full((len(x),), group, dtype=torch.long),
                                        columns, windows).numpy() for group in (1, 2)]]
    return result


class ResultWriter:
    def __init__(self, tables, metadata, cfg):
        self.tables, self.metadata, self.cfg = tables, metadata, cfg
        self.metrics, self.losses, self.selections = {}, {}, {}

    def record(self, name, predictions, selection):
        """predictions[condition][split] contains observed-target forecasts."""
        if name in self.metrics:
            raise ValueError(f"Duplicate model: {name}")
        results, losses = {}, {}
        for condition, splits in predictions.items():
            results[condition] = {}
            losses[condition] = {}
            for split, pred in splits.items():
                results[condition][split], losses[condition][split] = scores(self.tables[split], pred)
        self.metrics[name] = results
        self.losses[name] = losses
        self.selections[name] = selection

    def write(self, directory, prefix, *, extra=None):
        rows, dated = [], []
        for name, conditions in self.metrics.items():
            for condition, splits in conditions.items():
                for split, values in splits.items():
                    rows.append({"model": name, "condition": condition, "split": split, **values})
                    dated.append(self.losses[name][condition][split].assign(model=name, condition=condition, split=split))
        pd.DataFrame(rows).to_csv(directory / f"{prefix}_metrics.csv", index=False)
        pd.concat(dated, ignore_index=True).to_csv(directory / f"{prefix}_date_losses.csv.gz", index=False)
        atomic_json(directory / f"{prefix}_summary.json", {
            "seed": self.cfg["seed"], "config_sha256": canonical_hash(self.cfg),
            "panel_sha256": self.metadata["panel_sha256"], "metrics": self.metrics,
            "selection": self.selections, "extra": extra or {},
        })


def apply_predictor(predict, arrays):
    return {condition: {split: predict(arrays[split][k]) for split in SPLITS}
            for k, condition in enumerate(CONDITIONS)}


def baseline_phase(tables, metadata, scaler, cfg, args, arrays):
    labels = {split: table["target_log_vol"].to_numpy(dtype=np.float64) for split, table in tables.items()}
    train_y, val_y = labels["train"], labels["validation"]
    writer = ResultWriter(tables, metadata, cfg)
    columns = metadata["feature_columns"]
    anchor_names = ["mean_return_20", "vol_20", "mean_abs_return_20", "common_log_vol_20", "relative_log_vol_20"]
    anchor_idx = [columns.index(column) for column in anchor_names]
    predictors = {}
    # Recompute all main clean/masked raw references, so diagnostic comparisons
    # do not need to rely on rounded metrics from another artifact.
    raw, choice = select_ridge(arrays["train"][0][:, :11], train_y,
                               arrays["validation"][0][:, :11], val_y, RIDGE_ALPHAS)
    predictors["Raw-feature ridge"] = (lambda x: raw.predict(x[:, :11]), choice)
    anchor, choice = select_ridge(arrays["train"][0][:, anchor_idx], train_y,
                                  arrays["validation"][0][:, anchor_idx], val_y, RIDGE_ALPHAS)
    predictors["20-day anchor-only ridge"] = (lambda x: anchor.predict(x[:, anchor_idx]),
                                              {**choice, "columns": anchor_names})
    predictors["Mask-aware ridge"] = fit_views_ridge(arrays["train"], train_y, arrays["validation"], val_y)
    for mixture in (False, True):
        name = "Mask-aware tuned boosted trees" if mixture else "Validation-tuned boosted trees"
        print(f"Fitting {name}...", flush=True)
        train = arrays["train"] if mixture else [a[:, :11] for a in arrays["train"]]
        validation = arrays["validation"] if mixture else [a[:, :11] for a in arrays["validation"]]
        predict, choice = fit_tree(train, train_y, validation, val_y, cfg["seed"], mask_mixture=mixture)
        predictors[name] = (predict if mixture else (lambda x, p=predict: p(x[:, :11])), choice)
    for name, (predict, choice) in predictors.items():
        writer.record(name, apply_predictor(predict, arrays), choice)
    # Enforce exact agreement with the primary evaluator on raw clean risk metrics.
    reference = predictors["Raw-feature ridge"][0](arrays["validation"][0])
    original = risk_metrics(tables["validation"], reference)[0]
    fast = writer.metrics["Raw-feature ridge"]["clean"]["validation"]
    if any(not np.isclose(original[key], fast[key], rtol=1e-10, atol=1e-12)
           for key in [*LOSS_NAMES, "rank_ic"]):
        raise AssertionError("Supplemental metrics diverge from the main evaluator.")
    print("Fitting per-industry GARCH...", flush=True)
    garch, metadata_garch = garch_forecasts(tables, cfg)
    writer.record("GARCH(1,1) plug-in", {"clean": {split: garch[split] for split in SPLITS}}, metadata_garch)
    calibrated, choice = select_ridge(garch["train"][:, None], train_y,
                                      garch["validation"][:, None], val_y, RIDGE_ALPHAS)
    writer.record("GARCH(1,1) calibrated", {"clean": {split: calibrated.predict(garch[split][:, None])
                                                      for split in SPLITS}},
                  {**choice, "calibration": "one pooled affine ridge calibration of plug-in log SD, train fitted/validation selected",
                   "garch_parameters": "GARCH(1,1) plug-in"})
    writer.write(args.output, "baseline")
    print("Baseline metrics (ridge/tree/GARCH) saved.", flush=True)
    if args.mlp_epochs > 0:
        for mixture in (False, True):
            name = "Mask-aware supervised MLP" if mixture else "Supervised MLP"
            print(f"Fitting {name}...", flush=True)
            predict, selection = fit_supervised(arrays["train"], train_y, arrays["validation"], val_y, cfg,
                mask_mixture=mixture, output_checkpoint=args.output / ("supervised_mask_model.pt" if mixture else "supervised_clean_model.pt"),
                epochs=args.mlp_epochs)
            writer.record(name, apply_predictor(predict, arrays), selection)
            writer.write(args.output, "baseline")
    print("Supplemental baseline phase complete.", flush=True)


def masked_contrasts(writer, output, seed, resamples, baseline_losses):
    """All contrasts operate on paired trading dates, never individual rows."""
    out = []
    def append(label, left, right, condition, contrast_type, metric):
        if not pd.DatetimeIndex(left.index).equals(pd.DatetimeIndex(right.index)):
            raise ValueError("Paired loss dates do not agree.")
        for block in (20, 60):
            ci = paired_date_block_interval(left.to_numpy(), right.to_numpy(), block_days=block,
                                            resamples=resamples, seed=seed)
            out.append({"contrast": label, "condition": condition, "contrast_type": contrast_type,
                        "metric": metric, "block_days": block, "resamples": ci["resamples"],
                        "mean_difference": ci["mean_difference"],
                        "lower_95": ci["ci_95"][0], "upper_95": ci["ci_95"][1]})

    def dated(name, condition, metric):
        return writer.losses[name][condition]["test"].set_index("date")[metric]

    def mixture(name, metric):
        return sum(weight * dated(name, condition, metric)
                   for weight, condition in zip(MASK_WEIGHTS, CONDITIONS))

    for objective in ("infonce", "vicreg"):
        for rep in ("h", "z", "normalized_z"):
            independent, shared = [f"{objective}/{condition} [{rep}]" for condition in ("independent_mask", "shared_mask")]
            for metric in LOSS_NAMES:
                for condition in CONDITIONS:
                    append(f"{independent} − {shared}", dated(independent, condition, metric),
                           dated(shared, condition, metric), condition, "independent-minus-shared", metric)
                    if condition != "clean":
                        d_ind = dated(independent, condition, metric) - dated(independent, "clean", metric)
                        d_shared = dated(shared, condition, metric) - dated(shared, "clean", metric)
                        append(f"{independent} − {shared}", d_ind, d_shared, condition,
                               "difference-in-masking-degradation", metric)
                append(f"{independent} − {shared}", mixture(independent, metric), mixture(shared, metric),
                       "mixture", "independent-minus-shared", metric)
            if rep == "h" and baseline_losses is not None:
                for metric in LOSS_NAMES:
                    for baseline in ("20-day anchor-only ridge", "Mask-aware ridge", "Mask-aware tuned boosted trees", "Mask-aware supervised MLP"):
                        ref_conditions = []
                        for condition in CONDITIONS:
                            block = baseline_losses[(baseline_losses["model"] == baseline) &
                                (baseline_losses["condition"] == condition) & (baseline_losses["split"] == "test")]
                            if len(block):
                                ref = block.set_index("date")[metric]
                                ref_conditions.append(ref)
                                append(f"{independent} − {baseline}", dated(independent, condition, metric), ref,
                                       condition, "independent-mask-minus-supervised-baseline", metric)
                        if len(ref_conditions) == len(CONDITIONS):
                            reference_mixture = sum(w * s for w, s in zip(MASK_WEIGHTS, ref_conditions))
                            append(f"{independent} − {baseline}", mixture(independent, metric), reference_mixture,
                                   "mixture", "independent-mask-minus-supervised-baseline", metric)
    pd.DataFrame(out).to_csv(output / "mask_paired_contrasts.csv", index=False)
    return out


def ssl_phase(tables, metadata, scaler, cfg, args, arrays):
    summary_path = args.suite / "evaluation" / "summary.json"
    source = json.loads(summary_path.read_text())
    if source.get("data_panel_sha256") != metadata["panel_sha256"] or source.get("config_sha256") != canonical_hash(cfg):
        raise ValueError("Combined evaluation does not match this prepared panel/configuration.")
    checkpoint_sources = source["checkpoint_sources"]
    expected = {f"{objective}/{condition}" for objective in ("infonce", "vicreg")
                for condition in ("reference", "common_scale", "shared_mask", "independent_mask")}
    if set(checkpoint_sources) != expected:
        raise ValueError("The matched extended suite must include the eight registered checkpoints.")
    labels = {split: table["target_log_vol"].to_numpy(dtype=np.float64) for split, table in tables.items()}
    writer = ResultWriter(tables, metadata, cfg)
    for name in sorted(checkpoint_sources):
        path = Path(checkpoint_sources[name]["checkpoint"])
        print(f"Computing mask stress response for {name}...", flush=True)
        model, checkpoint = _load_encoder(path, cfg, metadata, scaler, metadata["panel_sha256"], torch.device("cpu"), False)
        if checkpoint["checkpoint_sha256"] != checkpoint_sources[name]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash changed since combined evaluation: {name}")
        embeds = {split: _embed(model, arrays[split][0], torch.device("cpu")) for split in tables}
        masks = {condition: {split: _embed(model, arrays[split][k], torch.device("cpu"))
                             for split in SPLITS} for k, condition in enumerate(CONDITIONS) if k != 0}
        for representation in ("h", "z", "normalized_z"):
            label = f"{name} [{representation}]"
            probe, choice = select_ridge(embeds["train"][representation], labels["train"],
                                         embeds["validation"][representation], labels["validation"], RIDGE_ALPHAS)
            predictions = {"clean": {split: probe.predict(embeds[split][representation]) for split in SPLITS},
                           **{condition: {split: probe.predict(array[representation]) for split, array in split_embeds.items()}
                              for condition, split_embeds in masks.items()}}
            writer.record(label, predictions, choice)
            for condition in CONDITIONS:
                recorded = (source["metrics"][label] if condition == "clean" else
                            source["masked_input_forecast_metrics"][label][condition.removeprefix("hide")])
                for split in SPLITS:
                    for metric in LOSS_NAMES:
                        if not np.isclose(writer.metrics[label][condition][split][metric], recorded[split][metric],
                                          rtol=1e-9, atol=1e-10):
                            raise AssertionError(f"Replicated forecast disagrees with combined summary: {label}/{condition}/{split}/{metric}")
    baseline_path = args.output / "baseline_date_losses.csv.gz"
    base_losses = None
    if baseline_path.exists():
        baseline_summary = json.loads((args.output / "baseline_summary.json").read_text())
        if baseline_summary.get("panel_sha256") != metadata["panel_sha256"] or baseline_summary.get("config_sha256") != canonical_hash(cfg):
            raise ValueError("Supplemental baselines use a different dataset or configuration.")
        base_losses = pd.read_csv(baseline_path, parse_dates=["date"])
    contrasts = masked_contrasts(writer, args.output, cfg["seed"], cfg["evaluation"]["bootstrap_resamples"], base_losses)
    writer.write(args.output, "ssl_stress", extra={"mask_pair_contrasts": contrasts,
                                                     "suite_summary": str(summary_path)})
    print("Supplemental SSL mask phase complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "masking_100.json")
    parser.add_argument("--suite", type=Path, default=ROOT / "outputs" / "extended_full")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "extended_supplemental")
    parser.add_argument("--phase", choices=("baselines", "ssl", "all"), default="all")
    parser.add_argument("--mlp-epochs", type=int, default=100)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config, None)
    if cfg["seed"] != 578:
        raise ValueError("The report supplement uses seed 578.")
    seed_everything(cfg["seed"])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        tables, metadata, scaler, _ = _load_data(args.config, cfg, False)
        arrays = view_arrays(tables, metadata["feature_columns"], scaler, cfg)
        if args.phase in ("baselines", "all"):
            baseline_phase(tables, metadata, scaler, cfg, args, arrays)
        if args.phase in ("ssl", "all"):
            ssl_phase(tables, metadata, scaler, cfg, args, arrays)


if __name__ == "__main__":
    main()
