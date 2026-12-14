"""Frozen-probe evaluation with temporal validation and date-level risk errors.

There is one primary target: log future sample volatility. Common and relative
errors are an exact equal-industry decomposition of this same prediction error.
Validation selects ridge regularization; test labels never select a model.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .augmentations import apply_common_scale, paired_views
from .checkpoint_compatibility import implementation_is_compatible
from .configuration import DEFAULT_SEED, load_config
from .diagnostics import describe_features
from .features import standardize
from .masking import clean_input, mask_schedule, mask_windows, masked_input, model_input_dim, paired_masks
from .models import TabularSSLModel
from .provenance import canonical_hash, load_verified_dataset
from .training import implementation_fingerprint, seed_everything

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "outputs" / ".cache"))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation has no available GPU.")
    return torch.device("cuda" if requested == "cuda" or
                        (requested == "auto" and torch.cuda.is_available()) else "cpu")


@dataclass
class RidgeReadout:
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.scale
                ) @ self.coefficient + self.intercept


def select_ridge(train_x: np.ndarray, train_y: np.ndarray,
                 validation_x: np.ndarray, validation_y: np.ndarray,
                 alphas: Iterable[float] = (0.01, 1.0, 100.0)
                 ) -> tuple[RidgeReadout, dict]:
    """Fit on training labels only; select one alpha by validation log-vol MSE."""
    train_x = np.asarray(train_x, dtype=np.float64)
    validation_x = np.asarray(validation_x, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=np.float64)
    validation_y = np.asarray(validation_y, dtype=np.float64)
    if train_x.ndim != 2 or validation_x.ndim != 2:
        raise ValueError("Ridge feature arrays must be two-dimensional.")
    if train_y.ndim != 1 or validation_y.ndim != 1:
        raise ValueError("Ridge targets must be one-dimensional.")
    if train_x.shape[1] != validation_x.shape[1]:
        raise ValueError("Training and validation feature widths differ.")
    if len(train_x) != len(train_y) or len(validation_x) != len(validation_y):
        raise ValueError("Features and labels have different lengths.")
    if not len(train_x) or not len(validation_x):
        raise ValueError("Both training and validation observations are required.")
    if any(not np.isfinite(x).all() for x in
           [train_x, validation_x, train_y, validation_y]):
        raise ValueError("Ridge input arrays must be finite.")
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    x = (train_x - mean) / scale
    intercept = float(train_y.mean())
    gram = x.T @ x
    rhs = x.T @ (train_y - intercept)
    scores = []
    best = None
    for alpha in alphas:
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha values must be finite and positive.")
        coefficient = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
        model = RidgeReadout(mean, scale, coefficient, intercept)
        loss = float(np.mean((model.predict(validation_x) - validation_y) ** 2))
        scores.append({"alpha": alpha, "validation_log_mse": loss})
        if best is None or loss < best[0]:
            best = (loss, alpha, model)
    if best is None:
        raise ValueError("At least one ridge alpha is required.")
    return best[2], {"selected_alpha": best[1], "validation_candidates": scores,
                     "readout_standardization": "training features only",
                     "training_target_mean": intercept}


def risk_metrics(rows: pd.DataFrame, prediction: np.ndarray
                 ) -> tuple[dict, pd.DataFrame]:
    """Equal-date averages, not row-independent confidence claims."""
    required = {"date", "industry", "target_log_vol"}
    if not required.issubset(rows):
        raise ValueError(f"Missing metric columns: {sorted(required - set(rows))}")
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if len(rows) != len(prediction) or not len(rows):
        raise ValueError("Expected one prediction per nonempty observation row.")
    truth = rows["target_log_vol"].to_numpy(dtype=np.float64)
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Risk metrics require finite labels and predictions.")
    working = rows[["date", "industry"]].reset_index(drop=True).copy()
    if working.duplicated(["date", "industry"]).any():
        raise ValueError("Duplicate industry/date observations.")
    working["truth"] = truth
    working["prediction"] = prediction
    if working.groupby("date").size().nunique() != 1:
        raise ValueError("Metrics require a complete fixed-size cross-section on every date.")
    membership = working.groupby("date")["industry"].agg(frozenset)
    if len(set(membership)) != 1:
        raise ValueError("Metrics require the same industries on every date.")
    date_rows = []
    for date, group in working.groupby("date", sort=True):
        y = group["truth"].to_numpy()
        yhat = group["prediction"].to_numpy()
        mean, predicted_mean = y.mean(), yhat.mean()
        absolute = float(np.mean((yhat - y) ** 2))
        common = float((predicted_mean - mean) ** 2)
        relative = float(np.mean(((yhat - predicted_mean) - (y - mean)) ** 2))
        rank_y = pd.Series(y).rank().to_numpy()
        rank_prediction = pd.Series(yhat).rank().to_numpy()
        if np.std(rank_y) == 0 or np.std(rank_prediction) == 0:
            rank_ic = np.nan
        else:
            rank_ic = float(np.corrcoef(rank_y, rank_prediction)[0, 1])
        if not np.isclose(absolute, common + relative, rtol=1e-10, atol=1e-12):
            raise AssertionError("The common/relative MSE decomposition failed.")
        date_rows.append({
            "date": date, "absolute_log_mse": absolute, "common_log_mse": common,
            "relative_log_mse": relative, "rank_ic": rank_ic,
            "common_target_log_vol": float(mean),
            "common_prediction_log_vol": float(predicted_mean),
        })
    per_date = pd.DataFrame(date_rows)
    valid_ic = per_date["rank_ic"].dropna()
    summary = {
        "dates": len(per_date), "rows": len(rows),
        "absolute_log_mse": float(per_date["absolute_log_mse"].mean()),
        "common_log_mse": float(per_date["common_log_mse"].mean()),
        "relative_log_mse": float(per_date["relative_log_mse"].mean()),
        "rank_ic": float(valid_ic.mean()) if len(valid_ic) else None,
        "rank_ic_valid_dates": len(valid_ic),
        "decomposition_max_abs_error": float(np.max(np.abs(
            per_date["absolute_log_mse"] -
            per_date["common_log_mse"] - per_date["relative_log_mse"]))),
        "mean_log_bias": float(np.mean(prediction - truth)),
    }
    return summary, per_date


def paired_date_block_interval(loss: np.ndarray, reference_loss: np.ndarray, *,
                               block_days: int = 20, resamples: int = 500,
                               seed: int = DEFAULT_SEED) -> dict:
    """Circular moving-block bootstrap of a paired date-level loss difference."""
    loss = np.asarray(loss, dtype=np.float64)
    reference_loss = np.asarray(reference_loss, dtype=np.float64)
    if loss.ndim != 1 or reference_loss.shape != loss.shape:
        raise ValueError("Expected same-shaped one-dimensional paired date losses.")
    difference = loss - reference_loss
    if difference.ndim != 1 or not len(difference) or not np.isfinite(difference).all():
        raise ValueError("Expected finite paired date losses.")
    if block_days < 1 or resamples < 1:
        raise ValueError("Bootstrap block length and resamples must be positive.")
    n = len(difference)
    block_days = min(block_days, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (resamples, math.ceil(n / block_days)))
    indices = ((starts[:, :, None] + np.arange(block_days)) % n).reshape(resamples, -1)[:, :n]
    means = difference[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {"mean_difference": float(difference.mean()), "ci_95": [float(lower), float(upper)],
            "method": "paired circular moving-date-block bootstrap",
            "block_trading_days": block_days, "resamples": resamples, "seed": seed,
            "interpretation": "Negative differences favor this model; overlapping targets are dependent."}


def _load_data(config_path: Path, config: dict, smoke: bool) -> tuple[dict, dict, dict, str]:
    # The shared verifier checks snapshot integrity and train-only preprocessing.
    # Smoke fitting and scoring below retain only training/validation rows.
    panel, metadata, standardizer = load_verified_dataset(ROOT, config_path)
    feature_columns = metadata["feature_columns"]
    data_hash = metadata["panel_sha256"]
    allowed = ["train", "validation"] if smoke else ["train", "validation", "test"]
    panel = panel[panel["split"].isin(allowed)]
    tables = {}
    for split in allowed:
        table = panel.loc[panel["split"] == split].sort_values(["date", "industry"]).copy()
        if smoke:
            count = config.get("smoke", {}).get(
                "train_dates" if split == "train" else "validation_dates", 64 if split == "train" else 16)
            dates = table["date"].drop_duplicates().iloc[:count]
            table = table[table["date"].isin(dates)]
        if table.empty:
            raise ValueError(f"The {split} evaluation table is empty.")
        end = config["data"][{"train": "train_end", "validation": "validation_end",
                              "test": "test_end"}[split]]
        if (table["target_end_date"] > pd.Timestamp(end)).any():
            raise ValueError("A target window crosses its split boundary.")
        if not np.isfinite(table[feature_columns + ["target_log_vol"]].to_numpy()).all():
            raise ValueError("Nonfinite feature or target values.")
        tables[split] = table.reset_index(drop=True)
    if tables["train"]["date"].max() >= tables["validation"]["date"].min():
        raise ValueError("Training and validation must be chronologically separated.")
    if "test" in tables and tables["validation"]["date"].max() >= tables["test"]["date"].min():
        raise ValueError("Validation and test must be chronologically separated.")
    return tables, metadata, standardizer, data_hash


def scale_response(reference: np.ndarray, transformed: np.ndarray) -> dict:
    """Pair movement plus dispersion; a constant representation cannot pass silently."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(transformed, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or not len(a):
        raise ValueError("Scale response requires matched nonempty feature matrices.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Scale response features must be finite.")
    norm_a, norm_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    valid = (norm_a > 1e-12) & (norm_b > 1e-12)
    cosine_change = 1.0 - np.clip(np.sum(a[valid] * b[valid], axis=1) /
                                  (norm_a[valid] * norm_b[valid]), -1.0, 1.0)
    dispersion = float(np.sqrt(np.mean((a - a.mean(axis=0)) ** 2)))
    movement = float(np.sqrt(np.mean((b - a) ** 2)))
    return {
        "mean_cosine_change": float(cosine_change.mean()) if valid.any() else None,
        "cosine_valid_rows": int(valid.sum()),
        "raw_rms_change": movement,
        "reference_feature_dispersion_rms": dispersion,
        "rms_change_over_reference_dispersion": movement / dispersion if dispersion > 1e-12 else None,
        "mean_norm_ratio": float(np.mean(norm_b[valid] / norm_a[valid])) if valid.any() else None,
        "constant_reference": dispersion <= 1e-12,
    }


@torch.no_grad()
def _embed(model: TabularSSLModel, x: np.ndarray, device: torch.device,
           batch_size: int = 4096) -> dict[str, np.ndarray]:
    model.eval()
    output = {"h": [], "z": [], "normalized_z": []}
    for start in range(0, len(x), batch_size):
        value = model(torch.from_numpy(x[start:start + batch_size]).to(device))
        if any(not torch.isfinite(value[kind]).all() for kind in ["h", "z"]):
            raise ValueError("Encoder produced nonfinite representations.")
        output["h"].append(value["h"].cpu().numpy())
        output["z"].append(value["z"].cpu().numpy())
        output["normalized_z"].append(F.normalize(value["z"], dim=1).cpu().numpy())
    return {name: np.concatenate(values) for name, values in output.items()}


def _load_encoder(run_dir: Path, config: dict, metadata: dict, scaler: dict,
                  data_hash: str, device: torch.device, smoke: bool
                  ) -> tuple[TabularSSLModel, dict]:
    checkpoint_path = run_dir if run_dir.is_file() else run_dir / "last.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No completed checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not checkpoint.get("complete", False):
        raise ValueError(f"Checkpoint is incomplete: {checkpoint_path}")
    if checkpoint.get("smoke") != smoke:
        raise ValueError("Smoke and full experiment checkpoints must not be mixed.")
    if checkpoint["feature_columns"] != metadata["feature_columns"]:
        raise ValueError("Checkpoint feature schema differs from the prepared data.")
    if canonical_hash(checkpoint["standardizer_state"]) != canonical_hash(scaler):
        raise ValueError("Checkpoint preprocessing differs from the prepared standardizer.")
    if checkpoint.get("seed") != config["seed"]:
        raise ValueError("Checkpoint seed differs from the evaluation seed.")
    fingerprints = checkpoint.get("data_fingerprints", {})
    expected_fingerprints = {
        "panel_sha256": data_hash,
        "source_archive_sha256": metadata["source_archive_sha256"],
        "data_config_sha256": canonical_hash(config["data"]),
        "standardizer_sha256": canonical_hash(scaler),
    }
    if any(fingerprints.get(key) != value for key, value in expected_fingerprints.items()):
        raise ValueError("Checkpoint was trained on a different prepared data snapshot.")
    checkpoint_config = checkpoint.get("config_state", {})
    for key in ["seed", "model", "objectives", "training", "augmentation", "smoke"]:
        if checkpoint_config.get(key) != config.get(key):
            raise ValueError(f"Checkpoint {key} configuration differs from this evaluation.")
    contract = checkpoint.get("contract")
    if not isinstance(contract, dict) or canonical_hash(contract) != checkpoint.get("contract_hash"):
        raise ValueError("Checkpoint training contract is missing or inconsistent.")
    if not implementation_is_compatible(contract.get("implementation_sha256"),
                                        implementation_fingerprint(), config["seed"]):
        raise ValueError("Training implementation changed since this checkpoint was created.")
    model_config = checkpoint["model_config"]
    expected = {"input_dim": model_input_dim(metadata["feature_columns"], config), **config["model"]}
    if model_config != expected:
        raise ValueError("Checkpoint architecture differs from the requested shared architecture.")
    model = TabularSSLModel(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, {"checkpoint": str(checkpoint_path), "checkpoint_sha256": file_hash(checkpoint_path),
                   "method": checkpoint.get("method"), "augmentation": checkpoint.get("augmentation")}


def _save_figure(metrics: dict, split: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Projection-space probes remain in the machine-readable diagnostic tables.
    names = [name for name in metrics if "[" not in name or name.endswith("[h]")
             or name.endswith("[h + historical common scale]")]
    height = max(4.0, 0.34 * len(names) + 1.5)
    fig, axes = plt.subplots(1, 2, figsize=(12, height), sharey=True, constrained_layout=True)
    for axis, key, title in zip(
            axes, ["common_log_mse", "relative_log_mse"],
            ["Mean log industry volatility error", "Industry-relative log volatility error"]):
        values = [metrics[name][split][key] for name in names]
        axis.barh(np.arange(len(names)), values, color="#2c6f91")
        axis.set_title(title)
        axis.set_xlabel("Mean squared error in log volatility (lower is better)")
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(names)), labels=names)
    axes[0].invert_yaxis()
    fig.suptitle(f"{split.capitalize()} forecast errors; one target, two error components")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _save_representation_diagnostics(diagnostics: dict, destination: Path, prefix: str) -> dict:
    """Export label-free geometry separately from forecasting scores."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, kind in zip(axes, ["h", "z", "normalized_z"]):
        for name, report in diagnostics.items():
            value = report[kind]
            spectrum = value["raw_spectrum"]
            eigenvalues = np.asarray(spectrum["covariance_eigenvalues"])
            if eigenvalues.sum() > 0:
                axis.semilogy(np.arange(1, len(eigenvalues) + 1),
                              np.maximum(eigenvalues / eigenvalues.sum(), 1e-12), label=name)
            response = report["historical_amplitude_response"]["factors"]["2.0"][kind]
            rows.append({
                "model": name, "representation": kind, "split": "validation",
                "rows": report["rows"], "effective_rank": spectrum["effective_rank_cov"],
                "participation_ratio": spectrum["participation_ratio"],
                "stable_rank": spectrum["stable_rank"],
                "top_eigenvalue_fraction": spectrum["top_eigenvalue_fraction"],
                "covariance_trace": value["raw_covariance_trace"],
                "near_constant_coordinate_fraction": value["near_constant_coordinate_fraction"],
                "mean_absolute_coordinate_correlation": value["mean_absolute_coordinate_correlation"],
                "norm_mean": value["norm_mean"], "norm_std": value["norm_std"],
                "mean_pairwise_cosine": value["mean_pairwise_cosine"],
                "uniformity": value["uniformity_log_mean_exp_neg_two_squared_distance"],
                "scale_two_cosine_change": response["mean_cosine_change"],
                "scale_two_rms_change_over_dispersion": response["rms_change_over_reference_dispersion"],
                "scale_two_norm_ratio": response["mean_norm_ratio"],
                "alignment_scale_normalized": report.get("positive_pair_alignment", {}).get("scale", {}).get(kind, {}).get("normalized_squared_distance"),
                "alignment_mask_normalized": report.get("positive_pair_alignment", {}).get("mask", {}).get(kind, {}).get("normalized_squared_distance"),
            })
        axis.set_title(f"{kind}: covariance spectrum")
        axis.set_xlabel("Eigenvalue index")
        axis.set_ylabel("Fraction of total variance")
        axis.set_ylim(1e-8, 1.1)
        axis.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    figure.suptitle("Representation geometry on the same validation observations (no forecasting labels)")
    figure_path = destination / f"{prefix}representation_spectra.png"
    table_path = destination / f"{prefix}representation_diagnostics.csv"
    figure.savefig(figure_path, dpi=170)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(table_path, index=False)
    return {"representation_spectra": str(figure_path), "representation_diagnostics": str(table_path)}


def evaluate_runs(config_path: str | Path, run_dirs: Iterable[str | Path],
                  output_dir: str | Path, device: str = "auto",
                  smoke: bool = False, *, seed: int | None = None) -> dict:
    """Fit all readouts on training rows and select ridge alphas on validation."""
    config_path = Path(config_path)
    config = load_config(config_path, seed)
    seed = config["seed"]
    seed_everything(seed)
    torch.set_num_threads(config.get("evaluation", {}).get("cpu_threads", 1))
    target_device = resolve_device(device)
    tables, metadata, scaler, data_hash = _load_data(config_path, config, smoke)
    columns = metadata["feature_columns"]
    windows = mask_windows(config)
    arrays = {split: standardize(table, scaler) for split, table in tables.items()}
    clean_arrays = {split: clean_input(torch.from_numpy(x), windows).numpy() for split, x in arrays.items()}
    labels = {split: table["target_log_vol"].to_numpy() for split, table in tables.items()}
    alphas = config.get("evaluation", {}).get("ridge_alphas", [0.01, 1.0, 100.0])
    predictions = {}
    selections = {}
    diagnostics = {}
    sources = {}
    masked_forecasts = {}
    historical_retention = {}
    extra_forecasts = {}
    evaluation_splits = ["validation", *([] if smoke else ["test"])]

    def risk_scores(split, values):
        return risk_metrics(tables[split], values)[0]

    def masked_array(split, group):
        x = torch.from_numpy(arrays[split])
        ids = torch.full((len(x),), group, dtype=torch.long)
        return masked_input(x, ids, columns, windows).numpy()

    def add_predictions(name, values, selection=None):
        if name in predictions:
            raise ValueError(f"Duplicate model label: {name}")
        predictions[name] = values
        if selection is not None:
            selections[name] = selection

    historical = {}
    fixed_industry = {}
    means = tables["train"].groupby("industry")["target_log_vol"].mean()
    global_mean = float(labels["train"].mean())
    for split, table in tables.items():
        if (table["vol_20"] <= 0).any():
            raise ValueError("Historical volatility must be positive.")
        historical[split] = np.log(table["vol_20"].to_numpy())
        fixed_industry[split] = table["industry"].map(means).fillna(global_mean).to_numpy()
    add_predictions("Historical volatility (20d)", historical)
    add_predictions("Industry training mean", fixed_industry)
    raw_readout, selected = select_ridge(
        arrays["train"], labels["train"], arrays["validation"], labels["validation"], alphas)
    add_predictions("Raw-feature ridge",
                    {split: raw_readout.predict(x) for split, x in arrays.items()}, selected)
    common_scale = {split: table[["common_log_vol_20"]].to_numpy()
                    for split, table in tables.items()}
    scale_readout, selected = select_ridge(
        common_scale["train"], labels["train"], common_scale["validation"],
        labels["validation"], alphas)
    add_predictions("Historical common scale only",
                    {split: scale_readout.predict(x) for split, x in common_scale.items()}, selected)

    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(config.get("evaluation", {}).get("cpu_threads", 1)))
    tree = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=5 if smoke else config.get("evaluation", {}).get("tree_iterations", 100),
        max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=seed)
    with threadpool_limits(limits=config.get("evaluation", {}).get("cpu_threads", 1)):
        tree.fit(arrays["train"], labels["train"])
        tree_predictions = {split: tree.predict(x) for split, x in arrays.items()}
    add_predictions("Raw-feature boosted trees",
                    tree_predictions,
                    {"parameters": tree.get_params(), "validation_tuning": False})

    if windows:
        for name, predictor in [("Raw-feature ridge", raw_readout), ("Raw-feature boosted trees", tree)]:
            with threadpool_limits(limits=config.get("evaluation", {}).get("cpu_threads", 1)):
                masked_forecasts[name] = {str(window): {split: risk_scores(split, predictor.predict(
                    masked_array(split, group)[:, :len(columns)])) for split in evaluation_splits}
                    for group, window in enumerate(windows, 1)}

    historical_targets = {
        target: {split: table[target].to_numpy() for split, table in tables.items()}
        for target in ("common_log_vol_20", "relative_log_vol_20")
    }
    for window in (5, 60):
        if f"vol_{window}" in columns and all((table[f"vol_{window}"] > 0).all() for table in tables.values()):
            historical_targets[f"log_vol_{window}"] = {split: np.log(table[f"vol_{window}"].to_numpy())
                                                         for split, table in tables.items()}
    if {"log_vol_5", "log_vol_60"} <= historical_targets.keys():
        historical_targets["log_vol_5_minus_60"] = {split: historical_targets["log_vol_5"][split] -
                                                   historical_targets["log_vol_60"][split] for split in tables}

    def probe_representations(embedded):
        output = {kind: {split: values[kind] for split, values in embedded.items()}
                  for kind in ("h", "z", "normalized_z")}
        for kind in ("h", "z"):
            output[f"{kind}_norm"] = {split: np.linalg.norm(x, axis=1, keepdims=True)
                                     for split, x in output[kind].items()}
        output["normalized_h"] = {split: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                                  for split, x in output["h"].items()}
        return output

    def evaluate_encoder(name: str, model: TabularSSLModel):
        embedded = {split: _embed(model, x, target_device)
                    for split, x in clean_arrays.items()}
        forecast_readouts = {}
        for representation in ["h", "z", "normalized_z"]:
            readout, choice = select_ridge(
                embedded["train"][representation], labels["train"],
                embedded["validation"][representation], labels["validation"], alphas)
            label = f"{name} [{representation}]"
            forecast_readouts[representation] = readout
            add_predictions(label, {
                split: readout.predict(value[representation]) for split, value in embedded.items()
            }, choice)
        # Compare with a scalar-only readout above: an improvement after restoring
        # known historical scale need not mean that the representation was useful.
        restored = {split: np.column_stack([value["h"], common_scale[split]])
                    for split, value in embedded.items()}
        readout, choice = select_ridge(
            restored["train"], labels["train"], restored["validation"],
            labels["validation"], alphas)
        add_predictions(f"{name} [h + historical common scale]",
                        {split: readout.predict(x) for split, x in restored.items()}, choice)
        # Diagnostics use a fixed validation subset, never a test-selected subset.
        rng = np.random.default_rng(seed)
        dates = tables["validation"]["date"].drop_duplicates().to_numpy()
        selected_dates = rng.choice(dates, min(len(dates), 64), replace=False)
        indices = np.flatnonzero(tables["validation"]["date"].isin(selected_dates).to_numpy())
        diagnostics[name] = {
            "split": "validation", "rows": len(indices), "complete_cross_section_dates": len(selected_dates),
            **{kind: describe_features(torch.from_numpy(
                embedded["validation"][kind][indices]), seed=seed)
               for kind in ["h", "z", "normalized_z"]},
        }
        scale_probes = {}
        scale_truth = common_scale["validation"].ravel()
        for kind in ["h", "z", "normalized_z"]:
            probe, choice = select_ridge(
                embedded["train"][kind], common_scale["train"].ravel(),
                embedded["validation"][kind], scale_truth, alphas)
            mse = float(np.mean((probe.predict(embedded["validation"][kind]) - scale_truth) ** 2))
            variance = float(np.var(scale_truth))
            scale_probes[kind] = {"validation_log_mse": mse,
                                 "validation_r2": 1.0 - mse / variance if variance > 0 else None,
                                 **choice}
        diagnostics[name]["historical_common_scale_probes"] = scale_probes
        representations = probe_representations(embedded)
        historical_retention[name] = {}
        for target, truths in historical_targets.items():
            historical_retention[name][target] = {}
            for kind, values in representations.items():
                probe, choice = select_ridge(values["train"], truths["train"],
                                                values["validation"], truths["validation"], alphas)
                scores = {}
                for split in evaluation_splits:
                    mse = float(np.mean((probe.predict(values[split]) - truths[split]) ** 2))
                    variance = float(np.var(truths[split]))
                    scores[split] = {"mse": mse, "r2": 1 - mse / variance if variance > 0 else None}
                historical_retention[name][target][kind] = {"scores": scores, "selected_alpha": choice["selected_alpha"]}
        extra_forecasts[name] = {}
        for kind in ("h_norm", "z_norm", "normalized_h"):
            values = representations[kind]
            readout, choice = select_ridge(values["train"], labels["train"],
                                            values["validation"], labels["validation"], alphas)
            extra_forecasts[name][kind] = {"selected_alpha": choice["selected_alpha"],
                "scores": {split: risk_scores(split, readout.predict(values[split])) for split in evaluation_splits}}
        if windows:
            for group, window in enumerate(windows, 1):
                masked_embeddings = {split: _embed(model, masked_array(split, group), target_device)
                                     for split in evaluation_splits}
                for kind, readout in forecast_readouts.items():
                    label = f"{name} [{kind}]"
                    masked_forecasts.setdefault(label, {})[str(window)] = {
                        split: risk_scores(split, readout.predict(values[kind]))
                        for split, values in masked_embeddings.items()}
        raw_subset = torch.from_numpy(tables["validation"].iloc[indices][columns].to_numpy(dtype=np.float32))
        transformed_response = {}
        for amplitude in [0.5, 2.0]:
            transformed = apply_common_scale(
                raw_subset, torch.full((len(indices),), math.log(amplitude)),
                columns, metadata["feature_scaling_rules"])
            scaled_x = standardize(pd.DataFrame(transformed.numpy(), columns=columns), scaler)
            scaled = _embed(model, clean_input(torch.from_numpy(scaled_x), windows).numpy(), target_device)
            transformed_response[str(amplitude)] = {
                kind: scale_response(embedded["validation"][kind][indices], scaled[kind])
                for kind in ["h", "z", "normalized_z"]
            }
        diagnostics[name]["historical_amplitude_response"] = {
            "factors": transformed_response,
            "interpretation": "Exact past-feature transformation with fixed preprocessing; future outcomes are not transformed.",
        }
        # The same randomized independent pairs for every model; a shared-view
        # control is not evaluated on trivially identical views.
        date_ids = torch.from_numpy(tables["validation"].iloc[indices]["date"].factorize(sort=True)[0])
        a, b, _ = paired_views(raw_subset, date_ids, columns, metadata["feature_scaling_rules"],
                               scaler, "common_scale", log_scale_bound=config["augmentation"]["scale_log_bound"],
                               generator=torch.Generator().manual_seed(seed))
        pairs = {"scale": (clean_input(a, windows), clean_input(b, windows))}
        if windows:
            a_ids, b_ids = mask_schedule(seed, 0, len(indices), config["augmentation"]["mask_clean_probability"])
            pairs["mask"] = paired_masks(torch.from_numpy(arrays["validation"][indices]), a_ids, b_ids,
                                          columns, windows, "independent_mask")
        alignment = {}
        for pair_name, (first, second) in pairs.items():
            left, right = _embed(model, first.numpy(), target_device), _embed(model, second.numpy(), target_device)
            alignment[pair_name] = {}
            for kind in ("h", "z", "normalized_z"):
                a, b = left[kind], right[kind]
                na = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
                nb = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
                alignment[pair_name][kind] = {"raw_squared_distance": float(np.mean(np.sum((a-b)**2, axis=1))),
                    "normalized_squared_distance": float(np.mean(np.sum((na-nb)**2, axis=1)))}
        diagnostics[name]["positive_pair_alignment"] = alignment

    random_model = TabularSSLModel(input_dim=model_input_dim(columns, config), **config["model"]).to(target_device)
    evaluate_encoder("Random encoder", random_model)
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        model, source = _load_encoder(run_dir, config, metadata, scaler, data_hash,
                                      target_device, smoke)
        name = f"{source['method']}/{source['augmentation']}"
        sources[name] = source
        evaluate_encoder(name, model)

    metrics, date_losses, prediction_frames = {}, {}, []
    highlight = config["data"]["highlight"]
    for name, values in predictions.items():
        metrics[name], date_losses[name] = {}, {}
        for split in ["validation", *([] if smoke else ["test"])]:
            score, per_date = risk_metrics(tables[split], values[split])
            selected_rows = tables[split]["industry"] == highlight
            score["highlight_industry"] = highlight
            score["highlight_log_mse"] = float(np.mean((
                values[split][selected_rows] - labels[split][selected_rows]) ** 2
            )) if selected_rows.any() else None
            metrics[name][split] = score
            date_losses[name][split] = per_date
            frame = tables[split][["date", "industry", "target_end_date", "target_log_vol"]].copy()
            frame["model"] = name
            frame["prediction_log_vol"] = values[split]
            frame["split"] = split
            prediction_frames.append(frame)
    evaluation_split = "validation" if smoke else "test"
    bootstrap_config = config.get("evaluation", {})
    intervals = {}
    augmentation_intervals = {}
    masking_intervals = {}
    if not smoke:
        reference = date_losses["Raw-feature ridge"][evaluation_split]
        for name in metrics:
            comparison = date_losses[name][evaluation_split]
            if not comparison["date"].equals(reference["date"]):
                raise ValueError("Paired confidence intervals require identical evaluation dates.")
            intervals[name] = {
                metric: paired_date_block_interval(
                    comparison[metric].to_numpy(), reference[metric].to_numpy(),
                    block_days=bootstrap_config.get("bootstrap_block_days", config["data"]["horizon"]),
                    resamples=bootstrap_config.get("bootstrap_resamples", 500), seed=seed)
                for metric in ["absolute_log_mse", "common_log_mse", "relative_log_mse"]
            }
        for augmented_condition, control_condition, destination_intervals in [
            ("common_scale", "reference", augmentation_intervals),
            ("independent_mask", "shared_mask", masking_intervals),
        ]:
            for method in ["infonce", "vicreg"]:
                for kind in ["h", "z", "normalized_z"]:
                    augmented = f"{method}/{augmented_condition} [{kind}]"
                    control = f"{method}/{control_condition} [{kind}]"
                    if augmented not in date_losses or control not in date_losses:
                        continue
                    a = date_losses[augmented]["test"]
                    b = date_losses[control]["test"]
                    if not a["date"].equals(b["date"]):
                        raise ValueError("Augmentation contrasts must have identical test dates.")
                    destination_intervals[f"{method} [{kind}]"] = {
                        metric: {
                            f"block_{block}": paired_date_block_interval(
                                a[metric].to_numpy(), b[metric].to_numpy(), block_days=block,
                                resamples=bootstrap_config.get("bootstrap_resamples", 500), seed=seed)
                            for block in [20, 60]
                        } for metric in ["absolute_log_mse", "common_log_mse", "relative_log_mse"]
                    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    prefix = "smoke_" if smoke else ""
    prediction_path = destination / f"{prefix}predictions.csv.gz"
    figure_path = destination / f"{prefix}key_figure.png"
    summary_path = destination / f"{prefix}summary.json"
    diagnostic_paths = _save_representation_diagnostics(diagnostics, destination, prefix)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        prediction_path, index=False, compression={"method": "gzip", "mtime": 0})
    summary = {
        "kind": "engineering_smoke_validation_only" if smoke else "fixed_budget_forecasting_evaluation",
        "seed": seed, "device": str(target_device), "smoke": smoke,
        "evaluation_splits": ["validation"] if smoke else ["validation", "test"],
        "primary_metric": "equal-date mean squared error of future log sample volatility",
        "common_relative_interpretation": "Descriptive equal-industry decomposition, not causal factors or portfolio covariance risk.",
        "data_panel_sha256": data_hash, "config_sha256": canonical_hash(config),
        "validation_selections": selections, "metrics": metrics,
        "paired_test_loss_intervals_vs_raw_ridge": intervals,
        "paired_augmentation_test_loss_intervals": augmentation_intervals,
        "paired_masking_test_loss_intervals": masking_intervals,
        "augmentation_contrast": "common_scale minus reference within objective and representation; negative favors common_scale",
        "masking_contrast": "independent_mask minus shared_mask within objective and representation; negative favors independent_mask",
        "historical_retention_probes": historical_retention,
        "norm_and_direction_forecasting_probes": extra_forecasts,
        "masked_input_forecast_metrics": masked_forecasts,
        "masked_input_protocol": "Train and select probes on clean inputs, then evaluate the unchanged readout under fixed missing-lookback groups. Raw baselines use standardized mean imputation; SSL models also see group indicators.",
        "interval_limitation": "Approximate paired date-block intervals; persistence can exceed the target horizon. Smoke reports no inferential intervals.",
        "validation_feature_diagnostics": diagnostics, "checkpoint_sources": sources,
        "artifact_paths": {"summary": str(summary_path), "predictions": str(prediction_path),
                           "key_figure": str(figure_path), **diagnostic_paths},
        "limitations": [
            "Future sample volatility is a noisy realized outcome, not observed conditional volatility.",
            "Effective rank and feature variance alone do not establish retention of useful information.",
            "One seed measures no between-seed uncertainty; date-block intervals address sampling variation only.",
        ],
    }
    _save_figure(metrics, evaluation_split, figure_path)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
