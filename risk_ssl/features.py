"""Past-only tabular features and explicitly forward-looking outcome windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_panel(returns: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    windows = cfg["windows"]
    horizon = cfg["horizon"]
    if not windows or any(w < 2 for w in windows) or horizon < 2:
        raise ValueError("Lookback windows and forecast horizon must be >= 2.")
    if 20 not in windows:
        raise ValueError("The common/relative context currently requires a 20-day lookback.")
    boundaries = [pd.Timestamp(cfg[k]) for k in
                  ["start", "train_end", "validation_end", "test_end"]]
    if not all(a < b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Split boundaries must be strictly ordered.")
    if pd.Timestamp(cfg["end"]) != boundaries[-1]:
        raise ValueError("end and test_end must agree.")

    # At date t, reversed rolling on returns shifted by -1 uses t+1,...,t+H.
    future_vol = returns.shift(-1).iloc[::-1].rolling(
        horizon, min_periods=horizon
    ).std(ddof=1).iloc[::-1]
    target_log = np.log(future_vol.where(future_vol > 0))
    future_complete = target_log.notna().all(axis=1)
    common_future = target_log.mean(axis=1).where(future_complete)
    target_end = pd.Series(returns.index, index=returns.index).shift(-horizon)
    historical_vol = returns.rolling(20, min_periods=20).std(ddof=1)
    historical_log = np.log(historical_vol.where(historical_vol > 0))
    common_past = historical_log.mean(axis=1).where(historical_log.notna().all(axis=1))

    features = {}
    rules = {}
    for window in windows:
        roll = returns.rolling(window, min_periods=window)
        for prefix, value in [
            ("mean_return", roll.mean()),
            ("vol", roll.std(ddof=1)),
            ("mean_abs_return", returns.abs().rolling(window, min_periods=window).mean()),
        ]:
            name = f"{prefix}_{window}"
            features[name] = value
            rules[name] = {"under_common_positive_return_scaling": "multiply_by_a"}
    feature_names = [*features, "common_log_vol_20", "relative_log_vol_20"]
    rules["common_log_vol_20"] = {"under_common_positive_return_scaling": "add_log_a"}
    rules["relative_log_vol_20"] = {"under_common_positive_return_scaling": "unchanged"}
    chunks = []
    for industry in returns:
        row = pd.DataFrame({k: value[industry] for k, value in features.items()})
        row["common_log_vol_20"] = common_past
        row["relative_log_vol_20"] = historical_log[industry] - common_past
        row["industry"] = industry
        row["target_end_date"] = target_end
        row["target_vol"] = future_vol[industry]
        row["target_log_vol"] = target_log[industry]
        row["target_common_log_vol"] = common_future
        row["target_relative_log_vol"] = target_log[industry] - common_future
        chunks.append(row.reset_index())
    panel = pd.concat(chunks, ignore_index=True)
    valid = panel[feature_names + [
        "target_vol", "target_log_vol", "target_common_log_vol",
        "target_relative_log_vol", "target_end_date",
    ]].notna().all(axis=1)
    # Keep a complete fixed-universe cross-section, rather than changing its mean.
    complete_dates = panel.loc[valid].groupby("date").size()
    complete_dates = complete_dates.index[complete_dates == len(returns.columns)]
    panel = panel[valid & panel["date"].isin(complete_dates)].copy()
    panel = panel[panel["date"].between(cfg["start"], cfg["end"])].copy()
    panel["split"] = ""
    ranges = [
        ("train", boundaries[0], boundaries[1]),
        ("validation", boundaries[1] + pd.Timedelta(days=1), boundaries[2]),
        ("test", boundaries[2] + pd.Timedelta(days=1), boundaries[3]),
    ]
    for name, start, end in ranges:
        keep = panel["date"].between(start, end) & (panel["target_end_date"] <= end)
        panel.loc[keep, "split"] = name
    purged_rows = int((panel["split"] == "").sum())
    panel = panel[panel["split"] != ""].sort_values(["date", "industry"]).reset_index(drop=True)
    if panel.empty:
        raise ValueError("No complete observations survive the selected windows and splits.")
    if not np.isfinite(panel[feature_names + ["target_log_vol"]].to_numpy()).all():
        raise ValueError("The feature table contains nonfinite numeric values.")
    summary = {}
    for name, _, _ in ranges:
        subset = panel[panel["split"] == name]
        if subset.empty:
            raise ValueError(f"The {name} split is empty.")
        summary[name] = {
            "rows": len(subset),
            "dates": subset["date"].nunique(),
            "first_date": str(subset["date"].min().date()),
            "last_date": str(subset["date"].max().date()),
            "last_target_date": str(subset["target_end_date"].max().date()),
        }
    metadata = {
        "feature_columns": feature_names,
        "feature_scaling_rules": rules,
        "target": "log sample standard deviation of next-H daily returns, ddof=1",
        "horizon_trading_days": horizon,
        "lookback_trading_days": max(windows),
        "target_units": "log decimal DAILY volatility, estimated over the future window",
        "common_target": "equal-industry mean of future log volatilities; not portfolio volatility",
        "relative_target": "future log volatility minus its same-date cross-sectional mean",
        "complete_cross_section": True,
        "industry_id_in_features": False,
        "rows_purged_at_split_boundaries": purged_rows,
        "splits": summary,
        "config": cfg,
    }
    return panel, metadata


def fit_standardizer(panel: pd.DataFrame, features: list[str]) -> dict:
    train = panel.loc[panel["split"] == "train", features]
    if train.empty:
        raise ValueError("Training rows are required to fit preprocessing.")
    mean = train.mean()
    scale = train.std(ddof=0).replace(0, 1.0)
    return {"fit_split": "train", "features": features,
            "mean": mean.to_dict(), "scale": scale.to_dict()}


def standardize(panel: pd.DataFrame, state: dict) -> np.ndarray:
    names = state["features"]
    mean = np.array([state["mean"][name] for name in names])
    scale = np.array([state["scale"][name] for name in names])
    return ((panel[names].to_numpy(dtype=np.float64) - mean) / scale).astype(np.float32)
