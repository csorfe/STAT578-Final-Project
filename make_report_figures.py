"""Build matched-budget report figures from completed evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "outputs" / ".cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILIES = (("scale", "Amplitude", "reference", "common_scale"),
            ("mask", "Lookback masking", "shared_mask", "independent_mask"))
METHODS = (("infonce", "InfoNCE", "#2166ac"), ("vicreg", "VICReg", "#bf6125"))
LABELS = ["Common 20d", "Relative 20d", "Log vol 5d", "Log vol 60d", "Log vol 5d − 60d"]
HISTORICAL = ["common_log_vol_20", "relative_log_vol_20", "log_vol_5", "log_vol_60", "log_vol_5_minus_60"]
COMPONENTS = (("absolute_log_mse", "Absolute", "#222222", "D"),
              ("common_log_mse", "Common", "#2166ac", "o"),
              ("relative_log_mse", "Relative", "#bf6125", "s"))

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
                     "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def models(family):
    _, _, shared, independent = family
    for method, label, color in METHODS:
        for condition, pair in ((shared, "shared"), (independent, "indep.")):
            yield f"{method}/{condition}", f"{label} {pair}", color, pair == "shared"


def finish(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{ext}", dpi=180, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def grid(axis, which="y"):
    axis.grid(axis=which, alpha=.22, linewidth=.6)
    axis.set_axisbelow(True)


def legend_below(fig, axis, ncol=4):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol, frameon=False)


def clean_name(name):
    return name.replace("infonce/", "InfoNCE ").replace("vicreg/", "VICReg ")


def verify_protocol(summary, run_dir):
    if summary.get("smoke") or summary.get("seed") != 578:
        raise ValueError("Expected the full seed-578 evaluation.")
    expected = {name for family in FAMILIES for name, *_ in models(family)}
    if set(summary["checkpoint_sources"]) != expected:
        raise ValueError("All eight completed arms are required for the report figures.")
    for name in sorted(expected):
        method, condition = name.split("/")
        run = run_dir / "runs" / f"{method}_{condition}_seed{summary['seed']}"
        manifest = json.loads((run / "manifest.json").read_text())
        result = json.loads((run / "summary.json").read_text())
        if not result["complete"] or manifest["training"]["epochs"] != 100 or manifest["model_config"]["input_dim"] != 13:
            raise ValueError(f"Unmatched training settings: {name}")


def trajectories(summary, run_dir, directory):
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4), constrained_layout=True)
    for row, family in enumerate(FAMILIES):
        key, title, *_ = family
        for name, label, color, shared in models(family):
            method, condition = name.split("/")
            history = json.loads((run_dir / "runs" / f"{method}_{condition}_seed{summary['seed']}" /
                                  "geometry_history.json").read_text())["snapshots"]
            epochs = [s["epoch"] for s in history]
            series = ([max(s["z"]["alignment"][key]["normalized_squared_distance"], 1e-12) for s in history],
                      [s["z"]["uniformity_log_mean_exp_neg_two_squared_distance"] for s in history],
                      [s["h"]["effective_rank_cov"] for s in history],
                      [s["z"]["effective_rank_cov"] for s in history])
            for axis, values in zip(axes[row], series):
                axis.plot(epochs, values, c=color, ls="--" if shared else "-", marker="o", ms=2.5,
                          lw=1.5, label=label)
        for j, (axis, label) in enumerate(zip(axes[row], ("Alignment of z", "Uniformity of z", "Effective rank of h", "Effective rank of z"))):
            if j == 0:
                axis.set_yscale("log")
                axis.set_ylabel(title, fontweight="bold")
            if row == 0:
                axis.set_title(label)
            axis.set_xlabel("Epoch")
            axis.set_xticks([0,25,50,75,100])
            grid(axis)
    legend_below(fig, axes[0, 0])
    finish(fig, directory, "geometry_dynamics")


def spectrum(summary, directory):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), constrained_layout=True, sharey=True)
    for row, family in enumerate(FAMILIES):
        for col, kind in enumerate(("h", "z")):
            axis = axes[row, col]
            for name, label, color, shared in models(family):
                values = np.asarray(summary["validation_feature_diagnostics"][name][kind]["raw_spectrum"]["covariance_eigenvalues"])
                axis.semilogy(np.arange(1, len(values)+1), np.maximum(values, 1e-14),
                              c=color, ls="--" if shared else "-", label=label, lw=1.5)
            axis.set_title(f"{family[1]}: {kind}")
            axis.set_xlabel("Eigenvalue index")
            if col == 0:
                axis.set_ylabel("Covariance eigenvalue (raw)")
            grid(axis)
    legend_below(fig, axes[0, 0])
    finish(fig, directory, "covariance_spectra")


def scale_response(summary, sensitivity, directory):
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 6.2), constrained_layout=True)
    factors = (.5, 1., 2.)
    for col, kind in enumerate(("h", "z")):
        axis = axes[0, col]
        axis.plot(factors, factors, ls=":", color="#777777", lw=1)
        axis.axhline(1, ls=":", color="#999999", lw=1)
        for name, label, color, shared in models(FAMILIES[0]):
            data = summary["validation_feature_diagnostics"][name]["historical_amplitude_response"]["factors"]
            values = [data["0.5"][kind]["mean_norm_ratio"], 1., data["2.0"][kind]["mean_norm_ratio"]]
            axis.plot(factors, values, marker="o", c=color, ls="--" if shared else "-", label=label, lw=1.6)
        axis.set_title(f"Embedding norm ratio: {kind}")
        axis.set_xlabel("Return-amplitude multiplier")
        axis.set_xticks(factors)
        grid(axis)
    keys = ("mean_common_log_forecast_change_per_log_scale", "relative_root_mean_square_change")
    titles = ("Common forecast response per log scale", "Relative forecast change (RMS)")
    for axis, key, title in zip(axes[1], keys, titles):
        for name, label, color, shared in models(FAMILIES[0]):
            values = [sensitivity["results"][name]["h"]["factors"][str(a)][key] for a in (.5, 2.)]
            axis.plot([.5, 2.], values, marker="o", c=color, ls="--" if shared else "-", label=label, lw=1.6)
        baseline = [sensitivity["results"]["Raw-feature ridge"]["raw"]["factors"][str(a)][key] for a in (.5, 2.)]
        axis.plot([.5, 2.], baseline, ls=":", marker="x", color="#444444", label="Raw ridge", lw=1.6)
        axis.set_title(title + " (h)")
        axis.set_xlabel("Return-amplitude multiplier")
        axis.set_xticks([.5, 2.])
        if key.startswith("mean_common"):
            axis.axhline(0, color="#aaaaaa", lw=.8)
        grid(axis)
    legend_below(fig, axes[1, 0], 5)
    finish(fig, directory, "scale_response")


def retention(summary, historical, directory):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), constrained_layout=True, sharey=True)
    anchor_q = historical["results"]["20-day anchor features"]["log_vol_5_minus_60"]["scores"]["test"]["r2"]
    for row, family in enumerate(FAMILIES):
        for col, kind in enumerate(("h", "z")):
            axis = axes[row, col]
            for i, (name, label, color, shared) in enumerate(models(family)):
                data = summary["historical_retention_probes"][name]
                values = [data[target][kind]["scores"]["test"]["r2"] for target in HISTORICAL]
                axis.bar(np.arange(len(values)) + (i-1.5)*.18, values, width=.17, color=color,
                         alpha=.42 if shared else .95, edgecolor=color, linewidth=.6, label=label)
            axis.set_xticks(np.arange(len(LABELS)), LABELS, rotation=17, ha="right")
            axis.set_title(f"{family[1]}: {kind}")
            axis.axhline(0, c="#777777", lw=.7)
            axis.hlines(anchor_q,3.62,4.38,color="#333333",ls=":",lw=1.8,label="Anchor-only $q$")
            axis.set_ylabel(r"Test $R^2$")
            grid(axis)
    legend_below(fig, axes[0, 0], 5)
    finish(fig, directory, "historical_retention")


def contrasts(summary, directory):
    contrasts = (summary["paired_augmentation_test_loss_intervals"], summary["paired_masking_test_loss_intervals"])
    labels = [f"{family[1]} / {label}" for family in FAMILIES for _, label, _ in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True, sharex=True, sharey=True)
    for axis, kind in zip(axes, ("h", "z")):
        for j, (metric, label, color, marker) in enumerate(COMPONENTS):
            y, x, low, high = [], [], [], []
            for idx, family_data in enumerate(contrasts):
                for jmethod, (method, _, _) in enumerate(METHODS):
                    report = family_data[f"{method} [{kind}]"][metric]["block_60"]
                    y.append(idx*2+jmethod+(j-1)*.21)
                    x.append(report["mean_difference"])
                    # Plot endpoint intervals directly rather than assuming a percentile CI contains the point.
                    low.append(report["ci_95"][0]); high.append(report["ci_95"][1])
            axis.hlines(y, low, high, color=color, lw=1.5)
            axis.scatter(x, y, color=color, marker=marker, s=28, label=label, zorder=3)
        axis.set_title(f"Frozen {kind} probe")
        axis.axvline(0, color="#777777", ls="--", lw=1)
        axis.set_xlabel("Independent − shared test log-MSE")
        axis.set_yticks(np.arange(4), labels)
        grid(axis, "x")
    axes[0].invert_yaxis()
    legend_below(fig, axes[0], 3)
    finish(fig, directory, "forecast_contrasts")


def mask_robustness(summary, directory, supplemental=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True, sharey=True)
    for axis, kind in zip(axes, ("h", "z")):
        for name, label, color, shared in models(FAMILIES[1]):
            key = f"{name} [{kind}]"
            values = [summary["metrics"][key]["test"]["absolute_log_mse"],
                      *[summary["masked_input_forecast_metrics"][key][window]["test"]["absolute_log_mse"] for window in ("5", "60")]]
            axis.plot(range(3), values, marker="o", lw=1.6, c=color, ls="--" if shared else "-", label=label)
        key = "Raw-feature ridge"
        raw = [summary["metrics"][key]["test"]["absolute_log_mse"], *[summary["masked_input_forecast_metrics"][key][window]["test"]["absolute_log_mse"] for window in ("5", "60")]]
        axis.plot(range(3), raw, ls=":", marker="x", color="#444444", label="Raw ridge")
        if supplemental:
            for label, values, marker in supplemental:
                axis.plot(range(3), values, ls="-.", marker=marker, color="#666666", lw=1.4, label=label)
        axis.set_xticks(range(3), ("Clean", "Hide 5d", "Hide 60d"))
        axis.set_title(f"Frozen {kind} probe")
        axis.set_ylabel("Test absolute log-MSE")
        grid(axis)
    legend_below(fig, axes[0], 4)
    finish(fig, directory, "mask_robustness")


def mask_component_retention(summary, historical, directory):
    """Small, direct figure for the key horizon-specific prediction signal."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), constrained_layout=True, sharey=True)
    anchor_q = historical["results"]["20-day anchor features"]["log_vol_5_minus_60"]["scores"]["test"]["r2"]
    for axis, family in zip(axes, FAMILIES):
        for j, (method, label, color) in enumerate(METHODS):
            shared, independent = family[2:]
            names = [f"{method}/{shared}", f"{method}/{independent}"]
            values = [summary["historical_retention_probes"][name]["log_vol_5_minus_60"]["h"]["scores"]["test"]["r2"] for name in names]
            axis.plot([0, 1], values, marker="o", color=color, lw=2, label=label)
        axis.axhline(0, color="#888888", lw=.8)
        axis.axhline(anchor_q, color="#666666", ls=":", lw=1.4, label="Anchor-only $q$")
        axis.set_xticks([0, 1], ["Shared", "Independent"])
        axis.set_ylabel(r"Test $R^2$ for $log\sigma_5-\log\sigma_{60}$")
        axis.set_title(family[1])
        grid(axis)
    legend_below(fig, axes[0], 3)
    finish(fig, directory, "horizon_contrast")


def mask_degradation(interval_file, directory):
    with interval_file.open() as handle:
        values = [row for row in csv.DictReader(handle)
                  if row["contrast_type"] == "difference-in-masking-degradation"
                  and row["metric"] == "absolute_log_mse" and int(row["block_days"]) == 60]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.1), constrained_layout=True, sharex=True, sharey=True)
    for axis, representation in zip(axes, ("h", "z")):
        for j, (method, label, color) in enumerate(METHODS):
            contrast = f"{method}/independent_mask [{representation}] − {method}/shared_mask [{representation}]"
            selected = [next(row for row in values if row["contrast"] == contrast and row["condition"] == condition)
                        for condition in ("hide5", "hide60")]
            pos = np.arange(2) + (j-.5)*.22
            axis.hlines(pos, [float(row["lower_95"]) for row in selected],
                        [float(row["upper_95"]) for row in selected], color=color, lw=1.8)
            axis.scatter([float(row["mean_difference"]) for row in selected], pos, color=color,
                         s=36, zorder=3, label=label)
        axis.axvline(0, color="#777777", ls="--", lw=1)
        axis.set_title(f"Frozen {representation} probe")
        axis.set_xlabel("Independent − shared masking degradation")
        axis.set_yticks([0, 1], ["Hide 5d", "Hide 60d"])
        grid(axis, "x")
    axes[0].invert_yaxis()
    legend_below(fig, axes[0], 2)
    finish(fig, directory, "mask_degradation_intervals")


def build(run_dir, directory, sensitivity_file, historical_file, supplemental_dir=None):
    summary = json.loads((run_dir / "evaluation" / "summary.json").read_text())
    sensitivity = json.loads(sensitivity_file.read_text())
    historical = json.loads(historical_file.read_text())
    verify_protocol(summary, run_dir)
    trajectories(summary, run_dir, directory)
    scale_response(summary, sensitivity, directory)
    retention(summary, historical, directory)
    supplemental = None
    if supplemental_dir:
        baselines = json.loads((supplemental_dir / "baseline_summary.json").read_text())["metrics"]
        supplemental = []
        for name, short, marker in (("20-day anchor-only ridge", "20d anchor ridge", "v"),
                                     ("Mask-aware ridge", "Mask-aware ridge", "s"),
                                     ("Mask-aware tuned boosted trees", "Mask-aware tree", "P")):
            v = [baselines[name][condition]["test"]["absolute_log_mse"] for condition in ("clean", "hide5", "hide60")]
            supplemental.append((short, v, marker))
    mask_robustness(summary, directory, supplemental)
    print(f"Report figures saved to {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, default=ROOT / "outputs" / "extended_full")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--scale-sensitivity", type=Path, default=ROOT / "outputs" / "extended_scale_sensitivity.json")
    parser.add_argument("--historical-baselines", type=Path, default=ROOT / "outputs" / "extended_historical_baselines.json")
    parser.add_argument("--supplemental-dir", type=Path, default=ROOT / "outputs" / "extended_supplemental")
    args = parser.parse_args()
    build(args.run_directory, args.output_dir, args.scale_sensitivity, args.historical_baselines, args.supplemental_dir)
