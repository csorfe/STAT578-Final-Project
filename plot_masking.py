"""Report figures from the saved masking evaluation and geometry histories."""

from __future__ import annotations

import argparse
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


MODELS = ("infonce/shared_mask", "infonce/independent_mask",
          "vicreg/shared_mask", "vicreg/independent_mask")
LABELS = ("InfoNCE shared", "InfoNCE independent", "VICReg shared", "VICReg independent")
COLORS = ("#4275a8", "#8fb7dc", "#a35d37", "#e2aa79")


def plot_results(run_directory: Path, smoke: bool = False) -> list[Path]:
    directory = run_directory / "evaluation"
    prefix = "smoke_" if smoke else ""
    summary = json.loads((directory / f"{prefix}summary.json").read_text())
    split = "validation" if smoke else "test"
    qualifier = "Engineering smoke — validation only" if smoke else "Test set — seed " + str(summary["seed"])
    paths = []
    def save(fig, filename):
        path = directory / f"{prefix}{filename}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    models = [(name, label, color) for name, label, color in zip(MODELS, LABELS, COLORS)
              if f"{name} [h]" in summary["metrics"]]
    if not models:
        raise ValueError("No masking runs in the evaluation summary.")
    x = np.arange(len(models))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    keys = ["absolute_log_mse", "common_log_mse", "relative_log_mse"]
    for row, kind in enumerate(("h", "z")):
        for axis, metric, title in zip(axes[row], keys, ("Absolute error", "Common component", "Relative component")):
            scores = [summary["metrics"][f"{name} [{kind}]"][split][metric] for name, _, _ in models]
            axis.bar(x, scores, color=[color for _, _, color in models])
            axis.set_title(f"{kind}: {title}")
            axis.set_ylabel("Log-volatility MSE")
            axis.set_xticks(x, [label.replace(" ", "\n", 1) for _, label, _ in models], fontsize=8)
            axis.grid(axis="y", alpha=.25)
            axis.set_axisbelow(True)
    fig.suptitle(f"Clean-input volatility forecasts — {qualifier}")
    save(fig, "masking_clean_forecasts")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)
    for axis, kind in zip(axes, ("h", "z")):
        for i, (name, label, color) in enumerate(models):
            key = f"{name} [{kind}]"
            clean = summary["metrics"][key][split]["absolute_log_mse"]
            values = [clean, *[summary["masked_input_forecast_metrics"][key][window][split]["absolute_log_mse"]
                                for window in ("5", "60")]]
            axis.plot(range(3), values, marker="o", label=label, color=color,
                      linestyle="--" if "shared" in name else "-")
        axis.set_xticks(range(3), ["Clean", "Hide 5-day", "Hide 60-day"])
        axis.set_title(f"Frozen probe on {kind}")
        axis.set_ylabel("Absolute log-MSE")
        axis.grid(alpha=.25)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Robustness of the unchanged clean-input probe — {qualifier}")
    save(fig, "masking_robustness")

    targets = [("common_log_vol_20", "Common 20d"), ("relative_log_vol_20", "Relative 20d"),
               ("log_vol_5", "Log vol 5d"), ("log_vol_60", "Log vol 60d"),
               ("log_vol_5_minus_60", "Log vol 5d − 60d")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    for axis, kind in zip(axes, ("h", "z")):
        for i, (name, label, color) in enumerate(models):
            probes = summary["historical_retention_probes"][name]
            values = [probes[key][kind]["scores"][split]["r2"] for key, _ in targets]
            axis.bar(np.arange(len(targets)) + (i - (len(models)-1)/2)*.18, values, width=.18,
                     label=label, color=color)
        axis.axhline(0, color="gray", linewidth=.8)
        axis.set_xticks(range(len(targets)), [label for _, label in targets], rotation=25, ha="right")
        axis.set_title(f"Historical reconstruction from {kind}")
        axis.set_ylabel("R²")
        axis.grid(axis="y", alpha=.25)
        axis.set_axisbelow(True)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Financial information accessible to linear probes — {qualifier}")
    save(fig, "masking_historical_retention")

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    diagnostics = [
        ("Mask alignment", lambda report: report["alignment"]["mask"]["normalized_squared_distance"]),
        ("Uniformity", lambda report: report["uniformity_log_mean_exp_neg_two_squared_distance"]),
        ("Effective rank", lambda report: report["effective_rank_cov"]),
        ("Normalized coordinate SD", lambda report: report["normalized_std_mean"]),
    ]
    for name, label, color in models:
        checkpoint = Path(summary["checkpoint_sources"][name]["checkpoint"])
        history = json.loads((checkpoint.parent / "geometry_history.json").read_text())["snapshots"]
        for row, kind in enumerate(("h", "z")):
            for axis, (title, lookup) in zip(axes[row], diagnostics):
                axis.plot([record["global_step"] if smoke else record["epoch"] for record in history],
                          [lookup(record[kind]) for record in history], marker="o", markersize=2.5,
                          label=label, color=color, linestyle="--" if "shared" in name else "-")
                axis.set_title(f"{kind}: {title}")
                axis.set_xlabel("Optimizer step" if smoke else "Epoch")
                axis.grid(alpha=.25)
    fig.legend(*axes[1, -1].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Representation diagnostics on the same fixed training subset")
    save(fig, "masking_geometry_history")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, default=ROOT / "outputs" / "masking_full")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for path in plot_results(args.run_directory, args.smoke):
        print(path)
