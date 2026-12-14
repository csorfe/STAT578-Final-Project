"""Export the report's main evaluation tables as CSV, without needing LaTeX."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
METRICS = ("absolute_log_mse", "common_log_mse", "relative_log_mse", "rank_ic")
METHODS = ("infonce", "vicreg")
FAMILIES = (("Amplitude", "reference", "common_scale", "scale"),
            ("Masking", "shared_mask", "independent_mask", "mask"))


def pairs():
    for family, shared, independent, alignment in FAMILIES:
        for method in METHODS:
            for condition, pair in ((shared, "Shared"), (independent, "Independent")):
                yield family, method, pair, f"{method}/{condition}", alignment


def write(directory, filename, header, rows):
    with (directory / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    main = json.loads((OUT / "extended_full" / "evaluation" / "summary.json").read_text())
    supplemental = json.loads((OUT / "extended_supplemental" / "baseline_summary.json").read_text())
    if (main["config_sha256"] != supplemental["config_sha256"] or
            main["data_panel_sha256"] != supplemental["panel_sha256"]):
        raise ValueError("Main and supplemental results must use the same data and configuration.")
    directory = OUT / "report_values"
    directory.mkdir(parents=True, exist_ok=True)
    metrics, other = main["metrics"], supplemental["metrics"]
    keys = ("Historical volatility (20d)", "Industry training mean", "Historical common scale only",
            "Raw-feature ridge", "Raw-feature boosted trees", "Random encoder [h]")
    extra = ("20-day anchor-only ridge", "Validation-tuned boosted trees", "Supervised MLP",
             "Mask-aware ridge", "Mask-aware tuned boosted trees", "Mask-aware supervised MLP",
             "GARCH(1,1) plug-in", "GARCH(1,1) calibrated")
    read = lambda m: [m[k] for k in METRICS]
    baselines = [[key, *read(metrics[key]["test"])] for key in keys]
    baselines += [[key, *read(other[key]["clean"]["test"])] for key in extra]
    write(directory, "baselines.csv", ["baseline", *METRICS], baselines)

    forecasts, geometry, historical = [], [], []
    for family, method, pair, name, aug in pairs():
        for rep in ("h", "z"):
            forecasts.append([family, method, pair, rep,
                              *read(metrics[f"{name} [{rep}]"]["test"])])
            for target, probes in main["historical_retention_probes"][name].items():
                historical.append([family, method, pair, rep, target,
                                   probes[rep]["scores"]["test"]["r2"]])
        info = main["validation_feature_diagnostics"][name]
        h, z = info["h"], info["z"]
        align = info["positive_pair_alignment"][aug]["z"]
        geometry.append([family, method, pair, h["effective_rank_cov"], z["effective_rank_cov"],
                         h["raw_std_mean"], z["raw_std_mean"], align["raw_squared_distance"],
                         align["normalized_squared_distance"],
                         z["uniformity_log_mean_exp_neg_two_squared_distance"]])
    write(directory, "clean_ssl.csv", ["family", "objective", "pair", "representation", *METRICS], forecasts)
    write(directory, "historical_retention.csv",
          ["family", "objective", "pair", "representation", "target", "test_r2"], historical)
    write(directory, "geometry.csv", ["family", "objective", "pair", "effective_rank_h",
          "effective_rank_z", "mean_coordinate_sd_h", "mean_coordinate_sd_z",
          "raw_alignment_z", "unit_alignment_z", "uniformity_z"], geometry)

    masks = []
    for method in METHODS:
        for condition in ("shared_mask", "independent_mask"):
            key = f"{method}/{condition} [h]"
            stress = main["masked_input_forecast_metrics"][key]
            masks.append([key, metrics[key]["test"]["absolute_log_mse"],
                          stress["5"]["test"]["absolute_log_mse"],
                          stress["60"]["test"]["absolute_log_mse"]])
    for key in ("Raw-feature ridge", "20-day anchor-only ridge", "Mask-aware ridge",
                "Mask-aware tuned boosted trees", "Mask-aware supervised MLP"):
        masks.append([key, *[other[key][c]["test"]["absolute_log_mse"]
                            for c in ("clean", "hide5", "hide60")]])
    write(directory, "mask_robustness.csv", ["model", "clean", "hide5", "hide60"], masks)
    print(f"Report values saved to {directory}")


if __name__ == "__main__":
    main()
