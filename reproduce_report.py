"""Reproduce the report's numerical experiments and figures without LaTeX."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SUITE = OUT / "extended_full"
SUPPLEMENT = OUT / "extended_supplemental"
FOLLOWUPS = OUT / "followups"


def run(*args, log: Path | None = None):
    command = [sys.executable, "-u", *map(str, args)]
    print(f"\n>>> {' '.join(map(str, args))}", flush=True)
    if log is None:
        subprocess.run(command, cwd=ROOT, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
            for line in p.stdout:
                f.write(line)
                print(line, end="", flush=True)
            if p.wait() != 0:
                raise subprocess.CalledProcessError(p.returncode, command)


def verify_repeat():
    """Optional fresh second training run; compare learned tensors and predictions."""
    import pandas as pd
    import torch

    repeat = OUT / "repeat_extended_full"
    run("run_experiments.py", "--suite", "extended", "--device", "cpu",
        "--seed", 578, "--output-dir", repeat, "--resume")
    comparison = {}
    for path in sorted((SUITE / "runs").glob("*/last.pt")):
        arm = path.parent.name
        first = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        second = torch.load(repeat / "runs" / arm / "last.pt", map_location="cpu",
                            weights_only=True)["model_state_dict"]
        comparison[arm] = max(float((first[k] - second[k]).abs().max()) for k in first)
    a = pd.read_csv(SUITE / "evaluation" / "predictions.csv.gz")
    b = pd.read_csv(repeat / "evaluation" / "predictions.csv.gz")
    if not a.drop(columns="prediction_log_vol").equals(b.drop(columns="prediction_log_vol")):
        raise ValueError("Repeated evaluation rows differ.")
    prediction_diff = float((a.prediction_log_vol - b.prediction_log_vol).abs().max())
    report = {"max_model_tensor_difference_by_run": comparison,
              "max_prediction_difference": prediction_diff,
              "exact_match": len(comparison) == 8 and max(comparison.values()) == 0
                             and prediction_diff == 0}
    (OUT / "repeat_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Check the eight small engineering runs; no test report.")
    mode.add_argument("--render-only", action="store_true", help="Regenerate figures and CSVs from completed main results.")
    p.add_argument("--verify-repeat", action="store_true", help="Also independently rerun the eight main training experiments.")
    args = p.parse_args()
    if args.verify_repeat and (args.smoke or args.render_only):
        p.error("--verify-repeat requires the full workflow.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        run("run_experiments.py", "--suite", "extended", "--device", "cpu",
            "--seed", 578, "--smoke", "--resume")
        return
    if not args.render_only:
        run("run_experiments.py", "--suite", "extended", "--device", "cpu",
            "--seed", 578, "--resume")
        run("evaluate_supplemental.py", "--config", ROOT / "configs" / "masking_100.json",
            "--suite", SUITE, "--output", SUPPLEMENT, "--phase", "all", "--mlp-epochs", 100)
        run("evaluate_historical_baselines.py")
        run("evaluate_scale_sensitivity.py", "--run-directory", SUITE, "--device", "cpu")
    run("make_report_figures.py", "--output-dir", OUT / "figures")
    run("export_report_values.py")
    if not args.render_only:
        FOLLOWUPS.mkdir(parents=True, exist_ok=True)
        for script in ("deep_audit_checks.py", "deep_diagnostics.py",
                       "extra_mechanism_probes.py", "extra_theoretical_checks.py",
                       "prototype_section46_objectives.py"):
            run(ROOT / "followups" / script,
                log=FOLLOWUPS / (Path(script).stem + ".log"))
    if args.verify_repeat:
        verify_repeat()
    print(f"Numerical results: {OUT}\nReport figures: {OUT / 'figures'}")


if __name__ == "__main__":
    main()
