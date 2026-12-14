"""Run validation-selected frozen probes and tabular forecasting baselines."""

import argparse
from pathlib import Path

from risk_ssl.evaluation import evaluate_runs
from risk_ssl.configuration import load_config, parse_seed, seed_output_directory
from risk_ssl.masking import mask_windows

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.json")
    parser.add_argument("--seed", type=parse_seed, help="Must match the seed used to train the checkpoints.")
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.seed)
    destination = args.output_dir or seed_output_directory(
        ROOT, "masking_evaluation" if mask_windows(config) else "evaluation", config["seed"])
    summary = evaluate_runs(args.config, args.run_dir, destination,
                            device=args.device, smoke=args.smoke, seed=config["seed"])
    print(f"Evaluation splits: {', '.join(summary['evaluation_splits'])}")
    print(f"Summary: {summary['artifact_paths']['summary']}")
    print(f"Key figure: {summary['artifact_paths']['key_figure']}")


if __name__ == "__main__":
    main()
