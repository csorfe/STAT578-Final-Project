"""Run one resumable course-method financial SSL experiment."""

import argparse
import json
from pathlib import Path

from risk_ssl.training import ROOT, run_training
from risk_ssl.configuration import load_config, parse_seed, seed_output_directory
from risk_ssl.masking import MASK_CONDITIONS, SCALE_CONDITIONS, mask_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=parse_seed, help="Override the configuration seed.")
    parser.add_argument("--method", choices=["infonce", "vicreg"], required=True)
    parser.add_argument("--augmentation", choices=[*SCALE_CONDITIONS, *MASK_CONDITIONS], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    args.config = args.config or ROOT / "configs" / ("masking_100.json" if args.augmentation in MASK_CONDITIONS else "base.json")
    config = load_config(args.config, args.seed)
    prefix = "masking_" if mask_windows(config) else ""
    directory = args.run_dir or seed_output_directory(ROOT, prefix + ("smoke" if args.smoke else "runs"), config["seed"]) / (
        f"{args.method}_{args.augmentation}")
    summary = run_training(args.config, args.method, args.augmentation, directory,
                           device=args.device, smoke=args.smoke, resume=args.resume, seed=config["seed"])
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
