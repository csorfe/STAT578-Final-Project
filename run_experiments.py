"""One command to verify data, train a controlled SSL suite, and evaluate."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Set before importing torch or initializing any CUDA operation.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "outputs" / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parent / "outputs" / ".cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
from risk_ssl.configuration import load_config, parse_seed, seed_output_directory
from risk_ssl.masking import MASK_CONDITIONS, SCALE_CONDITIONS, mask_windows, clean_input


def command(*arguments: str) -> None:
    subprocess.run([sys.executable, "-u", *map(str, arguments)], cwd=ROOT, check=True)


def benchmark(cfg: dict, panel, scaler: dict, device: str, condition_count: int = 2) -> dict:
    """Time disposable train-only batches; never create an experimental checkpoint."""
    import numpy as np
    import torch
    from risk_ssl.features import standardize
    from risk_ssl.models import TabularSSLModel
    from risk_ssl.objectives import info_nce, vicreg
    from risk_ssl.training import seed_everything, select_device

    target_device = select_device(device)
    torch.set_num_threads(cfg["training"].get("cpu_threads", 1))
    seed_everything(cfg["seed"])
    batch_size = cfg["training"]["batch_size"]
    rows = panel.loc[panel["split"] == "train"].iloc[:batch_size]
    x = torch.from_numpy(standardize(rows, scaler)).to(target_device)
    x = clean_input(x, mask_windows(cfg))
    timings = {}
    for method in ["infonce", "vicreg"]:
        seed_everything(cfg["seed"])
        model = TabularSSLModel(input_dim=x.shape[1], **cfg["model"]).to(target_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"])
        durations = []
        for step in range(23):
            if target_device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            first, second = model(x)["z"], model(x)["z"]
            if method == "infonce":
                loss = info_nce(first, second, cfg["objectives"]["infonce_temperature"])
            else:
                loss, _ = vicreg(first, second, **cfg["objectives"]["vicreg"])
            loss.backward()
            optimizer.step()
            if target_device.type == "cuda":
                torch.cuda.synchronize()
            if step >= 3:
                durations.append(time.perf_counter() - start)
        seconds_per_step = float(np.median(durations))
        batches = math.ceil(int((panel["split"] == "train").sum()) / batch_size)
        timings[method] = {
            "median_seconds_per_batch": seconds_per_step,
            "estimated_minutes_per_full_run": seconds_per_step * batches * cfg["training"]["epochs"] / 60,
        }
    return {
        "device": str(target_device), "batch_size": len(rows), "timings": timings,
        "estimated_minutes_four_runs": 2 * sum(x["estimated_minutes_per_full_run"] for x in timings.values()),
        "estimated_minutes_selected_suite": condition_count * sum(x["estimated_minutes_per_full_run"] for x in timings.values()),
        "limitation": "Approximate compute-only estimate. Excludes data loading, augmentation, checkpoint I/O and evaluation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Default: base.json for amplitude, masking_100.json for masking/extended.")
    parser.add_argument("--suite", choices=["amplitude", "masking", "extended"], default="amplitude",
                        help="Original four amplitude runs, four 100-epoch masking runs, or all eight matched runs.")
    parser.add_argument("--seed", type=parse_seed, help="Override the config seed (default: 578 in base.json).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true", help="Tiny engineering run; validation only, no test evaluation.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs or resume interrupted checkpoints.")
    parser.add_argument("--preflight", action="store_true", help="Verify dependencies, data, device and tests, then exit.")
    parser.add_argument("--benchmark", action="store_true", help="Preflight plus a short train-only timing measurement, then exit.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.config = (args.config or ROOT / "configs" / (
        "base.json" if args.suite == "amplitude" else "masking_100.json")).resolve()
    cfg = load_config(args.config, args.seed)
    conditions = {"amplitude": SCALE_CONDITIONS, "masking": MASK_CONDITIONS,
                  "extended": (*SCALE_CONDITIONS, *MASK_CONDITIONS)}[args.suite]
    if args.suite != "amplitude" and not mask_windows(cfg):
        parser.error("Masking and extended suites require a configuration with mask_windows.")

    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import pandas as pd
    import sklearn
    import torch
    from risk_ssl.provenance import atomic_json, canonical_hash, load_verified_dataset
    from risk_ssl.training import select_device

    target_device = select_device(args.device)
    command(ROOT / "download_data.py", "--weighting", cfg["data"]["weighting"])
    metadata_path = ROOT / "data" / "processed" / "metadata.json"
    should_prepare = not metadata_path.exists()
    if not should_prepare:
        prepared = json.loads(metadata_path.read_text())
        should_prepare = prepared.get("schema_version") != 2 or prepared.get("data_config_sha256") != canonical_hash(cfg["data"])
    if should_prepare:
        command(ROOT / "prepare_data.py", "--config", args.config)
    # Hash failures are deliberately fatal; do not silently replace an audited dataset.
    panel, metadata, scaler = load_verified_dataset(ROOT, args.config)
    command("-m", "unittest", "discover", "-s", "tests", "-v")
    command(ROOT / "check_setup.py", "--config", args.config, "--seed", cfg["seed"])

    suite_prefix = "" if args.suite == "amplitude" else f"{args.suite}_"
    output = args.output_dir.resolve() if args.output_dir else seed_output_directory(
        ROOT, suite_prefix + ("smoke" if args.smoke else "full"), cfg["seed"])
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "config.json", cfg)
    report = {
        "seed": cfg["seed"], "device": str(target_device), "suite": args.suite,
        "cuda_available": torch.cuda.is_available(), "pytorch_cuda_build": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if target_device.type == "cuda" else None,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "config_sha256": canonical_hash(cfg), "data_fingerprint": metadata["data_fingerprint"],
        "splits": metadata["splits"], "smoke": args.smoke,
        "installed_packages": json.loads(subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=json"], text=True)),
    }
    if args.benchmark:
        report["benchmark"] = benchmark(cfg, panel, scaler, args.device, len(conditions))
        print(json.dumps(report["benchmark"], indent=2), flush=True)
    atomic_json(output / "preflight.json", report)
    print(f"Preflight passed: seed={cfg['seed']}, device={target_device}, {len(metadata['feature_columns'])} features.", flush=True)
    if args.preflight or args.benchmark:
        return
    del panel
    from risk_ssl.training import run_training
    from risk_ssl.evaluation import evaluate_runs

    run_dirs = []
    for method in ["infonce", "vicreg"]:
        for augmentation in conditions:
            run_dir = output / "runs" / f"{method}_{augmentation}_seed{cfg['seed']}"
            print(f"Training {method}/{augmentation} ({'smoke' if args.smoke else 'fixed full budget'})...", flush=True)
            result = run_training(args.config, method, augmentation, run_dir,
                                  device=args.device, smoke=args.smoke,
                                  resume=args.resume and (run_dir / "last.pt").exists(), seed=cfg["seed"])
            if not result["complete"]:
                raise SystemExit("Stopped safely with a saved checkpoint. Rerun this command with --resume.")
            run_dirs.append(run_dir)
    print("Evaluating frozen representations and financial baselines...", flush=True)
    evaluate_runs(args.config, run_dirs, output / "evaluation", device=args.device,
                  smoke=args.smoke, seed=cfg["seed"])
    if args.suite in {"masking", "extended"}:
        from plot_masking import plot_results
        plot_results(output, args.smoke)
    atomic_json(output / "completed.json", {**report, "run_directories": [str(p) for p in run_dirs],
                                            "evaluation_directory": str(output / "evaluation")})
    print(f"Finished. Results: {output / 'evaluation'}", flush=True)


if __name__ == "__main__":
    main()
