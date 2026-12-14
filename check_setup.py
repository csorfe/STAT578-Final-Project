"""Engineering check of real input rows and both objectives; NOT an experiment."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from risk_ssl.diagnostics import describe_features
from risk_ssl.features import standardize
from risk_ssl.models import TabularSSLModel
from risk_ssl.masking import clean_input, mask_windows
from risk_ssl.objectives import info_nce, vicreg
from risk_ssl.provenance import load_verified_dataset
from risk_ssl.configuration import DEFAULT_SEED, load_config, parse_seed

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.json")
    parser.add_argument("--seed", type=parse_seed, help="Override the configuration seed.")
    args = parser.parse_args()
    cfg = load_config(args.config, args.seed)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    panel, metadata, scaler = load_verified_dataset(ROOT, args.config)
    batch = panel.loc[panel["split"] == "train"].sample(n=128, random_state=seed)
    x = torch.from_numpy(standardize(batch, scaler))
    x = clean_input(x, mask_windows(cfg))
    model = TabularSSLModel(input_dim=x.shape[1], **cfg["model"])
    before = {name: value.clone() for name, value in model.state_dict().items()}
    losses = {}
    for objective in ["infonce", "vicreg"]:
        model.zero_grad(set_to_none=True)
        # Identical views exercise gradients without choosing financial augmentations.
        first, second = model(x), model(x.clone())
        if objective == "infonce":
            loss = info_nce(first["z"], second["z"],
                            cfg["objectives"]["infonce_temperature"])
        else:
            loss, components = vicreg(first["z"], second["z"],
                                      **cfg["objectives"]["vicreg"])
            losses["vicreg_components"] = {k: float(v.detach()) for k, v in components.items()}
        loss.backward()
        gradients = [p.grad for p in model.parameters()]
        if not torch.isfinite(loss) or any(g is None or not torch.isfinite(g).all()
                                          for g in gradients):
            raise RuntimeError(f"Nonfinite or missing gradients for {objective}.")
        losses[objective] = float(loss.detach())
    if any(not torch.equal(before[k], v) for k, v in model.state_dict().items()):
        raise RuntimeError("The engineering check unexpectedly updated model parameters.")
    with torch.no_grad():
        output = model(x)
    report = {
        "kind": "engineering_setup_check_not_experimental_results",
        "parameter_updates": 0,
        "seed": seed,
        "device": "cpu",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "input_dim": x.shape[1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "input_shape": list(x.shape),
        "h_shape": list(output["h"].shape),
        "z_shape": list(output["z"].shape),
        "losses_on_identical_views": losses,
        "h": describe_features(output["h"], seed=seed),
        "raw_z": describe_features(output["z"], seed=seed),
        "normalized_z": describe_features(F.normalize(output["z"], dim=1), seed=seed),
    }
    destination = ROOT / "outputs"
    destination.mkdir(exist_ok=True)
    filename = "setup_check.json" if seed == DEFAULT_SEED else f"setup_check_seed{seed}.json"
    (destination / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {report['parameters']} parameters; h={report['h_shape']}, z={report['z_shape']}")
    print("InfoNCE and VICReg forward/backward checks passed; no parameter updates.")


if __name__ == "__main__":
    main()
