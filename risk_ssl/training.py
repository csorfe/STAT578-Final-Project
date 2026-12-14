"""Deterministic, interruptible FP32 SSL training for the small tabular model."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import platform
import random
import signal
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .augmentations import paired_views
from .checkpoint_compatibility import IMPLEMENTATION_FILES, contracts_match
from .configuration import DEFAULT_SEED, load_config, validate_seed
from .data import sha256
from .diagnostics import describe_features
from .masking import (MASK_CONDITIONS, SCALE_CONDITIONS, clean_input, mask_schedule,
                      mask_windows, model_input_dim, paired_masks, standardize_tensor)
from .models import TabularSSLModel
from .objectives import info_nce, vicreg
from .provenance import atomic_json, canonical_hash, load_verified_dataset

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE_VERSION = 1
LOG_FIELDS = [
    "global_step", "epoch", "batch", "loss", "invariance", "variance", "covariance",
    "learning_rate", "mean_absolute_log_scale_difference", "elapsed_seconds",
]


def implementation_fingerprint() -> str:
    directory = Path(__file__).resolve().parent
    return canonical_hash({name: sha256(directory / name) for name in IMPLEMENTATION_FILES})


def select_device(requested: str = "auto") -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation.")
    return torch.device("cuda" if requested == "cuda" or (
        requested == "auto" and torch.cuda.is_available()) else "cpu")


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    validate_seed(seed)
    # Must be set before the first CUDA matrix operation.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _rng_state() -> dict:
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "generator": state[0], "keys": state[1].tolist(), "position": int(state[2]),
            "has_gauss": int(state[3]), "cached_gaussian": float(state[4]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value["generator"], np.array(value["keys"], dtype=np.uint32),
                         value["position"], value["has_gauss"], value["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def _atomic_save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        torch.save(_cpu_copy(value), output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _load_training_data(root: Path, config_path: Path, cfg: dict, smoke: bool) -> tuple:
    processed = root / "data" / "processed"
    # The shared audit checks outcome identities but no target enters fitting,
    # view construction, or checkpoint selection.
    panel, metadata, standardizer = load_verified_dataset(root, config_path)
    names = metadata["feature_columns"]
    train = panel.loc[panel["split"] == "train", ["date", *names]].copy()
    del panel
    if smoke:
        selected_dates = train["date"].drop_duplicates().iloc[:cfg.get("smoke", {}).get(
            "train_dates", 64)]
        train = train[train["date"].isin(selected_dates)].reset_index(drop=True)
    x = train[names].to_numpy(dtype=np.float32)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Training requires at least two finite observations.")
    dates, _ = pd.factorize(train["date"], sort=True)
    fingerprints = {
        "panel_sha256": sha256(processed / "panel.csv.gz"),
        "prepared_schema_sha256": canonical_hash({
            key: metadata[key] for key in [
                "config", "feature_columns", "feature_scaling_rules",
                "horizon_trading_days", "lookback_trading_days",
            ]
        }),
        "source_archive_sha256": metadata["source_archive_sha256"],
        "standardizer_sha256": canonical_hash(standardizer),
        "standardizer_file_sha256": metadata["standardizer_sha256"],
        "data_config_sha256": metadata["data_config_sha256"],
    }
    return torch.from_numpy(x), torch.from_numpy(dates), metadata, standardizer, fingerprints


def _resume_log(path: Path, checkpoint_step: int) -> None:
    if not path.exists():
        if checkpoint_step:
            raise ValueError("A resumed checkpoint is missing its training log.")
        return
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != LOG_FIELDS:
            raise ValueError("Training log schema mismatch.")
        rows = [row for row in reader if int(row["global_step"]) <= checkpoint_step]
    if checkpoint_step and (not rows or int(rows[-1]["global_step"]) != checkpoint_step):
        raise ValueError("Training log and checkpoint are inconsistent.")
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _epoch_batches(order: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    """Keep every observation, merging a singleton tail into the previous batch."""
    batches = list(order.split(batch_size))
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = torch.cat([batches[-2], batches[-1]])
        batches.pop()
    return batches


def _epoch_scale_schedule(seed: int, epoch: int, n_dates: int,
                          log_scale_bound: float) -> tuple[torch.Tensor, torch.Tensor]:
    # A separate local generator permits exact regeneration at a mid-epoch
    # resume without consuming the model's checkpointed random state.
    scale_seed = int(canonical_hash({"seed": seed, "epoch": epoch, "stream": "amplitude"})[:15], 16)
    generator = torch.Generator().manual_seed(scale_seed)
    first = (2 * torch.rand(n_dates, generator=generator) - 1) * log_scale_bound
    second = (2 * torch.rand(n_dates, generator=generator) - 1) * log_scale_bound
    return first, second


@torch.no_grad()
def _geometry_snapshot(model, raw, dates, names, rules, scaler, config, device, epoch, step):
    """Fixed label-free training subset and common diagnostic pair distributions."""
    seed = config["seed"]
    windows = mask_windows(config)
    indices = torch.randperm(len(raw), generator=torch.Generator().manual_seed(seed))[:512]
    x = raw[indices].to(device)
    standardized = standardize_tensor(x, names, scaler)
    clean = clean_input(standardized, windows)
    scale1, scale2, _ = paired_views(x, dates[indices], names, rules, scaler, "common_scale",
                                    log_scale_bound=config["augmentation"]["scale_log_bound"],
                                    generator=torch.Generator().manual_seed(seed))
    pairs = {"scale": (clean_input(scale1, windows), clean_input(scale2, windows))}
    if windows:
        a, b = mask_schedule(seed, 0, len(x), config["augmentation"]["mask_clean_probability"])
        pairs["mask"] = paired_masks(standardized, a, b, names, windows, "independent_mask")
    was_training = model.training
    model.eval()
    result = {"epoch": epoch, "global_step": step, "split": "train", "rows": len(x)}
    reference = model(clean)
    pair_outputs = {name: (model(a), model(b)) for name, (a, b) in pairs.items()}
    for kind in ("h", "z"):
        result[kind] = describe_features(reference[kind], seed=seed)
        result[kind]["alignment"] = {}
        for name, (a, b) in pair_outputs.items():
            a, b = a[kind], b[kind]
            result[kind]["alignment"][name] = {
                "raw_squared_distance": float((a - b).square().sum(dim=1).mean()),
                "normalized_squared_distance": float((torch.nn.functional.normalize(a, dim=1) -
                                                      torch.nn.functional.normalize(b, dim=1)).square().sum(dim=1).mean()),
            }
    model.train(was_training)
    return result


def run_training(config_path: Path | str, method: str, augmentation: str,
                 run_dir: Path | str, device: str = "auto", smoke: bool = False,
                 resume: bool = False, *, project_root: Path | None = None,
                 _interrupt_after_steps: int | None = None, seed: int | None = None) -> dict:
    """Train to a fixed budget and return last.pt. No validation/test label selection.

    SIGINT/SIGTERM request an orderly stop after a completed optimizer step. A hard
    kill can lose progress since the last checkpoint; resume replays those steps
    from saved RNG/cursor state. Exact numerical replay is expected on the same
    device/software stack, not guaranteed across CPU/CUDA or PyTorch versions.
    """
    if method not in {"infonce", "vicreg"}:
        raise ValueError("method must be infonce or vicreg.")
    if augmentation not in (*SCALE_CONDITIONS, *MASK_CONDITIONS):
        raise ValueError("Unknown augmentation.")
    cfg = load_config(config_path, seed)
    windows = mask_windows(cfg)
    if augmentation in MASK_CONDITIONS and not windows:
        raise ValueError("Mask training requires the structured masking configuration.")
    seed_everything(cfg["seed"])
    target_device = select_device(device)
    settings = cfg.get("training", {})
    torch.set_num_threads(int(settings.get("cpu_threads", 1)))
    epochs = int(settings.get("epochs", 50))
    batch_size = int(settings.get("batch_size", 512))
    checkpoint_every = int(settings.get("checkpoint_every_steps", 100))
    if min(epochs, checkpoint_every) < 1 or batch_size < 2:
        raise ValueError("Invalid epochs, checkpoint interval, or batch size.")
    max_steps = int(settings.get("smoke_steps", 4)) if smoke else None
    if max_steps is not None and max_steps < 1:
        raise ValueError("smoke_steps must be positive.")
    bound = float(cfg.get("augmentation", {}).get("scale_log_bound", math.log(2)))
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("log_scale_bound must be finite and positive.")
    root = Path(project_root) if project_root else ROOT
    raw, date_ids, metadata, scaler, data_fingerprints = _load_training_data(
        root, Path(config_path), cfg, smoke)
    if target_device.type == "cuda":
        raw = raw.pin_memory()
    names = metadata["feature_columns"]
    model_config = {"input_dim": model_input_dim(names, cfg), **cfg["model"]}
    model = TabularSSLModel(**model_config).to(target_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(settings.get("learning_rate", 1e-3)),
        weight_decay=float(settings.get("weight_decay", 1e-4)),
    )
    contract = {
        "architecture_version": ARCHITECTURE_VERSION, "seed": cfg["seed"],
        "method": method, "augmentation": augmentation, "smoke": smoke,
        "model_config": model_config, "objectives": cfg["objectives"],
        "training": settings, "log_scale_bound": bound,
        "data_fingerprints": data_fingerprints,
        "implementation_sha256": implementation_fingerprint(),
        "training_rows": len(raw), "training_dates": int(date_ids.unique().numel()),
    }
    if windows:
        contract["structured_masking"] = {
            "windows": list(windows), "clean_probability": cfg["augmentation"]["mask_clean_probability"],
            "fill": "training-standardized zero plus group indicator flags",
        }
    contract_hash = canonical_hash(contract)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "last.pt"
    log_path = run_dir / "training_log.csv"
    progress = {"epoch": 0, "next_batch": 0, "global_step": 0, "elapsed_seconds": 0.0}
    geometry_history = []
    geometry_interval = int(settings.get("geometry_every_epochs", 0))
    if geometry_interval < 0:
        raise ValueError("geometry_every_epochs must be nonnegative.")
    versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "pandas": pd.__version__,
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    device_signature = {"type": target_device.type, "machine": platform.machine()}
    if target_device.type == "cuda":
        device_signature.update({"name": torch.cuda.get_device_name(0),
                                 "capability": list(torch.cuda.get_device_capability(0)),
                                 "visible_gpus": torch.cuda.device_count()})
    if path.exists():
        if not resume:
            raise FileExistsError(f"{path} exists. Use --resume or a new run directory.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if canonical_hash(saved["contract"]) != saved["contract_hash"]:
            raise ValueError("Checkpoint training contract is inconsistent.")
        if not contracts_match(saved["contract"], contract):
            raise ValueError("Resume configuration/data mismatch; use a new run directory.")
        if saved.get("device_signature") != device_signature or saved["versions"] != versions:
            raise ValueError("Exact resume requires matching device details and software versions.")
        if saved["complete"]:
            return {"checkpoint": str(path), "complete": True, "resumed": True,
                    "global_step": saved["progress"]["global_step"], "device": str(target_device)}
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        progress = saved["progress"]
        geometry_history = saved.get("geometry_history", [])
        _resume_log(log_path, progress["global_step"])
        _restore_rng(saved["rng_state"], target_device)
    else:
        if resume:
            raise FileNotFoundError(f"Cannot resume: {path} does not exist.")
        if log_path.exists() or (run_dir / "manifest.json").exists():
            raise FileExistsError("Run directory already contains incomplete/conflicting artifacts.")
        with log_path.open("w", newline="") as output:
            csv.DictWriter(output, fieldnames=LOG_FIELDS).writeheader()
    (run_dir / "manifest.json").write_text(json.dumps({
        **contract, "contract_hash": contract_hash, "versions": versions,
        "device": str(target_device),
        "reference_interpretation": "Identical masked views" if augmentation in MASK_CONDITIONS else "Identical scaled views; identity-view control, not label-preserving forecasting evidence.",
        "future_target_assumption": "Historical inputs only are augmented; future labels are not augmented or used for SSL.",
    }, indent=2) + "\n")
    interrupted = False
    requested_stop = False
    previous_handlers = {}

    def request_stop(_signum, _frame):
        nonlocal requested_stop
        requested_stop = True

    if threading.current_thread() is threading.main_thread():
        for signum in [signal.SIGINT, signal.SIGTERM]:
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
    start = time.monotonic()
    previous_elapsed = progress["elapsed_seconds"]

    def save(complete: bool):
        progress["elapsed_seconds"] = previous_elapsed + time.monotonic() - start
        value = {
            "schema_version": 1, "contract": contract, "contract_hash": contract_hash,
            "architecture_version": ARCHITECTURE_VERSION, "method": method,
            "augmentation": augmentation, "smoke": smoke, "complete": complete,
            "seed": cfg["seed"], "model_config": model_config,
            "feature_columns": names, "standardizer_state": scaler,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "progress": dict(progress), "rng_state": _rng_state(),
            "device_type": target_device.type, "versions": versions,
            "device_signature": device_signature,
            "data_fingerprints": data_fingerprints,
            "data_fingerprint": metadata["data_fingerprint"],
            "config_sha256": canonical_hash(cfg), "config_state": cfg,
        }
        if geometry_interval:
            value["geometry_history"] = geometry_history
        _atomic_save(path, value)
        if geometry_interval:
            atomic_json(run_dir / "geometry_history.json", {"seed": cfg["seed"], "snapshots": geometry_history})
        _atomic_save(run_dir / "encoder.pt", {
            "schema_version": 1, "model_config": model_config,
            "encoder_state_dict": model.encoder.state_dict(), "feature_columns": names,
            "standardizer_state": scaler, "complete": complete,
            "contract_hash": contract_hash, "seed": cfg["seed"],
        })

    try:
        if geometry_interval and not geometry_history and progress["global_step"] == 0:
            geometry_history.append(_geometry_snapshot(model, raw, date_ids, names,
                                    metadata["feature_scaling_rules"], scaler, cfg, target_device, 0, 0))
        save(False)  # Valid initial recovery point, before the first optimizer step.
        model.train()
        with log_path.open("a", newline="", buffering=1) as output:
            writer = csv.DictWriter(output, fieldnames=LOG_FIELDS)
            while progress["epoch"] < epochs:
                epoch = progress["epoch"]
                order_generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
                order = torch.randperm(len(raw), generator=order_generator)
                batches = _epoch_batches(order, batch_size)
                scale_first, scale_second = _epoch_scale_schedule(
                    cfg["seed"], epoch, int(date_ids.max()) + 1, bound)
                if augmentation in MASK_CONDITIONS:
                    masks_first, masks_second = mask_schedule(cfg["seed"], epoch, len(raw),
                                                                cfg["augmentation"]["mask_clean_probability"])
                if not batches:
                    raise ValueError("No trainable minibatches.")
                for batch_number in range(progress["next_batch"], len(batches)):
                    if requested_stop:
                        interrupted = True
                        break
                    indices = batches[batch_number]
                    x = raw[indices].to(target_device, non_blocking=target_device.type == "cuda")
                    if augmentation in MASK_CONDITIONS:
                        first, second = paired_masks(standardize_tensor(x, names, scaler),
                            masks_first[indices], masks_second[indices], names, windows, augmentation)
                        view_info = {"mean_absolute_log_scale_difference": 0.0}
                    else:
                        first, second, view_info = paired_views(
                            x, date_ids[indices], names, metadata["feature_scaling_rules"],
                            scaler, augmentation, log_scale_bound=bound,
                            log_scale_pair=(scale_first[date_ids[indices]],
                                            scale_second[date_ids[indices]]),
                        )
                        first = clean_input(first, windows)
                        second = clean_input(second, windows)
                    optimizer.zero_grad(set_to_none=True)
                    z1, z2 = model(first)["z"], model(second)["z"]
                    components = {}
                    if method == "infonce":
                        loss = info_nce(z1, z2, cfg["objectives"]["infonce_temperature"])
                    else:
                        loss, components = vicreg(z1, z2, **cfg["objectives"]["vicreg"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite loss; last completed checkpoint remains intact.")
                    loss.backward()
                    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError("Nonfinite gradients; checkpoint remains intact.")
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   float(settings.get("gradient_clip_norm", 5.0)))
                    optimizer.step()
                    progress["global_step"] += 1
                    progress["next_batch"] = batch_number + 1
                    if progress["next_batch"] == len(batches):
                        progress["epoch"] = epoch + 1
                        progress["next_batch"] = 0
                    writer.writerow({
                        "global_step": progress["global_step"], "epoch": epoch + 1,
                        "batch": batch_number + 1, "loss": float(loss.detach()),
                        **{name: float(components[name].detach()) if name in components else ""
                           for name in ["invariance", "variance", "covariance"]},
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "mean_absolute_log_scale_difference": view_info["mean_absolute_log_scale_difference"],
                        "elapsed_seconds": previous_elapsed + time.monotonic() - start,
                    })
                    reached_smoke_budget = max_steps is not None and progress["global_step"] >= max_steps
                    completed = progress["epoch"] >= epochs or reached_smoke_budget
                    geometry_due = bool(geometry_interval and (completed or (
                        progress["next_batch"] == 0 and progress["epoch"] % geometry_interval == 0)))
                    if geometry_due:
                        geometry_history.append(_geometry_snapshot(model, raw, date_ids, names,
                            metadata["feature_scaling_rules"], scaler, cfg, target_device,
                            progress["epoch"], progress["global_step"]))
                    if progress["next_batch"] == 0 or completed:
                        print(f"{method}/{augmentation}: epoch {epoch + 1}/{epochs}, "
                              f"step {progress['global_step']}, loss={float(loss.detach()):.5g}", flush=True)
                    if (progress["global_step"] % checkpoint_every == 0 or completed or geometry_due or requested_stop or
                            (_interrupt_after_steps is not None and
                             progress["global_step"] >= _interrupt_after_steps)):
                        output.flush()
                        os.fsync(output.fileno())
                        save(completed)
                    if completed:
                        break
                    if requested_stop or (_interrupt_after_steps is not None and
                                          progress["global_step"] >= _interrupt_after_steps):
                        interrupted = True
                        break
                if interrupted or (max_steps is not None and progress["global_step"] >= max_steps):
                    break
                if progress["epoch"] >= epochs:
                    break
        complete = progress["epoch"] >= epochs or (
            max_steps is not None and progress["global_step"] >= max_steps)
        save(complete)
    except KeyboardInterrupt:
        # Notebook runtimes can raise directly rather than emit SIGINT. Preserve
        # the last atomically saved completed-step state instead of partial updates.
        warnings.warn("Interrupted directly; resume from the last atomic checkpoint.")
        interrupted = True
        complete = False
        durable = torch.load(path, map_location="cpu", weights_only=True)
        progress = durable["progress"]
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
    summary = {
        "checkpoint": str(path), "complete": complete, "interrupted": interrupted,
        "global_step": progress["global_step"], "device": str(target_device),
        "elapsed_seconds": previous_elapsed + time.monotonic() - start,
        "seed": cfg["seed"], "method": method, "augmentation": augmentation,
        "smoke": smoke, "parameters": sum(p.numel() for p in model.parameters()),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
