"""Resolve a command-line seed without editing the stored experiment config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_SEED = 578


def validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295.")
    return seed


def parse_seed(value: str) -> int:
    try:
        return validate_seed(int(value))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("seed must be an integer between 0 and 4294967295.") from error


def load_config(path: str | Path, seed: int | None = None) -> dict:
    config = json.loads(Path(path).read_text())
    config["seed"] = validate_seed(config.get("seed", DEFAULT_SEED) if seed is None else seed)
    return config


def seed_output_directory(root: Path, mode: str, seed: int) -> Path:
    """Retain the original seed-578 paths; isolate other seeds automatically."""
    validate_seed(seed)
    return root / "outputs" / (mode if seed == DEFAULT_SEED else f"{mode}_seed{seed}")
