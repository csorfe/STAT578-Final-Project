"""Narrow compatibility for the seed CLI change; retain all other resume checks."""

from __future__ import annotations

import json
from pathlib import Path

from .data import sha256
from .provenance import canonical_hash

SOURCE_FILES = (
    "training.py", "augmentations.py", "models.py", "objectives.py",
    "features.py", "provenance.py", "configuration.py", "checkpoint_compatibility.py",
    "masking.py", "diagnostics.py",
)
IMPLEMENTATION_FILES = (*SOURCE_FILES, "seed_interface_compatibility.json")


def implementation_is_compatible(saved_hash: str, current_hash: str, seed: int) -> bool:
    if saved_hash == current_hash:
        return True
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "seed_interface_compatibility.json").read_text())
    compatible = {manifest["previous_implementation_sha256"],
                  *manifest.get("additional_compatible_implementation_sha256", [])}
    if seed != manifest["seed"] or saved_hash not in compatible:
        return False
    approved = manifest["approved_sources"]
    # Any later edit to a training dependency invalidates this specific exemption.
    return set(approved) == set(SOURCE_FILES) and all(
        sha256(directory / name) == approved[name] for name in SOURCE_FILES
    )


def contracts_match(saved: dict, current: dict) -> bool:
    if canonical_hash(saved) == canonical_hash(current):
        return True
    if not implementation_is_compatible(saved.get("implementation_sha256"),
                                        current["implementation_sha256"], current["seed"]):
        return False
    migrated = {**saved, "implementation_sha256": current["implementation_sha256"]}
    return canonical_hash(migrated) == canonical_hash(current)
