"""Read the French daily-return archive without mixing weighting panels."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
ARCHIVE_NAME = "30_Industry_Portfolios_daily_CSV.zip"
DEFINITIONS_NAME = "Siccodes30.zip"
DETAILS_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "Data_Library/det_30_ind_port.html"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obtain_archive(destination: Path, *, local: Path | None = None,
                   refresh: bool = False) -> None:
    """Reuse a snapshot unless refresh is explicitly requested; validate before saving."""
    if destination.exists() and not refresh:
        return
    if local is None:
        request = urllib.request.Request(
            BASE_URL + destination.name, headers={"User-Agent": "STAT578-research/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(10_000_001)
    else:
        payload = local.read_bytes()
    if len(payload) > 10_000_000:
        raise ValueError("Archive exceeds the 10 MB download limit.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupted ZIP archive.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def read_french_returns(path: Path, weighting: str = "value") -> pd.DataFrame:
    """Return dated decimal returns; missing-value codes are removed before /100."""
    if weighting not in {"value", "equal"}:
        raise ValueError("weighting must be 'value' or 'equal'")
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected exactly one CSV in the French archive.")
        lines = archive.read(members[0]).decode("utf-8-sig").splitlines()

    title = f"Average {'Value' if weighting == 'value' else 'Equal'} Weighted Returns"
    starts = [
        i for i, line in enumerate(lines)
        if title in line and "-- Daily" in line
    ]
    if len(starts) != 1:
        raise ValueError(f"Could not uniquely locate the {weighting}-weighted daily panel.")
    header = starts[0] + 1
    while header < len(lines) and not lines[header].strip():
        header += 1
    names = [x.strip() for x in next(csv.reader([lines[header]]))[1:]]
    if len(names) != 30 or len(set(names)) != 30 or "BusEq" not in names:
        raise ValueError("Unexpected French 30-industry column schema.")
    rows = []
    for line in lines[header + 1:]:
        fields = next(csv.reader([line]))
        if not fields or not re.fullmatch(r"\d{8}", fields[0].strip()):
            break
        if len(fields) != 31:
            raise ValueError("Malformed daily return row.")
        rows.append([fields[0].strip(), *map(float, fields[1:])])
    if not rows:
        raise ValueError("The selected daily panel is empty.")
    frame = pd.DataFrame(rows, columns=["date", *names])
    dates = pd.to_datetime(frame.pop("date"), format="%Y%m%d")
    frame.index = pd.DatetimeIndex(dates, name="date")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and increasing.")
    frame = frame.mask(frame.isin([-99.99, -999.0])) / 100.0
    if not np.isfinite(frame.to_numpy()[~frame.isna().to_numpy()]).all():
        raise ValueError("Nonfinite observed returns.")
    return frame


def describe_snapshot(raw: Path, frame: pd.DataFrame, weighting: str) -> dict:
    definitions = raw / DEFINITIONS_NAME
    with zipfile.ZipFile(definitions) as archive:
        text = archive.read("Siccodes30.txt").decode("utf-8-sig")
    match = re.search(r"(?ms)^\s*23 BusEq.*?(?=^\s*24 Paper)", text)
    return {
        "source_url": BASE_URL + ARCHIVE_NAME,
        "definitions_url": BASE_URL + DEFINITIONS_NAME,
        "details_url": DETAILS_URL,
        "snapshot_recorded_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": sha256(raw / ARCHIVE_NAME),
        "definitions_sha256": sha256(definitions),
        "weighting": weighting,
        "output_units": "decimal daily returns (source percentage points / 100)",
        "missing_source_codes": [-99.99, -999],
        "first_date": str(frame.index.min().date()),
        "last_date": str(frame.index.max().date()),
        "trading_dates": len(frame),
        "industries": list(frame.columns),
        "missing_values": int(frame.isna().sum().sum()),
        "technology_focus": {
            "code": "BusEq",
            "name": "Business Equipment",
            "interpretation": "Technology-related historical industry; not a modern tech index.",
            "official_definition": match.group().strip() if match else None,
        },
    }
