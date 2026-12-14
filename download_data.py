"""Fetch or reuse immutable French snapshots and audit the selected daily panel."""

import argparse
import json
from pathlib import Path

from risk_ssl.data import (
    ARCHIVE_NAME, BASE_URL, DEFINITIONS_NAME, describe_snapshot, obtain_archive,
    read_french_returns, sha256,
)
from risk_ssl.provenance import atomic_json, verify_snapshot

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weighting", choices=["value", "equal"], default="value")
    parser.add_argument("--local-archive", type=Path)
    parser.add_argument("--local-definitions", type=Path)
    parser.add_argument("--refresh", action="store_true",
                        help="Explicitly replace the current snapshot with a fresh download.")
    parser.add_argument("--accept-new-snapshot", action="store_true",
                        help="Explicitly record revised upstream archives; changes data provenance.")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    obtain_archive(raw / ARCHIVE_NAME, local=args.local_archive, refresh=args.refresh)
    obtain_archive(raw / DEFINITIONS_NAME, local=args.local_definitions, refresh=args.refresh)
    manifest = ROOT / "data" / "source_snapshot.json"
    if not manifest.exists() or args.accept_new_snapshot:
        atomic_json(manifest, {"files": {
            name: {"url": BASE_URL + name, "sha256": sha256(raw / name)}
            for name in [ARCHIVE_NAME, DEFINITIONS_NAME]
        }})
    try:
        verify_snapshot(ROOT)
    except ValueError as error:
        raise SystemExit(str(error) + " Upstream data may have been revised. Restore the recorded "
                         "ZIPs, or deliberately use --accept-new-snapshot and rebuild data.") from error
    frame = read_french_returns(raw / ARCHIVE_NAME, args.weighting)
    report = describe_snapshot(raw, frame, args.weighting)
    report_path = processed / f"source_audit_{args.weighting}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['trading_dates']} dates x {len(frame.columns)} industries")
    print(f"{report['first_date']} through {report['last_date']}; weighting={args.weighting}")
    print(f"Missing values: {report['missing_values']}; archive sha256 recorded.")


if __name__ == "__main__":
    main()
