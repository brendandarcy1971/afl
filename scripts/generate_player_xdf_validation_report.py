#!/usr/bin/env python3
"""Generate a markdown report validating xdf cumulative metrics against pldf."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.player_xdf_validation import render_validation_report, validate_player_xdf_against_pldf


def slugify(name: str) -> str:
    return "_".join(name.strip().lower().split())


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate xdf/pldf validation report for a player")
    parser.add_argument("--player-name", required=True, help="Exact player display name")
    parser.add_argument("--output", help="Optional explicit report path")
    args = parser.parse_args()

    result = validate_player_xdf_against_pldf(args.player_name)
    report_body = render_validation_report(result)

    if args.output:
        output_path = Path(args.output)
    else:
        stamp = datetime.now().strftime("(%m-%d)")
        output_path = PROJECT_ROOT / "reports" / f"{slugify(args.player_name)}_xdf_validation_report_{stamp}.md"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_body + "\n", encoding="utf-8")
    print(f"Saved validation report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())