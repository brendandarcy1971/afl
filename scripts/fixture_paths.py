from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
WEB_PUBLIC_DIR = ROOT / "web" / "public"


def _year_from_fixture_name(name: str) -> int | None:
    match = re.search(r"(\d{4})_fixture(?:_adjusted)?\.json$", name)
    if match:
        return int(match.group(1))
    return None


def resolve_fixture_year(year: int | str | None = None) -> int:
    """Return the active season target, preferring 2027 while falling back to the newest fixture on disk."""
    target_year = 2027
    if year is not None:
        return int(year)

    years = []
    for path in RAW_DIR.glob("*_fixture*.json"):
        parsed = _year_from_fixture_name(path.name)
        if parsed is not None:
            years.append(parsed)

    if not years:
        return target_year

    if target_year in years:
        return target_year

    latest_year = max(years)
    if latest_year >= target_year:
        return latest_year

    return target_year


def resolve_fixture_path(year: int | str | None = None) -> Path:
    """Resolve the live fixture source used by the dashboard.

    Prefers the exact season file if present, then falls back to the latest available
    fixture file so the generation pipeline does not stay pinned to stale 2026 data.
    """
    target_year = resolve_fixture_year(year)

    preferred = [
        RAW_DIR / f"{target_year}_fixture_adjusted.json",
        RAW_DIR / f"{target_year}_fixture.json",
    ]
    for path in preferred:
        if path.exists():
            return path

    matches = []
    for path in RAW_DIR.glob("*_fixture*.json"):
        parsed = _year_from_fixture_name(path.name)
        if parsed == target_year or parsed is None:
            matches.append(path)
    if matches:
        return sorted(matches)[0]

    for path in sorted(RAW_DIR.glob("*_fixture*.json"), reverse=True):
        if path.exists():
            return path

    return RAW_DIR / f"{target_year}_fixture_adjusted.json"


def resolve_public_data_path(kind: str, year: int | str | None = None) -> Path:
    """Return the public JSON path for the given kind and season year."""
    return WEB_PUBLIC_DIR / f"{kind}_{resolve_fixture_year(year)}.json"
