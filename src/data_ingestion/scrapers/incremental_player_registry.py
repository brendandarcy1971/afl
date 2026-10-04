"""Utilities for incremental player scraping and name registry checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Set


def normalize_player_name(name: str) -> str:
    """Normalize player names into a comparable canonical form.

    Examples:
        "O'Connor, Jack" -> "oconnor jack"
        "Smith-Smyth" -> "smith smyth"
        "A. N. Other" -> "a n other"
    """
    if name is None:
        return ""

    text = str(name).strip().lower()
    text = text.replace(",", " ").replace("/", " ").replace("&", " and ")
    text = text.replace("-", " ")
    text = text.replace("'", "")
    text = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text))
    return text.strip()


def _candidate_aliases(name: str) -> Set[str]:
    """Generate canonical and reversed-name aliases for comparison."""
    normalized = normalize_player_name(name)
    aliases = {normalized}
    tokens = normalized.split()
    if len(tokens) >= 2:
        aliases.add(" ".join(reversed(tokens)))
    return aliases


def build_known_player_registry(player_dir: str | Path) -> Set[str]:
    """Build a registry of known players from raw personal-detail file names."""
    registry: Set[str] = set()
    path = Path(player_dir)
    if not path.exists():
        return registry

    for csv_path in sorted(path.glob("*_personal_details.csv")):
        stem = csv_path.name.replace("_personal_details.csv", "")
        parts = [part for part in stem.split("_") if part]
        if len(parts) < 3:
            continue

        # Files are typically named: last_name_first_name_YYYYMMDD
        # Remove trailing date token if it looks like an 8-digit date.
        if re.fullmatch(r"\d{8}", parts[-1]):
            name_parts = parts[:-1]
        else:
            name_parts = parts

        if len(name_parts) < 2:
            continue

        first_name = name_parts[-1]
        last_name = " ".join(name_parts[:-1])
        for alias in _candidate_aliases(f"{first_name} {last_name}"):
            registry.add(alias)

    return registry


def find_missing_players(candidates: Iterable[str], player_dir: str | Path) -> List[str]:
    """Return the subset of candidate names that are not already known."""
    registry = build_known_player_registry(player_dir)
    missing: List[str] = []

    for candidate in candidates:
        normalized = normalize_player_name(candidate)
        if not normalized:
            continue
        if not any(alias in registry for alias in _candidate_aliases(normalized)):
            missing.append(normalized)

    return missing
