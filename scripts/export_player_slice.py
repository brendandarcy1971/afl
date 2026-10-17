#!/usr/bin/env python3
"""Export processed player and match-feature slices for manual validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings


def normalize_name(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def load_processed_frames(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = settings.PROCESSED_VERSION_DIR
    pldf = pd.read_parquet(base / "pldf_processed.parquet")
    mdf = pd.read_parquet(base / "mdf_processed.parquet")
    xdf = pd.read_parquet(base / "xdf.parquet")
    return pldf, mdf, xdf


def build_match_map(player_rows: pd.DataFrame, mdf: pd.DataFrame) -> pd.DataFrame:
    player_keys = player_rows[["rid", "year", "team", "opponent"]].drop_duplicates().copy()
    home_view = mdf[["mid", "rid", "year", "round_num", "venue", "team_1_team_name", "team_2_team_name"]].rename(
        columns={
            "team_1_team_name": "team",
            "team_2_team_name": "opponent",
        }
    )
    away_view = mdf[["mid", "rid", "year", "round_num", "venue", "team_1_team_name", "team_2_team_name"]].rename(
        columns={
            "team_2_team_name": "team",
            "team_1_team_name": "opponent",
        }
    )
    match_map = pd.concat([home_view, away_view], ignore_index=True)
    match_map = player_keys.merge(match_map, on=["rid", "year", "team", "opponent"], how="left")
    return match_map.sort_values(["year", "rid", "mid"]).reset_index(drop=True)


def export_player_slice(player_name: str, output_dir: Path) -> dict[str, Path]:
    settings = Settings()
    pldf, mdf, xdf = load_processed_frames(settings)

    normalized_target = normalize_name(player_name)
    player_mask = pldf["player_name"].astype(str).map(normalize_name) == normalized_target
    player_rows = pldf.loc[player_mask].copy()

    if player_rows.empty:
        raise ValueError(f"No processed player rows found for '{player_name}'")

    player_rows = player_rows.sort_values(["year", "rid", "team", "opponent"]).reset_index(drop=True)
    match_map = build_match_map(player_rows, mdf)

    matched_mids = match_map["mid"].dropna().astype(int).unique().tolist()
    xdf_rows = xdf[xdf["mid"].isin(matched_mids)].copy()
    if not xdf_rows.empty:
        xdf_rows = xdf_rows.merge(
            mdf[["mid", "year", "round_num", "venue", "team_1_team_name", "team_2_team_name"]],
            on="mid",
            how="left",
        )
        xdf_rows = xdf_rows.sort_values(["year", "round_num", "mid"]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = normalize_name(player_name).replace(" ", "_")

    pldf_path = output_dir / f"{slug}_pldf.csv"
    xdf_path = output_dir / f"{slug}_xdf.csv"
    match_map_path = output_dir / f"{slug}_match_map.csv"

    player_rows.to_csv(pldf_path, index=False)
    xdf_rows.to_csv(xdf_path, index=False)
    match_map.to_csv(match_map_path, index=False)

    return {
        "pldf": pldf_path,
        "xdf": xdf_path,
        "match_map": match_map_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export processed pldf/xdf slices for a player")
    parser.add_argument("--player-name", required=True, help="Exact player display name, e.g. 'Nate Caddy'")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "exports" / "player_checks"),
        help="Directory for CSV exports",
    )
    args = parser.parse_args()

    paths = export_player_slice(args.player_name, Path(args.output_dir))
    print(f"Saved pldf export: {paths['pldf']}")
    print(f"Saved xdf export: {paths['xdf']}")
    print(f"Saved match map: {paths['match_map']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())