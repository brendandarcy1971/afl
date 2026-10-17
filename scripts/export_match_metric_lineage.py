#!/usr/bin/env python3
"""Export single-match metric lineage from processed player rollups to xdf."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings


def load_frames(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = settings.PROCESSED_VERSION_DIR
    pldf = pd.read_parquet(base / "pldf_processed.parquet")
    mdf = pd.read_parquet(base / "mdf_processed.parquet")
    xdf = pd.read_parquet(base / "xdf.parquet")
    return pldf, mdf, xdf


def build_lineage(mid: int, metric: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    settings = Settings()
    pldf, mdf, xdf = load_frames(settings)

    match_row = mdf.loc[mdf["mid"] == mid].copy()
    if match_row.empty:
        raise ValueError(f"No match found for mid={mid}")
    match = match_row.iloc[0]

    rid = int(match["rid"])
    year = int(match["year"])
    round_num = int(match["round_num"])
    home_team = match["team_1_team_name"]
    away_team = match["team_2_team_name"]
    venue = match["venue"]

    if metric not in pldf.columns:
        raise ValueError(f"Metric '{metric}' not found in pldf_processed.parquet")

    player_rows = pldf[(pldf["rid"] == rid) & (pldf["team"].isin([home_team, away_team]))].copy()
    if player_rows.empty:
        raise ValueError(f"No pldf rows found for rid={rid} and teams {home_team}/{away_team}")

    player_rows["side"] = player_rows["team"].map({home_team: "home", away_team: "away"})
    player_rows["mid"] = mid
    player_rows["match_label"] = f"{home_team} vs {away_team}"

    player_export = player_rows[
        [
            "mid",
            "rid",
            "year",
            "team",
            "side",
            "player_name",
            "opponent",
            "games_played",
            "disposals",
            metric,
        ]
    ].sort_values(["side", "team", "player_name"]).reset_index(drop=True)

    side_summary = (
        player_export.groupby(["side", "team"])[metric]
        .agg(non_null_count="count", value_sum="sum", value_mean="mean")
        .reset_index()
    )

    xdf_row = xdf.loc[xdf["mid"] == mid].copy()
    if xdf_row.empty:
        raise ValueError(f"No xdf row found for mid={mid}")
    xdf_row = xdf_row.iloc[0]

    home_expected = float(side_summary.loc[side_summary["side"] == "home", "value_mean"].iloc[0])
    away_expected = float(side_summary.loc[side_summary["side"] == "away", "value_mean"].iloc[0])
    expected_net = home_expected - away_expected
    home_actual = float(xdf_row[f"{metric}_home"])
    away_actual = float(xdf_row[f"{metric}_away"])
    actual_net = float(xdf_row[f"net_{metric}"])

    summary_export = pd.DataFrame(
        [
            {
                "mid": mid,
                "rid": rid,
                "year": year,
                "round_num": round_num,
                "venue": venue,
                "metric": metric,
                "home_team": home_team,
                "away_team": away_team,
                "home_non_null_count": int(side_summary.loc[side_summary["side"] == "home", "non_null_count"].iloc[0]),
                "home_sum": float(side_summary.loc[side_summary["side"] == "home", "value_sum"].iloc[0]),
                "home_expected_mean": home_expected,
                "home_actual_xdf": home_actual,
                "away_non_null_count": int(side_summary.loc[side_summary["side"] == "away", "non_null_count"].iloc[0]),
                "away_sum": float(side_summary.loc[side_summary["side"] == "away", "value_sum"].iloc[0]),
                "away_expected_mean": away_expected,
                "away_actual_xdf": away_actual,
                "expected_net": expected_net,
                "actual_net_xdf": actual_net,
                "home_diff": home_actual - home_expected,
                "away_diff": away_actual - away_expected,
                "net_diff": actual_net - expected_net,
            }
        ]
    )

    report = f"""# Match Metric Lineage Report

## Match

- Mid: {mid}
- Rid: {rid}
- Match: {home_team} vs {away_team}
- Year/Round: {year} Round {round_num}
- Venue: {venue}
- Metric: {metric}

## Source Definition

- Player-level source rows come from `pldf_processed.parquet`.
- The interim rollup CSV exported by this script is one row per player for this match/rid.
- The home-side xdf value is the mean of `{metric}` across home-team player rows for this rid.
- The away-side xdf value is the mean of `{metric}` across away-team player rows for this rid.
- The net xdf value is `home_mean - away_mean`.

## Rebuild Summary

| Side | Team | Non-null Count | Sum | Mean | Stored xdf |
|---|---|---:|---:|---:|---:|
| Home | {home_team} | {int(side_summary.loc[side_summary['side'] == 'home', 'non_null_count'].iloc[0])} | {float(side_summary.loc[side_summary['side'] == 'home', 'value_sum'].iloc[0]):.6f} | {home_expected:.6f} | {home_actual:.6f} |
| Away | {away_team} | {int(side_summary.loc[side_summary['side'] == 'away', 'non_null_count'].iloc[0])} | {float(side_summary.loc[side_summary['side'] == 'away', 'value_sum'].iloc[0]):.6f} | {away_expected:.6f} | {away_actual:.6f} |

Expected net = {home_expected:.6f} - {away_expected:.6f} = {expected_net:.6f}

Stored `xdf` values:

- `{metric}_home = {home_actual:.6f}`
- `{metric}_away = {away_actual:.6f}`
- `net_{metric} = {actual_net:.6f}`

Diffs:

- Home diff: {home_actual - home_expected:.12f}
- Away diff: {away_actual - away_expected:.12f}
- Net diff: {actual_net - expected_net:.12f}

## Files

- Player rollups CSV: contains one processed player row per contributing player for this match and metric.
- Summary CSV: contains the reconstructed home/away means and xdf comparison.
"""

    return player_export, summary_export, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export single-match metric lineage from pldf to xdf")
    parser.add_argument("--mid", type=int, required=True, help="Match id from processed mdf/xdf")
    parser.add_argument("--metric", default="disposal6", help="Metric to trace, default disposal6")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "exports" / "match_metric_lineage"),
        help="Directory for exported lineage artifacts",
    )
    args = parser.parse_args()

    player_export, summary_export, report = build_lineage(args.mid, args.metric)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"mid_{args.mid}_{args.metric}"
    player_path = output_dir / f"{stem}_player_rollups.csv"
    summary_path = output_dir / f"{stem}_summary.csv"
    report_path = output_dir / f"{stem}_report.md"

    player_export.to_csv(player_path, index=False)
    summary_export.to_csv(summary_path, index=False)
    report_path.write_text(report + "\n", encoding="utf-8")

    print(f"Saved player rollups: {player_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())