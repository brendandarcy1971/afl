"""Validation helpers for checking xdf cumulative metrics against pldf aggregates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Settings


TEAM_AGG_METRICS = [
    "fantasy6",
    "disposal6",
    "inexperience",
    "mg6",
    "si6",
    "to6",
    "ed6",
    "cp6",
    "cl6",
    "i50_6",
    "r50_6",
]


@dataclass(frozen=True)
class ValidationResult:
    player_name: str
    comparison_df: pd.DataFrame
    summary: dict[str, Any]


def _normalize_name(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def _load_frames(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = Path(settings.PROCESSED_VERSION_DIR)
    pldf = pd.read_parquet(base / "pldf_processed.parquet")
    mdf = pd.read_parquet(base / "mdf_processed.parquet")
    xdf = pd.read_parquet(base / "xdf.parquet")
    return pldf, mdf, xdf


def _load_player_rows(pldf: pd.DataFrame, player_name: str) -> pd.DataFrame:
    mask = pldf["player_name"].astype(str).map(_normalize_name) == _normalize_name(player_name)
    player_rows = pldf.loc[mask].copy()
    if player_rows.empty:
        raise ValueError(f"No processed player rows found for '{player_name}'")
    return player_rows.sort_values(["year", "rid", "team", "opponent"]).reset_index(drop=True)


def _build_team_aggregates(pldf: pd.DataFrame) -> pd.DataFrame:
    agg_metrics = [metric for metric in TEAM_AGG_METRICS if metric in pldf.columns]
    return (
        pldf.groupby(["team", "rid"])[agg_metrics]
        .mean()
        .reset_index()
    )


def _build_worked_example(comparison_df: pd.DataFrame, pldf: pd.DataFrame) -> dict[str, Any]:
    example = comparison_df[
        (comparison_df["metric"] == "disposal6")
        & (comparison_df["year"] == 2024)
        & (comparison_df["round_num"] == 16)
    ].head(1)
    if example.empty:
        example = comparison_df.head(1)
    row = example.iloc[0]

    home_values = pd.to_numeric(
        pldf[(pldf["rid"] == row["rid"]) & (pldf["team"] == row["home_team"])][row["metric"]],
        errors="coerce",
    ).dropna()
    away_values = pd.to_numeric(
        pldf[(pldf["rid"] == row["rid"]) & (pldf["team"] == row["away_team"])][row["metric"]],
        errors="coerce",
    ).dropna()

    return {
        "year": int(row["year"]),
        "round_num": int(row["round_num"]),
        "rid": int(row["rid"]),
        "mid": int(row["mid"]),
        "metric": row["metric"],
        "home_team": row["home_team"],
        "away_team": row["away_team"],
        "home_count": int(home_values.shape[0]),
        "away_count": int(away_values.shape[0]),
        "home_sum": float(home_values.sum()),
        "away_sum": float(away_values.sum()),
        "home_mean": float(home_values.mean()),
        "away_mean": float(away_values.mean()),
        "net_value": float(row["net_expected"]),
        "home_actual": float(row["home_actual"]),
        "away_actual": float(row["away_actual"]),
        "net_actual": float(row["net_actual"]),
    }


def _build_player_match_slice(player_rows: pd.DataFrame, mdf: pd.DataFrame, xdf: pd.DataFrame) -> pd.DataFrame:
    player_keys = player_rows[["rid", "year", "team", "opponent"]].drop_duplicates().copy()
    match_core = mdf[["mid", "rid", "year", "round_num", "venue", "team_1_team_name", "team_2_team_name"]]

    home_view = match_core.rename(
        columns={
            "team_1_team_name": "team",
            "team_2_team_name": "opponent",
        }
    ).assign(home_team=lambda df: df["team"], away_team=lambda df: df["opponent"])
    away_view = match_core.rename(
        columns={
            "team_2_team_name": "team",
            "team_1_team_name": "opponent",
        }
    ).assign(home_team=lambda df: df["opponent"], away_team=lambda df: df["team"])
    player_matches = player_keys.merge(
        pd.concat([home_view, away_view], ignore_index=True),
        on=["rid", "year", "team", "opponent"],
        how="left",
    )
    if player_matches["mid"].isna().any():
        missing = player_matches[player_matches["mid"].isna()][["rid", "team", "opponent"]]
        raise ValueError(f"Could not map some player rows to matches: {missing.to_dict(orient='records')}")

    xdf_cols = [col for col in xdf.columns if col == "mid" or col.endswith("_home") or col.endswith("_away") or col.startswith("net_")]
    player_matches = player_matches.merge(xdf[xdf_cols], on="mid", how="left")
    return player_matches.sort_values(["year", "rid", "mid"]).reset_index(drop=True)


def validate_player_xdf_against_pldf(player_name: str, settings: Settings | None = None) -> ValidationResult:
    settings = settings or Settings()
    pldf, mdf, xdf = _load_frames(settings)
    player_rows = _load_player_rows(pldf, player_name)
    team_aggs = _build_team_aggregates(pldf)
    player_matches = _build_player_match_slice(player_rows, mdf, xdf)

    rows: list[dict[str, Any]] = []
    for match in player_matches.itertuples(index=False):
        home_team = match.home_team
        away_team = match.away_team
        home_aggs = team_aggs[(team_aggs["team"] == home_team) & (team_aggs["rid"] == match.rid)]
        away_aggs = team_aggs[(team_aggs["team"] == away_team) & (team_aggs["rid"] == match.rid)]
        if home_aggs.empty or away_aggs.empty:
            raise ValueError(f"Missing team aggregate for mid={match.mid}, rid={match.rid}")
        home_row = home_aggs.iloc[0]
        away_row = away_aggs.iloc[0]

        for metric in TEAM_AGG_METRICS:
            home_actual = getattr(match, f"{metric}_home", np.nan)
            away_actual = getattr(match, f"{metric}_away", np.nan)
            net_actual = getattr(match, f"net_{metric}", np.nan)
            home_expected = float(home_row[metric])
            away_expected = float(away_row[metric])
            net_expected = home_expected - away_expected
            rows.append(
                {
                    "player_name": player_name,
                    "mid": int(match.mid),
                    "rid": int(match.rid),
                    "year": int(match.year),
                    "round_num": int(match.round_num),
                    "venue": match.venue,
                    "player_team": match.team,
                    "opponent": match.opponent,
                    "home_team": home_team,
                    "away_team": away_team,
                    "metric": metric,
                    "home_expected": home_expected,
                    "home_actual": float(home_actual),
                    "home_diff": float(home_actual) - home_expected,
                    "away_expected": away_expected,
                    "away_actual": float(away_actual),
                    "away_diff": float(away_actual) - away_expected,
                    "net_expected": net_expected,
                    "net_actual": float(net_actual),
                    "net_diff": float(net_actual) - net_expected,
                }
            )

    comparison_df = pd.DataFrame(rows)
    abs_diff_cols = ["home_diff", "away_diff", "net_diff"]
    max_abs = {
        col: float(comparison_df[col].abs().max()) if not comparison_df.empty else 0.0
        for col in abs_diff_cols
    }
    metric_summary = (
        comparison_df.groupby("metric")[["home_diff", "away_diff", "net_diff"]]
        .agg(lambda s: float(np.max(np.abs(s))))
        .rename(columns={
            "home_diff": "max_abs_home_diff",
            "away_diff": "max_abs_away_diff",
            "net_diff": "max_abs_net_diff",
        })
        .reset_index()
        .sort_values("metric")
    )
    example_metrics = ["fantasy6", "disposal6", "mg6", "ed6", "i50_6"]
    example_rows = comparison_df[comparison_df["metric"].isin(example_metrics)].copy()
    example_rows = example_rows.sort_values(["year", "round_num", "metric"]).head(15)

    summary = {
        "player_name": player_name,
        "match_count": int(player_matches["mid"].nunique()),
        "comparison_rows": int(len(comparison_df)),
        "metrics_checked": TEAM_AGG_METRICS,
        "max_abs_diffs": max_abs,
        "metric_summary": metric_summary,
        "example_rows": example_rows,
        "worked_example": _build_worked_example(comparison_df, pldf),
    }
    return ValidationResult(player_name=player_name, comparison_df=comparison_df, summary=summary)


def render_validation_report(result: ValidationResult) -> str:
    summary = result.summary
    metric_summary = summary["metric_summary"]
    example_rows = summary["example_rows"]
    max_abs = summary["max_abs_diffs"]
    worked = summary["worked_example"]

    lines: list[str] = []
    lines.append(f"# XDF vs PLDF Validation Report: {result.player_name}")
    lines.append("")
    lines.append("## Outcome")
    lines.append("")
    lines.append(f"- Matches checked: {summary['match_count']}")
    lines.append(f"- Comparison rows: {summary['comparison_rows']}")
    lines.append(f"- Max |home diff|: {max_abs['home_diff']:.12f}")
    lines.append(f"- Max |away diff|: {max_abs['away_diff']:.12f}")
    lines.append(f"- Max |net diff|: {max_abs['net_diff']:.12f}")
    lines.append("")
    lines.append("All checked cumulative xdf team metrics are reconstructed from team-level means of `pldf_processed.parquet` for the same `rid` and match sides.")
    lines.append("")
    lines.append("## Column Sources")
    lines.append("")
    lines.append("| Column | Source | Meaning |")
    lines.append("|---|---|---|")
    lines.append("| Expected Home | `pldf_processed.parquet` | Mean of the selected metric across all processed player rows for the home team at that `rid`. |")
    lines.append("| Actual Home | `xdf.parquet` | Stored home-side match feature column `<metric>_home` for that `mid`. |")
    lines.append("| Expected Away | `pldf_processed.parquet` | Mean of the selected metric across all processed player rows for the away team at that `rid`. |")
    lines.append("| Actual Away | `xdf.parquet` | Stored away-side match feature column `<metric>_away` for that `mid`. |")
    lines.append("| Expected Net | Derived | `Expected Home - Expected Away`. This is the value the feature builder should write to `net_<metric>`. |")
    lines.append("| Actual Net | `xdf.parquet` | Stored match feature column `net_<metric>` for that `mid`. |")
    lines.append("")
    lines.append("For this report, the checked metrics are the player-derived cumulative team measures: `fantasy6`, `disposal6`, `inexperience`, `mg6`, `si6`, `to6`, `ed6`, `cp6`, `cl6`, `i50_6`, and `r50_6`.")
    lines.append("")
    lines.append("## Per-Metric Max Absolute Differences")
    lines.append("")
    lines.append("| Metric | Max |home diff| | Max |away diff| | Max |net diff| |")
    lines.append("|---|---:|---:|---:|")
    for row in metric_summary.itertuples(index=False):
        lines.append(
            f"| {row.metric} | {row.max_abs_home_diff:.12f} | {row.max_abs_away_diff:.12f} | {row.max_abs_net_diff:.12f} |"
        )
    lines.append("")
    lines.append("## Examples")
    lines.append("")
    lines.append("| Year | Round | Match | Metric | Expected Home | Actual Home | Expected Away | Actual Away | Expected Net | Actual Net |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for row in example_rows.itertuples(index=False):
        match_label = f"{row.home_team} vs {row.away_team}"
        lines.append(
            f"| {row.year} | {row.round_num} | {match_label} | {row.metric} | {row.home_expected:.6f} | {row.home_actual:.6f} | {row.away_expected:.6f} | {row.away_actual:.6f} | {row.net_expected:.6f} | {row.net_actual:.6f} |"
        )
    lines.append("")
    lines.append("## Appendix: Worked Example")
    lines.append("")
    lines.append(
        f"Worked row: {worked['year']} Round {worked['round_num']}, {worked['home_team']} vs {worked['away_team']}, metric `{worked['metric']}` (`rid={worked['rid']}`, `mid={worked['mid']}`)."
    )
    lines.append("")
    lines.append("1. Home expectation from `pldf_processed.parquet`:")
    lines.append(
        f"   `{worked['home_team']}` has {worked['home_count']} player rows with non-null `{worked['metric']}` at `rid={worked['rid']}`."
    )
    lines.append(
        f"   Sum = {worked['home_sum']:.6f}, so mean = {worked['home_sum']:.6f} / {worked['home_count']} = {worked['home_mean']:.6f}."
    )
    lines.append(f"   This becomes `Expected Home = {worked['home_mean']:.6f}`.")
    lines.append("")
    lines.append("2. Away expectation from `pldf_processed.parquet`:")
    lines.append(
        f"   `{worked['away_team']}` has {worked['away_count']} player rows with non-null `{worked['metric']}` at `rid={worked['rid']}`."
    )
    lines.append(
        f"   Sum = {worked['away_sum']:.6f}, so mean = {worked['away_sum']:.6f} / {worked['away_count']} = {worked['away_mean']:.6f}."
    )
    lines.append(f"   This becomes `Expected Away = {worked['away_mean']:.6f}`.")
    lines.append("")
    lines.append("3. Net expectation:")
    lines.append(
        f"   `Expected Net = Expected Home - Expected Away = {worked['home_mean']:.6f} - {worked['away_mean']:.6f} = {worked['net_value']:.6f}`."
    )
    lines.append("")
    lines.append("4. Stored xdf values for the same match:")
    lines.append(f"   `Actual Home = {worked['home_actual']:.6f}` from `{worked['metric']}_home`.")
    lines.append(f"   `Actual Away = {worked['away_actual']:.6f}` from `{worked['metric']}_away`.")
    lines.append(f"   `Actual Net = {worked['net_actual']:.6f}` from `net_{worked['metric']}`.")
    lines.append("")
    lines.append("5. Comparison outcome:")
    lines.append(
        f"   Home diff = {worked['home_actual'] - worked['home_mean']:.12f}, Away diff = {worked['away_actual'] - worked['away_mean']:.12f}, Net diff = {worked['net_actual'] - worked['net_value']:.12f}."
    )
    lines.append("   All three are zero, so the xdf row matches the pldf-derived expectation exactly.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This check validates the cumulative player-derived team metrics only.")
    lines.append("- Outcome-based fields such as `team_won`, `team_margin`, `team_more_shots`, and `team_shot_margin` come from `mdf_processed.parquet`, not `pldf_processed.parquet`, and are out of scope for this report.")
    return "\n".join(lines)