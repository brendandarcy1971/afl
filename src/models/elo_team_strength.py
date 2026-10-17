"""Helpers for dynamic Elo-style team ratings used in the hybrid phase NN.

This intentionally stays lightweight: it computes a chronology-safe rating state
for each team based on prior match results, then exposes compact per-match
features that can be fed into the network as part of the team_strength_context
phase.
"""

from __future__ import annotations

from collections import defaultdict
from typing import DefaultDict, Iterable

import numpy as np
import pandas as pd


DEFAULT_INITIAL_RATING = 1500.0
DEFAULT_K_FACTOR = 24.0
DEFAULT_HOME_ADVANTAGE = 30.0


def _team_name_from_row(row: pd.Series) -> tuple[str | None, str | None]:
    home_team = row.get("home_team")
    away_team = row.get("away_team")
    if home_team is not None and away_team is not None:
        return home_team, away_team

    home_team = row.get("team_1_team_name")
    away_team = row.get("team_2_team_name")
    if home_team is not None and away_team is not None:
        return home_team, away_team

    return None, None


def _score_from_row(row: pd.Series, side: str) -> float:
    if side == "home":
        goals = row.get("team_1_final_goals", row.get("home_score", row.get("home_goals", 0.0)))
        behinds = row.get("team_1_final_behinds", row.get("home_behinds", 0.0))
    else:
        goals = row.get("team_2_final_goals", row.get("away_score", row.get("away_goals", 0.0)))
        behinds = row.get("team_2_final_behinds", row.get("away_behinds", 0.0))
    return float(goals) * 6.0 + float(behinds)


def _recent_mean(history: Iterable[float], window: int) -> float:
    items = list(history)[-window:]
    if not items:
        return 0.0
    return float(np.mean(items))


def build_dynamic_elo_features(
    matches: pd.DataFrame,
    *,
    initial_rating: float = DEFAULT_INITIAL_RATING,
    k_factor: float = DEFAULT_K_FACTOR,
    home_advantage: float = DEFAULT_HOME_ADVANTAGE,
    windows: tuple[int, ...] = (5, 20),
) -> pd.DataFrame:
    """Build chronology-safe Elo-style features for AFL matches.

    The rating is updated in chronological order using prior results only. This is
    the Phase 2/3 implementation from the hybrid plan: a learned-rating signal and
    a dynamic update loop that feeds recent form / rating differential into the
    network.
    """
    if matches.empty:
        return matches.copy()

    df = matches.copy().reset_index(drop=True)
    if "date" in df.columns:
        df = df.sort_values(["year", "date", "mid"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.sort_values(["year", "mid"], kind="mergesort").reset_index(drop=True)

    ratings: dict[str, float] = {}
    recent_history: DefaultDict[str, list[float]] = defaultdict(list)
    rows: list[dict] = []

    for _, row in df.iterrows():
        home_team, away_team = _team_name_from_row(row)
        if home_team is None or away_team is None:
            continue

        home_rating = ratings.get(home_team, initial_rating)
        away_rating = ratings.get(away_team, initial_rating)
        home_expected = 1.0 / (1.0 + 10.0 ** ((away_rating - home_rating - home_advantage) / 400.0))
        away_expected = 1.0 - home_expected

        home_score = _score_from_row(row, "home")
        away_score = _score_from_row(row, "away")
        actual_home = 0.5 if home_score == away_score else (1.0 if home_score > away_score else 0.0)
        actual_away = 1.0 - actual_home

        home_form_5 = _recent_mean(recent_history[home_team], 5)
        away_form_5 = _recent_mean(recent_history[away_team], 5)
        home_form_20 = _recent_mean(recent_history[home_team], 20)
        away_form_20 = _recent_mean(recent_history[away_team], 20)

        # Phase 2: learned rating embeddings / state features.
        # Include the home ground edge so the rating differential is not forced to
        # zero when both teams start from the same initial rating.
        team_rating_diff = (home_rating + home_advantage) - away_rating
        team_rating_trend = (home_form_5 - away_form_5) + 0.1 * (team_rating_diff / 100.0)

        rows.append(
            {
                "mid": row.get("mid"),
                "home_team_rating": home_rating,
                "away_team_rating": away_rating,
                "team_rating_diff": team_rating_diff,
                "home_recent_form_5": home_form_5,
                "away_recent_form_5": away_form_5,
                "home_recent_form_20": home_form_20,
                "away_recent_form_20": away_form_20,
                "team_rating_trend": team_rating_trend,
                "home_elo_expected": home_expected,
                "away_elo_expected": away_expected,
                "home_elo_actual": actual_home,
                "away_elo_actual": actual_away,
            }
        )

        # Phase 3: dynamic update step based on prior match outcomes only.
        ratings[home_team] = home_rating + k_factor * (actual_home - home_expected)
        ratings[away_team] = away_rating + k_factor * (actual_away - away_expected)
        recent_history[home_team].append(actual_home)
        recent_history[away_team].append(actual_away)
        if len(recent_history[home_team]) > max(windows):
            recent_history[home_team] = recent_history[home_team][-max(windows):]
        if len(recent_history[away_team]) > max(windows):
            recent_history[away_team] = recent_history[away_team][-max(windows):]

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Preserve all original rows, even if some rows were skipped for missing IDs.
    output = df[[col for col in ["mid", "year", "date"] if col in df.columns]].copy()
    if "mid" in output.columns:
        output = output.merge(result, on="mid", how="left")
    else:
        output = pd.concat([output, result], axis=1)

    # Fill any unmatched rows in case the row was skipped due to missing metadata.
    for col in [
        "home_team_rating",
        "away_team_rating",
        "team_rating_diff",
        "home_recent_form_5",
        "away_recent_form_5",
        "home_recent_form_20",
        "away_recent_form_20",
        "team_rating_trend",
    ]:
        if col in output.columns:
            output[col] = pd.to_numeric(output[col], errors="coerce").fillna(0.0)
        else:
            output[col] = 0.0

    return output
