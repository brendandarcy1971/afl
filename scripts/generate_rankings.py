"""Generate team rankings for the 2026 season.

Produces web/public/rankings_2026.json with:
  - Actual ladder (wins/losses/points/percentage from played games)
  - Strength margin (weighted rolling average margin vs any opponent)
  - Predicted total wins (actual + expected wins from remaining fixture)
  - Finals probability (Monte Carlo simulation of remaining season)

Usage:
    python3 scripts/generate_rankings.py
    python3 scripts/generate_rankings.py --sims 10000
    python3 scripts/generate_rankings.py --no-simulate   # skip Monte Carlo, faster
"""
import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings("ignore", message=r"X does not have valid feature names.*", category=UserWarning)

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year, resolve_public_data_path

PROJECT_ROOT = Path(__file__).parent.parent
CURRENT_YEAR = resolve_fixture_year()
FIXTURE_PATH = resolve_fixture_path(CURRENT_YEAR)
OUT_PATH = resolve_public_data_path("rankings", CURRENT_YEAR)

ALL_TEAMS = [
    "Adelaide", "Brisbane Lions", "Carlton", "Collingwood", "Essendon",
    "Fremantle", "Geelong", "Gold Coast", "Greater Western Sydney", "Hawthorn",
    "Melbourne", "North Melbourne", "Port Adelaide", "Richmond", "St Kilda",
    "Sydney", "West Coast", "Western Bulldogs",
]

FINALS_SPOTS = 8
QUIET = os.environ.get("AFL_QUIET", "").lower() in {"1", "true", "yes", "on"}


def log(message: str) -> None:
    if not QUIET:
        print(message)


def log_stage(step: int, total: int, label: str) -> None:
    print(f"[2027] {step}/{total} {label}")


def load_fixture() -> list[dict]:
    with open(FIXTURE_PATH) as f:
        return json.load(f)


def build_ladder(mdf: pd.DataFrame, year: int | None = None) -> dict:
    """Build actual ladder from played matches."""
    year = resolve_fixture_year(year)
    mdf_2026 = mdf[(mdf["year"] == year) & mdf["team_1_final_goals"].notna()].copy()

    ladder = {t: {"wins": 0, "losses": 0, "draws": 0, "points_for": 0, "points_against": 0} for t in ALL_TEAMS}

    for _, row in mdf_2026.iterrows():

        home = row["team_1_team_name"]
        away = row["team_2_team_name"]
        home_score = int(row["team_1_final_goals"]) * 6 + int(row["team_1_final_behinds"])
        away_score = int(row["team_2_final_goals"]) * 6 + int(row["team_2_final_behinds"])

        for t in [home, away]:
            if t not in ladder:
                ladder[t] = {"wins": 0, "losses": 0, "draws": 0, "points_for": 0, "points_against": 0}

        if home_score > away_score:
            ladder[home]["wins"] += 1
            ladder[away]["losses"] += 1
        elif away_score > home_score:
            ladder[away]["wins"] += 1
            ladder[home]["losses"] += 1
        else:
            ladder[home]["draws"] += 1
            ladder[away]["draws"] += 1

        ladder[home]["points_for"] += home_score
        ladder[home]["points_against"] += away_score
        ladder[away]["points_for"] += away_score
        ladder[away]["points_against"] += home_score

    return ladder


def get_recent_form(mdf: pd.DataFrame, team: str, n: int = 5, year: int | None = None) -> list[str]:
    """Return last n results as ['W','L','W',...] for a team."""
    year = resolve_fixture_year(year)
    mdf_2026 = mdf[mdf["year"] == year].copy()
    team_games = mdf_2026[
        ((mdf_2026["team_1_team_name"] == team) | (mdf_2026["team_2_team_name"] == team)) &
        mdf_2026["team_1_final_goals"].notna()
    ].sort_values("rid").tail(n)

    form = []
    for _, row in team_games.iterrows():
        home_score = int(row["team_1_final_goals"]) * 6 + int(row["team_1_final_behinds"])
        away_score = int(row["team_2_final_goals"]) * 6 + int(row["team_2_final_behinds"])
        if row["team_1_team_name"] == team:
            if home_score > away_score:
                form.append("W")
            elif home_score < away_score:
                form.append("L")
            else:
                form.append("D")
        else:
            if away_score > home_score:
                form.append("W")
            elif away_score < home_score:
                form.append("L")
            else:
                form.append("D")
    return form


def get_strength_margin(mdf: pd.DataFrame, team: str, year: int | None = None, n: int = 20, decay: float = 0.9) -> float:
    """
    Compute weighted rolling average margin for a team (positive = winning).
    Uses exponential decay weighting (most recent game has highest weight).
    """
    year = resolve_fixture_year(year)
    mdf_year = mdf[mdf["year"] == year].copy()
    team_games = mdf_year[
        ((mdf_year["team_1_team_name"] == team) | (mdf_year["team_2_team_name"] == team)) &
        mdf_year["team_1_final_goals"].notna()
    ].sort_values("rid").tail(n)

    if team_games.empty:
        # Fall back to all years if no 2026 data yet
        all_games = mdf[
            ((mdf["team_1_team_name"] == team) | (mdf["team_2_team_name"] == team)) &
            mdf["team_1_final_goals"].notna()
        ].sort_values("rid").tail(n)
        team_games = all_games

    if team_games.empty:
        return 0.0

    num = len(team_games)
    weights = [decay ** (num - 1 - i) for i in range(num)]
    total_weight = sum(weights)
    total_margin = 0.0

    for i, (_, row) in enumerate(team_games.iterrows()):
        home_score = int(row["team_1_final_goals"]) * 6 + int(row["team_1_final_behinds"])
        away_score = int(row["team_2_final_goals"]) * 6 + int(row["team_2_final_behinds"])
        if row["team_1_team_name"] == team:
            margin = home_score - away_score
        else:
            margin = away_score - home_score
        total_margin += margin * weights[i]

    return round(total_margin / total_weight, 2) if total_weight > 0 else 0.0


def get_remaining_fixture(fixture: list[dict], mdf: pd.DataFrame, year: int | None = None) -> list[dict]:
    """Return fixture games that haven't been played yet."""
    year = resolve_fixture_year(year)
    played_mids = set(
        int(row["mid"])
        for _, row in mdf[mdf["year"] == year].iterrows()
        if pd.notna(row.get("team_1_final_goals"))
    )
    remaining = []
    for game in fixture:
        if game.get("mid") and int(game["mid"]) not in played_mids:
            remaining.append(game)
    return remaining


def predict_remaining_games(remaining: list[dict]) -> list[dict]:
    """
    Run Phase NN predictions for all remaining fixture games.
    Returns list of dicts with home_team, away_team, home_win_prob.
    """
    if not remaining:
        return []

    from collections import defaultdict
    from scripts.generate_phase_web_data import PhaseWebDataGenerator
    from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer

    try:
        generator = PhaseWebDataGenerator()
    except Exception as e:
        print(f"  Warning: could not load Phase NN — falling back to 0.5: {e}")
        return [
            {"mid": g["mid"], "rid": g["rid"], "round_name": g["RoundName"],
             "home_team": g["HomeTeam"], "away_team": g["AwayTeam"], "home_win_prob": 0.5}
            for g in remaining
        ]

    by_rid = defaultdict(list)
    rid_to_name = {}
    for g in remaining:
        rid = g["rid"]
        by_rid[rid].append(g)
        rid_to_name[rid] = g["RoundName"]

    results = []
    for rid in sorted(by_rid.keys()):
        games = by_rid[rid]
        round_name = rid_to_name[rid]
        matches = [(g["HomeTeam"], g["AwayTeam"], g["Location"]) for g in games]

        try:
            feature_engineer = TeamFeatureEngineer()
            feature_engineer._prediction_round_name = round_name
            features_df = feature_engineer.engineer_prediction_features(
                target_round=rid,
                suggested_matches=matches,
                save=False,
            )
            X = generator._prepare_X(features_df)

            for i, g in enumerate(games):
                win_prob, _, _, _ = generator._predict_match(X[i])
                results.append({
                    "mid": g["mid"],
                    "rid": rid,
                    "round_name": round_name,
                    "home_team": g["HomeTeam"],
                    "away_team": g["AwayTeam"],
                    "home_win_prob": float(win_prob),
                })
        except Exception as e:
            print(f"  Warning: could not predict {round_name} (rid={rid}): {e}")
            for g in games:
                results.append({
                    "mid": g["mid"],
                    "rid": rid,
                    "round_name": round_name,
                    "home_team": g["HomeTeam"],
                    "away_team": g["AwayTeam"],
                    "home_win_prob": 0.5,
                })

    return results


def simulate_season(ladder: dict, predicted_games: list[dict], n_sims: int = 10000) -> dict[str, float]:
    """
    Monte Carlo simulation of remaining season.
    Returns dict of team -> probability of finishing top 8.
    """
    if not predicted_games:
        # All games played — just check who's in top 8
        ranked = sorted(ALL_TEAMS, key=lambda t: (
            ladder.get(t, {}).get("wins", 0) * 4 + ladder.get(t, {}).get("draws", 0) * 2,
            ladder.get(t, {}).get("points_for", 0) /
            max(ladder.get(t, {}).get("points_against", 1), 1)
        ), reverse=True)
        return {t: (1.0 if t in ranked[:FINALS_SPOTS] else 0.0) for t in ALL_TEAMS}

    home_teams = np.array([g["home_team"] for g in predicted_games])
    away_teams = np.array([g["away_team"] for g in predicted_games])
    home_probs = np.array([g["home_win_prob"] for g in predicted_games])

    # Base wins/losses/draws/points from actual ladder
    base_wins = {t: ladder.get(t, {}).get("wins", 0) for t in ALL_TEAMS}
    base_draws = {t: ladder.get(t, {}).get("draws", 0) for t in ALL_TEAMS}
    base_pf = {t: ladder.get(t, {}).get("points_for", 0) for t in ALL_TEAMS}
    base_pa = {t: ladder.get(t, {}).get("points_against", 0) for t in ALL_TEAMS}

    # Pre-compute team index
    team_idx = {t: i for i, t in enumerate(ALL_TEAMS)}
    n_teams = len(ALL_TEAMS)
    n_games = len(predicted_games)

    finals_count = np.zeros(n_teams, dtype=np.int32)

    rng = np.random.default_rng(42)

    for _ in range(n_sims):
        wins = np.array([base_wins[t] for t in ALL_TEAMS], dtype=np.float32)
        draws = np.array([base_draws[t] for t in ALL_TEAMS], dtype=np.float32)
        pf = np.array([base_pf[t] for t in ALL_TEAMS], dtype=np.float32)
        pa = np.array([base_pa[t] for t in ALL_TEAMS], dtype=np.float32)

        # Simulate each game
        rolls = rng.random(n_games)
        home_wins_sim = rolls < home_probs

        for j in range(n_games):
            hi = team_idx.get(home_teams[j])
            ai = team_idx.get(away_teams[j])
            if hi is None or ai is None:
                continue
            if home_wins_sim[j]:
                wins[hi] += 1
            else:
                wins[ai] += 1
            # Use average margin as proxy for scoring (50 pts avg game)
            pf[hi] += 85
            pa[ai] += 85
            pf[ai] += 70
            pa[hi] += 70

        points = wins * 4 + draws * 2
        pct = np.where(pa > 0, pf / pa, 1.0)
        order = np.lexsort((pct, points))[::-1]
        for pos in range(FINALS_SPOTS):
            finals_count[order[pos]] += 1

    return {ALL_TEAMS[i]: round(finals_count[i] / n_sims, 4) for i in range(n_teams)}


def get_current_round(mdf: pd.DataFrame, fixture: list[dict], year: int | None = None) -> str:
    """Return the most recent completed round name."""
    year = resolve_fixture_year(year)
    mdf_year = mdf[(mdf["year"] == year) & mdf["team_1_final_goals"].notna()]
    if mdf_year.empty:
        return "Pre-season"
    max_rid = int(mdf_year["rid"].max())
    # Map rid to round name via fixture
    for game in fixture:
        if game["rid"] == max_rid:
            return game["RoundName"]
    return f"RID {max_rid}"


def main():
    parser = argparse.ArgumentParser(description="Generate AFL team rankings for the active fixture year")
    parser.add_argument("--sims", type=int, default=10000, help="Monte Carlo simulations (default: 10000)")
    parser.add_argument("--no-simulate", action="store_true", help="Skip Monte Carlo, use 0.5 as placeholder")
    args = parser.parse_args()

    settings = Settings()
    mdf_path = settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet"

    if not mdf_path.exists():
        print("mdf_processed.parquet not found. Run `make process` first.")
        sys.exit(1)

    mdf = pd.read_parquet(mdf_path)
    fixture = load_fixture()

    log_stage(1, 4, "Load ladder data + fixture")
    ladder = build_ladder(mdf)

    played_counts = {t: ladder[t]["wins"] + ladder[t]["losses"] + ladder[t]["draws"] for t in ALL_TEAMS}
    total_played = sum(played_counts.values()) // 2
    log(f"  {total_played} games played in {CURRENT_YEAR}")

    log_stage(2, 4, "Compute strength margins + form")
    strength = {t: get_strength_margin(mdf, t) for t in ALL_TEAMS}
    form = {t: get_recent_form(mdf, t) for t in ALL_TEAMS}

    log_stage(3, 4, "Predict remaining games")
    remaining = get_remaining_fixture(fixture, mdf)
    log(f"  {len(remaining)} games remaining")
    predicted_games = predict_remaining_games(remaining)

    # Expected additional wins per team
    expected_extra_wins = {t: 0.0 for t in ALL_TEAMS}
    for g in predicted_games:
        if g["home_team"] in expected_extra_wins:
            expected_extra_wins[g["home_team"]] += g["home_win_prob"]
        if g["away_team"] in expected_extra_wins:
            expected_extra_wins[g["away_team"]] += 1 - g["home_win_prob"]

    log_stage(4, 4, "Refresh rankings + ladder")
    log(f"Running Monte Carlo simulation ({args.sims} sims)...")
    if args.no_simulate:
        finals_prob = {t: None for t in ALL_TEAMS}
    else:
        finals_prob = simulate_season(ladder, predicted_games, n_sims=args.sims)

    # Build output
    current_round = get_current_round(mdf, fixture)

    teams_out = []
    for team in ALL_TEAMS:
        w = ladder[team]["wins"]
        l = ladder[team]["losses"]
        d = ladder[team]["draws"]
        pf = ladder[team]["points_for"]
        pa = ladder[team]["points_against"]
        pts = w * 4 + d * 2
        pct = round(100 * pf / pa, 1) if pa > 0 else None
        pred_total_wins = round(w + expected_extra_wins[team], 1)

        teams_out.append({
            "team": team,
            "wins": w,
            "losses": l,
            "draws": d,
            "points": pts,
            "percentage": pct,
            "strength_margin": strength[team],
            "predicted_total_wins": pred_total_wins,
            "finals_probability": finals_prob[team],
            "recent_form": form[team],
        })

    # If no games have been played yet, rank by the current prediction market rather than
    # the arbitrary ALL_TEAMS order. Once actual results exist, fall back to the real ladder.
    games_played = sum(ladder[t]["wins"] + ladder[t]["losses"] + ladder[t]["draws"] for t in ALL_TEAMS) // 2
    if games_played == 0:
        teams_out.sort(key=lambda x: (x["predicted_total_wins"], x["finals_probability"] or 0, x["strength_margin"] or 0), reverse=True)
    else:
        teams_out.sort(key=lambda x: (x["points"], x["percentage"] or 0), reverse=True)
    for i, t in enumerate(teams_out):
        t["ladder_position"] = i + 1

    # Assign predicted ladder position by predicted_total_wins then actual points then percentage
    pred_sorted = sorted(teams_out, key=lambda x: (x["predicted_total_wins"], x["points"], x["percentage"] or 0), reverse=True)
    for i, t in enumerate(pred_sorted):
        t["predicted_ladder_position"] = i + 1

    output = {
        "season": CURRENT_YEAR,
        "current_round": current_round,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "simulations": args.sims if not args.no_simulate else 0,
        "teams": teams_out,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'Rank':<4} {'Team':<26} {'W':>3} {'L':>3} {'Pts':>4} {'Pred W':>7} {'Finals':>7}")
    print(f"  {'─'*58}")
    for t in teams_out:
        fp = f"{t['finals_probability']:.0%}" if t["finals_probability"] is not None else "—"
        sep = "──" if t["ladder_position"] == FINALS_SPOTS else "  "
        print(f"{sep}{t['ladder_position']:2d}. {t['team']:<26} {t['wins']:>3} {t['losses']:>3} {t['points']:>4} {t['predicted_total_wins']:>7} {fp:>7}")

    print(f"\nWritten to {OUT_PATH}")


if __name__ == "__main__":
    main()
