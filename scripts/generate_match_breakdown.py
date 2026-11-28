#!/usr/bin/env python3
"""
Generate a detailed bottom-up prediction breakdown for a single match.

Usage:
    python3 scripts/generate_match_breakdown.py --round "Opening Round" --match "Sydney vs Carlton"
    python3 scripts/generate_match_breakdown.py --round "Opening Round" --match "Sydney vs Carlton" --save
"""

import sys
import json
import argparse
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Settings

DATA_DIR = Path(__file__).parent.parent / "data" / "processed" / "v1"
LINEUPS_FILE = Path(__file__).parent.parent / "data" / "raw" / "next_round_lineups.json"
NEXT_ROUND_FILE = Path(__file__).parent.parent / "web" / "public" / "next_round.json"

# Ordered feature names that feed into the model (imputer input order)
MODEL_FEATURE_NAMES = [
    "net_fantasy6", "net_disposal6", "net_inexperience", "net_team_won",
    "net_team_margin", "net_team_more_shots", "net_team_shot_margin",
    "away_team_travel", "net_advantage_count",
    "net_mg6", "net_si6", "net_to6", "net_ed6",
    "z_home_fantasy6", "z_away_fantasy6",
    "z_home_disposal6", "z_away_disposal6", "z_home_inexperience",
    "z_away_inexperience", "z_home_team_won", "z_away_team_won",
    "z_home_team_margin", "z_away_team_margin", "z_home_team_more_shots",
    "z_away_team_more_shots", "z_home_team_shot_margin", "z_away_team_shot_margin",
    "z_home_mg6", "z_away_mg6", "z_home_si6", "z_away_si6",
    "z_home_to6", "z_away_to6", "z_home_ed6", "z_away_ed6",
]

FEATURE_LABELS = {
    "net_fantasy6":           "Fantasy Score (6gm avg)",
    "net_disposal6":          "Disposals (6gm avg)",
    "net_inexperience":       "Inexperience",
    "net_team_won":           "Recent Wins",
    "net_team_margin":        "Avg Margin",
    "net_team_more_shots":    "More Scoring Shots",
    "net_team_shot_margin":   "Shot Margin",
    "away_team_travel":       "Away Travel Disadvantage",
    "net_advantage_count":    "Overall Advantage Count",
    "net_mg6":                "Metres Gained (6gm avg)",
    "net_si6":                "Score Involvements (6gm avg)",
    "net_to6":                "Turnovers (6gm avg)",
    "net_ed6":                "Effective Disposals (6gm avg)",
    "z_home_fantasy6":        "Home Fantasy (z)",
    "z_away_fantasy6":        "Away Fantasy (z)",
    "z_home_disposal6":       "Home Disposals (z)",
    "z_away_disposal6":       "Away Disposals (z)",
    "z_home_inexperience":    "Home Inexperience (z)",
    "z_away_inexperience":    "Away Inexperience (z)",
    "z_home_team_won":        "Home Wins (z)",
    "z_away_team_won":        "Away Wins (z)",
    "z_home_team_margin":     "Home Margin (z)",
    "z_away_team_margin":     "Away Margin (z)",
    "z_home_team_more_shots": "Home Shots (z)",
    "z_away_team_more_shots": "Away Shots (z)",
    "z_home_team_shot_margin":"Home Shot Margin (z)",
    "z_away_team_shot_margin":"Away Shot Margin (z)",
    "z_home_mg6":             "Home Metres Gained (z)",
    "z_away_mg6":             "Away Metres Gained (z)",
    "z_home_si6":             "Home Score Involvements (z)",
    "z_away_si6":             "Away Score Involvements (z)",
    "z_home_to6":             "Home Turnovers (z)",
    "z_away_to6":             "Away Turnovers (z)",
    "z_home_ed6":             "Home Effective Disposals (z)",
    "z_away_ed6":             "Away Effective Disposals (z)",
}

LEAGUE_MEDIANS = {
    # Approximate historical medians — used to derive z-scores from net values
    # when xdf doesn't provide them directly
    "fantasy6": 2400.0,
    "disposal6": 380.0,
    "inexperience": 200.0,
    "team_won": 10.0,
    "team_margin": 200.0,
    "team_more_shots": 5.0,
    "team_shot_margin": 10.0,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_next_round(round_name: str) -> dict:
    data = json.loads(NEXT_ROUND_FILE.read_text())
    if data.get("round_name") != round_name:
        raise ValueError(
            f"next_round.json is for '{data.get('round_name')}', not '{round_name}'. "
            "Run make predict first."
        )
    return data


def find_match(round_data: dict, match_str: str) -> dict:
    parts = [p.strip() for p in match_str.split("vs")]
    if len(parts) != 2:
        raise ValueError(f"Match string must be 'Home vs Away', got: {match_str}")
    home, away = parts
    for m in round_data["matches"]:
        if m["home_team"].lower() == home.lower() and m["away_team"].lower() == away.lower():
            return m
    teams = [(m["home_team"], m["away_team"]) for m in round_data["matches"]]
    raise ValueError(f"Match '{match_str}' not found. Available: {teams}")


def load_lineups(round_name: str) -> dict:
    lineups = json.loads(LINEUPS_FILE.read_text())
    result = {}
    for entry in lineups:
        if entry.get("RoundName") == round_name:
            result[entry["team"]] = entry["players"]
    return result


def load_player_stats(teams: list, rid: int) -> pd.DataFrame:
    pldf = pd.read_parquet(DATA_DIR / "pldf_processed.parquet")
    pldf = pldf[pldf["team"].isin(teams) & (pldf["rid"] < rid)]
    pldf = pldf.sort_values("rid").groupby(["player_name", "team"]).last().reset_index()
    return pldf


def load_team_features(mid: int) -> pd.Series | None:
    """Load features from xdf_prediction parquet (fallback only)."""
    pred_files = list(DATA_DIR.glob("xdf_prediction_round_*.parquet"))
    for f in pred_files:
        df = pd.read_parquet(f)
        if "mid" in df.columns and mid in df["mid"].values:
            return df[df["mid"] == mid].iloc[0]
    return None


def load_features_from_pipeline(round_name: str, match: dict) -> pd.Series | None:
    """
    Re-run the prediction feature engineering pipeline to get the full
    feature row (including z-scores, net_advantage_count) for this match.
    """
    try:
        import json as _json
        from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
        from scripts.fixture_paths import resolve_fixture_path

        fixture_path = resolve_fixture_path()
        all_matches = _json.loads(fixture_path.read_text())
        round_matches = [m for m in all_matches if m["RoundName"] == round_name]
        if not round_matches:
            return None

        rid = round_matches[0]["rid"]
        matches = [(m["HomeTeam"], m["AwayTeam"], m["Location"]) for m in round_matches]

        pipeline = SimplePredictionPipeline()
        result = pipeline.predict_matches(
            matches=matches,
            target_round=rid,
            save_report=False,
            round_name=round_name,
        )

        features_df = result.get("features")
        if features_df is None or features_df.empty:
            return None

        # Find the row for our match
        home = match["home_team"]
        away = match["away_team"]
        row = features_df[
            (features_df["home_team"] == home) & (features_df["away_team"] == away)
        ]
        if row.empty:
            return None
        return row.iloc[0]

    except Exception as e:
        print(f"  (Could not load features from pipeline: {e})")
        return None


def load_model_artifacts():
    model = joblib.load(DATA_DIR / "model.pkl")
    imputer = joblib.load(DATA_DIR / "imputer.pkl")
    feature_bins = joblib.load(DATA_DIR / "feature_bins.pkl")
    scaler_path = DATA_DIR / "scaler.pkl"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    return model, imputer, scaler, feature_bins


# ---------------------------------------------------------------------------
# Model contribution analysis
# ---------------------------------------------------------------------------

def compute_binned_feature(raw_val: float, bins: np.ndarray) -> float:
    """Quantile-bin a value using the stored bin edges."""
    n_bins = len(bins) - 1
    idx = np.searchsorted(bins, raw_val, side="right") - 1
    idx = np.clip(idx, 0, n_bins - 1)
    # Return the bin midpoint normalised to [0, 1]
    return idx / max(n_bins - 1, 1)


def prepare_feature_vector(features: pd.Series, imputer, feature_bins: dict) -> tuple[np.ndarray, dict] | tuple[None, None]:
    """
    Re-create the exact feature vector the model received at prediction time.

    The pipeline is:
      raw net values  →  impute missing  →  quantile-bin each feature  →  [1, f1, f2, ...] (bias)

    Returns (feature_vec, raw_values_map) where raw_values_map maps fname → raw value before binning.
    """
    row = {}
    for fname in MODEL_FEATURE_NAMES:
        if fname in features.index and not pd.isna(features[fname]):
            row[fname] = float(features[fname])
        else:
            row[fname] = np.nan

    # Build imputer input array in training order
    feature_order = list(imputer.feature_names_in_)
    raw_arr = np.array([[row.get(f, np.nan) for f in feature_order]])
    imputed = imputer.transform(raw_arr)[0]

    # Store raw (imputed) values before binning
    raw_values_map = {fname: imputed[i] for i, fname in enumerate(feature_order)}

    # Apply quantile binning
    binned = []
    for i, fname in enumerate(feature_order):
        val = imputed[i]
        if fname in feature_bins:
            val = compute_binned_feature(val, feature_bins[fname])
        binned.append(val)

    # Append binary features (passed through raw, after imputer features)
    travel_val = float(features["away_team_travel"]) if "away_team_travel" in features.index and not pd.isna(features["away_team_travel"]) else 0.0
    raw_values_map["away_team_travel"] = travel_val
    binned.append(travel_val)

    # Add bias term
    return np.array([1.0] + binned), raw_values_map


def compute_logit_contributions(
    feature_vec: np.ndarray,
    raw_values_map: dict,
    model,
    imputer,
    home: str,
    away: str,
) -> list[dict]:
    """
    For each feature, compute coef × binned_value and determine which team it favours.
    Returns a list sorted by absolute contribution descending.
    Each entry includes raw_value (before binning) and binned_value for display.
    """
    lm = model.named_steps["logisticmodell1"]
    coefs = lm.coef_  # [bias, f1, f2, ...]

    feature_order = list(imputer.feature_names_in_)

    contributions = []

    # Intercept (home ground advantage — always 1.0, no binning)
    intercept_val = coefs[0] * feature_vec[0]
    contributions.append({
        "feature": "intercept",
        "label": "Home Ground Advantage",
        "raw_value": None,
        "binned_value": 1.0,
        "coef": coefs[0],
        "contribution": intercept_val,
        "abs_contribution": abs(intercept_val),
        "favours": home if intercept_val > 0 else away,
    })

    # Imputer-ordered continuous/binned features
    for i, fname in enumerate(feature_order):
        coef = coefs[i + 1]  # +1 because coef[0] is bias
        binned_val = feature_vec[i + 1]
        raw_val = raw_values_map.get(fname)
        contrib = coef * binned_val

        is_away = fname.startswith("z_away_")
        is_inexperience = "inexperience" in fname

        if is_away:
            favours = away if contrib > 0 else home
        elif is_inexperience:
            favours = home if contrib < 0 else away
        else:
            favours = home if contrib > 0 else away

        contributions.append({
            "feature": fname,
            "label": FEATURE_LABELS.get(fname, fname),
            "raw_value": raw_val,
            "binned_value": binned_val,
            "coef": coef,
            "contribution": contrib,
            "abs_contribution": abs(contrib),
            "favours": favours,
        })

    # Binary features appended after imputer features (away_team_travel at coef index n+1)
    binary_offset = len(feature_order) + 1  # +1 for bias
    if len(coefs) > binary_offset:
        travel_coef = coefs[binary_offset]
        travel_val = raw_values_map.get("away_team_travel", 0.0)
        travel_contrib = travel_coef * travel_val
        # travel=1 means away team is travelling → positive coef favours home
        contributions.append({
            "feature": "away_team_travel",
            "label": FEATURE_LABELS.get("away_team_travel", "Away Travel Disadvantage"),
            "raw_value": travel_val,
            "binned_value": travel_val,
            "coef": travel_coef,
            "contribution": travel_contrib,
            "abs_contribution": abs(travel_contrib),
            "favours": home if travel_contrib > 0 else (away if travel_contrib < 0 else "Even"),
        })

    contributions.sort(key=lambda x: x["abs_contribution"], reverse=True)
    return contributions


# ---------------------------------------------------------------------------
# Player analysis
# ---------------------------------------------------------------------------

def analyse_players(team: str, players: list, player_stats: pd.DataFrame) -> list[dict]:
    """Return per-player stats rows, sorted by fantasy6 descending."""
    team_stats = player_stats[player_stats["team"] == team]
    rows = []
    for player in players:
        row = team_stats[team_stats["player_name"] == player]
        if row.empty:
            rows.append({"name": player, "fantasy6": None, "disposal6": None, "games": None,
                         "kicks": None, "marks": None, "tackles": None, "goals": None})
        else:
            r = row.iloc[0]
            rows.append({
                "name": player,
                "fantasy6": r.get("fantasy6"),
                "disposal6": r.get("disposal6"),
                "games": r.get("games_played"),
                "kicks": r.get("kicks"),
                "marks": r.get("marks"),
                "tackles": r.get("tackles"),
                "goals": r.get("goals"),
            })
    rows.sort(key=lambda x: x["fantasy6"] if x["fantasy6"] is not None else -9999, reverse=True)
    return rows


def player_contribution_to_team(player_rows: list) -> dict:
    """Compute team aggregate stats and each player's % contribution to team fantasy total."""
    known = [r for r in player_rows if r["fantasy6"] is not None]
    if not known:
        return {}

    total_f6 = sum(r["fantasy6"] for r in known)
    total_d6 = sum(r["disposal6"] for r in known if r["disposal6"] is not None)
    n = len(known)

    for r in known:
        r["pct_of_team"] = r["fantasy6"] / total_f6 * 100 if total_f6 > 0 else 0

    return {
        "avg_fantasy6": total_f6 / n,
        "avg_disposal6": total_d6 / n if n > 0 else None,
        "total_fantasy6": total_f6,
        "n_players": n,
        "rookies": sum(1 for r in known if r["games"] is not None and r["games"] < 20),
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def pct(val: float) -> str:
    return f"{val:.0%}"


def bar(val: float, total: float, width: int = 20) -> str:
    """Simple text bar proportional to val/total."""
    if total <= 0:
        return ""
    filled = int(round(val / total * width))
    filled = max(0, min(filled, width))
    return "█" * filled + "░" * (width - filled)


def section_header(title: str, width: int = 70) -> str:
    return f"\n{'═' * width}\n  {title}\n{'═' * width}"


def sub_header(title: str, width: int = 70) -> str:
    return f"\n  ── {title} {'─' * max(0, width - len(title) - 6)}"


def fmt(val, decimals: int = 1) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.{decimals}f}"


def fmt_int(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return str(int(val))


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def section_prediction_headline(match: dict, home: str, away: str) -> str:
    pred = match["prediction"]
    winner = pred["predicted_winner"]
    home_prob = pred["home_win_prob"]
    away_prob = pred["away_win_prob"]
    conf = pred["confidence"].upper()
    venue = match.get("venue", "")

    loser = away if winner == home else home
    loser_prob = away_prob if winner == home else home_prob
    winner_prob = home_prob if winner == home else away_prob

    bar_w = 40
    home_fill = int(round(home_prob * bar_w))
    away_fill = bar_w - home_fill

    lines = [
        section_header(f"MATCH PREDICTION BREAKDOWN", 70),
        f"",
        f"  {home}  vs  {away}",
        f"  Venue: {venue}",
        f"",
        f"  {'PREDICTED WINNER':20}  {winner}",
        f"  {'HOME WIN CHANCE':20}  {pct(home_prob)}",
        f"  {'AWAY WIN CHANCE':20}  {pct(away_prob)}",
        f"  {'CONFIDENCE':20}  {conf}",
        f"",
        f"  {'':18} {home:<20} {away}",
        f"  Probability:       {'█' * home_fill}{'░' * away_fill}",
        f"  {'':18} {pct(home_prob):<20} {pct(away_prob)}",
    ]
    return "\n".join(lines)


def _fmt_raw(raw_val, fname: str) -> str:
    """Format raw pre-binning value for display."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return "  N/A"
    if fname == "away_team_travel":
        return "yes" if raw_val >= 0.5 else "no"
    if "z_" in fname:
        return f"{raw_val:>+.2f}σ"
    if "won" in fname or "more_shots" in fname or "advantage" in fname:
        return f"{raw_val:>+.1f}"
    if "inexperience" in fname:
        return f"{raw_val:>+.0f}"
    return f"{raw_val:>+.0f}"


def section_model_logit(contributions: list, home: str, away: str, home_prob: float) -> str:
    """Show how each feature moved the needle toward home/away win."""
    lines = [sub_header("MODEL LOGIT — What drove this prediction?")]
    lines.append(f"")
    lines.append(
        f"  Workings: Raw value → quantile bin (0.0–1.0) × coefficient = Impact\n"
        f"  Positive impact pushes toward {home} (home).  Negative toward {away} (away).\n"
    )
    total_logit = sum(c["contribution"] for c in contributions)
    total_logit_raw_prob = 1.0 / (1.0 + np.exp(-total_logit))

    def delta_p(contrib: float) -> float:
        """Probability impact of removing this one feature."""
        logit_without = total_logit - contrib
        return total_logit_raw_prob - 1.0 / (1.0 + np.exp(-logit_without))

    lines.append(
        f"  {'Feature':<26} {'Raw value':>10} {'Bin':>5} {'Coef':>7} {'Impact':>8}  {'Δp':>6}  Favours"
    )
    lines.append(f"  {'-'*26} {'-'*10} {'-'*5} {'-'*7} {'-'*8}  {'-'*6}  {'-'*16}")

    # Intercept (always first regardless of sort order)
    ic = next(c for c in contributions if c["feature"] == "intercept")
    dp = delta_p(ic["contribution"])
    lines.append(
        f"  {'Home Ground Advantage':<26} {'(always 1)':>10} {'1.00':>5} {ic['coef']:>+7.3f} {ic['contribution']:>+8.3f}  {dp:>+6.1%}  → {ic['favours']}"
    )

    # All other features sorted by abs(Δp) descending, top 12
    shown = sorted(
        [c for c in contributions if c["feature"] != "intercept" and c["abs_contribution"] > 0.001],
        key=lambda c: abs(delta_p(c["contribution"])),
        reverse=True
    )[:12]
    for c in shown:
        raw_str = _fmt_raw(c["raw_value"], c["feature"])
        dp = delta_p(c["contribution"])
        lines.append(
            f"  {c['label']:<26} {raw_str:>10} {c['binned_value']:>5.2f} {c['coef']:>+7.3f} {c['contribution']:>+8.3f}  {dp:>+6.1%}  → {c['favours']}"
        )
    lines.append(f"")
    lines.append(f"  {'─'*66}")
    lines.append(f"  Step 1 — Sum all contributions:")
    lines.append(f"    Total logit  = {total_logit:>+.4f}")
    lines.append(f"")
    lines.append(f"  Step 2 — Sigmoid converts logit → raw probability:")
    lines.append(f"    p(raw)       = 1 / (1 + e^(-{total_logit:.4f}))  =  {total_logit_raw_prob:.1%}")
    lines.append(f"")
    lines.append(f"  Step 3 — Isotonic calibration adjusts for historical over/under-confidence:")
    lines.append(f"    p(raw)       = {total_logit_raw_prob:.1%}")
    lines.append(f"    p(calibrated)= {home_prob:.1%}  ← this is the reported probability")
    calibration_delta = home_prob - total_logit_raw_prob
    direction_word = "up" if calibration_delta > 0 else "down"
    lines.append(f"    Calibration nudged {home} {direction_word} by {abs(calibration_delta):.1%}")

    return "\n".join(lines)


def section_worked_example(contributions: list, feature_bins: dict, home: str, away: str,
                           total_logit: float, home_prob: float) -> str:
    """
    Appendix: show the full arithmetic trail for the single most impactful
    non-intercept feature, so the reader can verify every step.
    """
    # Pick the highest-impact non-intercept row
    candidates = [c for c in contributions if c["feature"] != "intercept" and c["raw_value"] is not None]
    if not candidates:
        return ""
    c = candidates[0]  # already sorted by abs_contribution desc

    fname = c["feature"]
    raw = c["raw_value"]
    binned = c["binned_value"]
    coef = c["coef"]
    contrib = c["contribution"]

    bins = feature_bins.get(fname)
    n_bins = len(bins) - 1 if bins is not None else 5

    # Find which bucket the raw value landed in
    if bins is not None:
        import numpy as _np
        bucket_idx = int(_np.clip(_np.searchsorted(bins, raw, side="right") - 1, 0, n_bins - 1))
        lo = bins[bucket_idx]
        hi = bins[bucket_idx + 1]
        bucket_str = f"bucket {bucket_idx + 1} of {n_bins}  [{lo:+.2f}, {hi:+.2f})"
    else:
        bucket_idx = None
        bucket_str = "(bins unavailable)"

    label = c["label"]
    is_z = "z_" in fname
    unit = "σ" if is_z else ""

    lines = [section_header("APPENDIX — WORKED EXAMPLE: one row end-to-end", 70)]
    lines.append(f"")
    lines.append(f"  Feature:  {label}  ({fname})")
    lines.append(f"  Favours:  {c['favours']}")
    lines.append(f"")
    lines.append(f"  ── Step A: Where does the raw value come from? ──────────────────")
    if is_z:
        metric = fname.replace("z_home_", "").replace("z_away_", "")
        side = "home" if "home" in fname else "away"
        lines.append(f"  The z-score is computed as:")
        lines.append(f"    z = (team_{metric} − league_mean_{metric}) / league_std_{metric}")
        lines.append(f"  Raw value = {raw:+.4f}{unit}  ({side} team is {abs(raw):.2f} SDs "
                     f"{'above' if raw > 0 else 'below'} league average for {metric})")
    else:
        lines.append(f"  net_{fname.replace('net_', '')} = home_value − away_value")
        lines.append(f"  Raw value = {raw:+.4f}  ({home} leads {away} by {abs(raw):.2f})" if raw >= 0
                     else f"  Raw value = {raw:+.4f}  ({away} leads {home} by {abs(raw):.2f})")
    lines.append(f"")
    lines.append(f"  ── Step B: Quantile binning ─────────────────────────────────────")
    lines.append(f"  The training data is divided into {n_bins} equal-frequency quantile buckets.")
    if bins is not None:
        lines.append(f"  Bucket boundaries (from training data):")
        for j in range(n_bins):
            marker = "  ◄ raw value falls here" if j == bucket_idx else ""
            lines.append(f"    Bucket {j+1}: [{bins[j]:>+9.2f}, {bins[j+1]:>+9.2f}){marker}")
    lines.append(f"")
    lines.append(f"  Raw value {raw:+.4f}{unit} → {bucket_str}")
    lines.append(f"  Normalised bin value = (bucket_idx) / (n_bins − 1)")
    lines.append(f"                       = {bucket_idx} / {n_bins - 1}")
    lines.append(f"                       = {binned:.4f}")
    lines.append(f"")
    lines.append(f"  ── Step C: Multiply by model coefficient ────────────────────────")
    lines.append(f"  Impact = binned_value × coefficient")
    lines.append(f"         = {binned:.4f} × ({coef:+.4f})")
    lines.append(f"         = {contrib:+.4f}")
    lines.append(f"")
    lines.append(f"  ── Step D: Interpret the sign ───────────────────────────────────")
    if fname.startswith("z_away_"):
        lines.append(f"  This is an AWAY feature (z_away_*): positive binned value = away team")
        lines.append(f"  is above average. A negative coefficient inverts this → favours home.")
        lines.append(f"  Result: {contrib:+.4f} → {'favours home (' + home + ')' if contrib < 0 else 'favours away (' + away + ')'}")
    elif "inexperience" in fname:
        lines.append(f"  Inexperience is a penalty: higher value = more raw rookies = worse.")
        lines.append(f"  Negative contribution = home team is MORE inexperienced (bad for home).")
        lines.append(f"  Result: {contrib:+.4f} → {c['favours']}")
    else:
        lines.append(f"  Positive contribution = pushes toward {home} (home).")
        lines.append(f"  Negative contribution = pushes toward {away} (away).")
        lines.append(f"  Result: {contrib:+.4f} → {c['favours']}")

    # Step E: probability impact — show probability with and without this feature
    logit_without = total_logit - contrib
    prob_without = 1.0 / (1.0 + np.exp(-logit_without))
    prob_with    = 1.0 / (1.0 + np.exp(-total_logit))
    prob_delta   = prob_with - prob_without
    direction_word = "adds" if prob_delta > 0 else "removes"
    team_word = home if prob_delta > 0 else away

    lines.append(f"")
    lines.append(f"  ── Step E: Impact on the raw probability ────────────────────────")
    lines.append(f"  Total logit (all features):   {total_logit:>+.4f}  →  p(home) = {prob_with:.1%}")
    lines.append(f"  Logit without this feature:   {logit_without:>+.4f}  →  p(home) = {prob_without:.1%}")
    lines.append(f"  Difference:                   {contrib:>+.4f}  →  Δp = {prob_delta:>+.1%}")
    lines.append(f"")
    lines.append(f"  This one feature {direction_word} {abs(prob_delta):.1%} to {team_word}'s raw win probability.")
    lines.append(f"  (Pre-calibration.  Final reported probability = {home_prob:.1%} after isotonic calibration.)")

    lines.append(f"")
    lines.append(f"  ── In the logit table this appears as: ──────────────────────────")
    lines.append(f"  {label:<26} {_fmt_raw(raw, fname):>10} {binned:>5.2f} {coef:>+7.3f} {contrib:>+8.3f}  → {c['favours']}")

    return "\n".join(lines)


def section_net_features(features: pd.Series, home: str, away: str) -> str:
    """Show raw net feature differentials with interpretation."""
    metrics = [
        ("Fantasy Score (6gm avg)",  "net_fantasy6",         False, "pts"),
        ("Disposals (6gm avg)",       "net_disposal6",        False, ""),
        ("Recent Wins",               "net_team_won",         False, "wins"),
        ("Avg Margin",                "net_team_margin",      False, "pts"),
        ("More Scoring Shots",        "net_team_more_shots",  False, "shots"),
        ("Shot Margin",               "net_team_shot_margin", False, ""),
        ("Inexperience Penalty",      "net_inexperience",     True,  ""),
        ("Overall Advantage Count",   "net_advantage_count",  False, ""),
    ]

    lines = [sub_header("TEAM FEATURE DIFFERENTIALS  (Home minus Away)")]
    lines.append(f"  Positive values favour {home} (home).  Negative favour {away} (away).\n")
    lines.append(
        f"  {'Metric':<28} {'Net':>9}  {'Favours'}"
    )
    lines.append(f"  {'-'*28} {'-'*9}  {'-'*18}")

    for label, col, invert, unit in metrics:
        if col not in features.index:
            continue
        val = features[col]
        if pd.isna(val):
            continue
        favours = (away if val < 0 else home) if not invert else (home if val < 0 else away)
        if abs(val) < 0.5:
            favours = "Even"
        lines.append(
            f"  {label:<28} {val:>+9.1f}  {favours}"
        )

    if "away_team_travel" in features.index and features["away_team_travel"] == 1:
        lines.append(f"\n  ⚠  Travel disadvantage: {away} is interstate — home ground edge applies")

    return "\n".join(lines)


def section_z_scores(features: pd.Series, home: str, away: str) -> str:
    """Show each team's z-score vs league average for each metric."""
    z_pairs = [
        ("Fantasy Score",   "z_home_fantasy6",        "z_away_fantasy6"),
        ("Disposals",       "z_home_disposal6",       "z_away_disposal6"),
        ("Recent Wins",     "z_home_team_won",        "z_away_team_won"),
        ("Avg Margin",      "z_home_team_margin",     "z_away_team_margin"),
        ("Scoring Shots",   "z_home_team_more_shots", "z_away_team_more_shots"),
        ("Shot Margin",     "z_home_team_shot_margin","z_away_team_shot_margin"),
        ("Inexperience",    "z_home_inexperience",    "z_away_inexperience"),
    ]

    any_found = any(h in features.index and a in features.index for _, h, a in z_pairs)
    if not any_found:
        return ""

    lines = [sub_header("TEAM RATINGS vs LEAGUE AVERAGE  (z-scores)")]
    lines.append(
        f"  Positive = above league avg.  Negative = below.  0.00 = exactly average.\n"
    )
    lines.append(
        f"  {'Metric':<22} {home:>16}  {away:>16}"
    )
    lines.append(f"  {'-'*22} {'-'*16}  {'-'*16}")

    for label, hcol, acol in z_pairs:
        if hcol not in features.index or acol not in features.index:
            continue
        hz = features[hcol]
        az = features[acol]
        if pd.isna(hz) or pd.isna(az):
            continue

        def fmt_z(z):
            sym = "▲▲" if z > 1.0 else "▲" if z > 0.3 else "▼▼" if z < -1.0 else "▼" if z < -0.3 else "─"
            return f"{z:>+6.2f} {sym}"

        lines.append(f"  {label:<22} {fmt_z(hz):>16}  {fmt_z(az):>16}")

    lines.append(f"\n  ▲▲ = >1 SD above average   ▲ = above   ─ = near avg   ▼ = below   ▼▼ = >1 SD below")
    return "\n".join(lines)


def section_player_detail(team: str, player_rows: list, agg: dict) -> str:
    """Full per-player breakdown with % contribution to team total."""
    lines = [sub_header(f"{team.upper()}  —  PLAYER BREAKDOWN")]
    lines.append(
        f"  {'Player':<26} {'Fantasy6':>9} {'%Team':>6} {'Disp6':>7} {'Kicks':>6} "
        f"{'Marks':>6} {'Tackles':>7} {'Goals':>6} {'Games':>6}"
    )
    lines.append(
        f"  {'-'*26} {'-'*9} {'-'*6} {'-'*7} {'-'*6} {'-'*6} {'-'*7} {'-'*6} {'-'*6}"
    )

    for r in player_rows:
        pct_team = f"{r['pct_of_team']:.1f}%" if "pct_of_team" in r else "  N/A"
        rookie_flag = " *" if r["games"] is not None and r["games"] < 20 else ""
        lines.append(
            f"  {r['name']:<26} {fmt(r['fantasy6']):>9} {pct_team:>6} "
            f"{fmt(r['disposal6']):>7} {fmt(r['kicks']):>6} "
            f"{fmt(r['marks']):>6} {fmt(r['tackles']):>7} "
            f"{fmt(r['goals']):>6} {fmt_int(r['games']):>6}{rookie_flag}"
        )

    if agg:
        lines.append(f"")
        lines.append(
            f"  Team avg fantasy6: {fmt(agg.get('avg_fantasy6'))}  |  "
            f"Team avg disposals: {fmt(agg.get('avg_disposal6'))}  |  "
            f"Players: {agg.get('n_players', '?')}"
        )
        if agg.get("rookies", 0):
            lines.append(
                f"  ⚠  {agg['rookies']} player(s) with <20 games — inexperience risk"
            )

    return "\n".join(lines)


def section_player_impact(team: str, player_rows: list, home_team: str,
                           net_fantasy6: float, is_home: bool) -> str:
    """
    Show how individual players are driving the team's fantasy6 score and
    therefore the net_fantasy6 model feature (biggest driver of predictions).
    """
    known = [r for r in player_rows if r["fantasy6"] is not None]
    if not known:
        return ""

    lines = [sub_header(f"{team.upper()}  —  PLAYER IMPACT ON PREDICTION")]
    lines.append(
        f"  Fantasy Score (6gm avg) is the model's strongest signal.\n"
        f"  Below shows which players are lifting or dragging {team}'s rating.\n"
    )

    team_avg = sum(r["fantasy6"] for r in known) / len(known)
    league_avg = 1966.0  # approximate league average fantasy6 (20-round window)

    delta = team_avg - league_avg
    arrow = "▲" if delta > 0 else "▼"
    lines.append(f"  League avg fantasy6 (per player): ~{league_avg:.0f}")
    lines.append(f"  {team} squad avg fantasy6:          {team_avg:.0f}  "
                 f"({arrow} {abs(delta):.0f} {'above' if delta > 0 else 'below'} league avg)")
    lines.append(f"")
    lines.append(
        f"  {'Player':<26} {'Fantasy6':>9}  {'vs League':>10}  {'Impact bar'}"
    )
    lines.append(f"  {'-'*26} {'-'*9}  {'-'*10}  {'-'*25}")

    max_diff = max(abs(r["fantasy6"] - league_avg) for r in known) or 1

    for r in known[:10]:  # top 10 by fantasy6
        diff = r["fantasy6"] - league_avg
        direction = "▲" if diff > 0 else "▼"
        bar_len = int(round(abs(diff) / max_diff * 20))
        bar_str = ("█" * bar_len).ljust(20)
        lines.append(
            f"  {r['name']:<26} {r['fantasy6']:>9.0f}  {diff:>+10.0f}  {direction} {bar_str}"
        )

    if len(known) > 10:
        lines.append(f"  ... and {len(known) - 10} more players")

    # Narrative
    top3 = known[:3]
    names = ", ".join(r["name"] for r in top3)
    lines.append(f"")
    lines.append(
        f"  Key contributors: {names}"
    )
    if net_fantasy6 is not None and not pd.isna(net_fantasy6):
        edge_team = home_team if net_fantasy6 > 0 else "away team"
        lines.append(
            f"  Net fantasy6 differential (home − away): {net_fantasy6:+.0f}  "
            f"→ {edge_team} has the fantasy scoring edge"
        )

    return "\n".join(lines)


def section_top_factors(match: dict) -> str:
    factors = match["prediction"].get("top_factors", [])
    if not factors:
        return ""
    lines = [sub_header("TOP 3 MODEL FACTORS")]
    lines.append(f"  These are the features with the highest logit contribution:\n")
    for i, f in enumerate(factors, 1):
        lines.append(f"  {i}. {f['name']}")
    return "\n".join(lines)


def section_narrative(match: dict, home: str, away: str,
                      home_rows: list, away_rows: list,
                      features: pd.Series | None) -> str:
    """Plain-English summary of the prediction."""
    pred = match["prediction"]
    winner = pred["predicted_winner"]
    home_prob = pred["home_win_prob"]
    conf = pred["confidence"]

    loser = away if winner == home else home

    home_avg = None
    away_avg = None
    if home_rows:
        known_h = [r for r in home_rows if r["fantasy6"] is not None]
        if known_h:
            home_avg = sum(r["fantasy6"] for r in known_h) / len(known_h)
    if away_rows:
        known_a = [r for r in away_rows if r["fantasy6"] is not None]
        if known_a:
            away_avg = sum(r["fantasy6"] for r in known_a) / len(known_a)

    lines = [sub_header("PLAIN-ENGLISH SUMMARY")]
    lines.append("")

    # Headline
    conf_words = {"high": "strongly", "medium": "clearly", "low": "narrowly"}.get(conf, "")
    lines.append(
        f"  The model {conf_words} favours {winner} to win this match ({pct(home_prob if winner == home else 1-home_prob)} confidence)."
    )

    # Fantasy edge
    if home_avg and away_avg:
        better = home if home_avg > away_avg else away
        worse = away if better == home else home
        lines.append(
            f"  {better} have a clear edge in fantasy scoring form ({home_avg:.0f} vs {away_avg:.0f} per player avg), "
            f"suggesting {better}'s players are in better touch heading into this game."
        )

    # Travel
    if features is not None and "away_team_travel" in features.index and features["away_team_travel"] == 1:
        lines.append(f"  {away} are travelling interstate, which historically adds ~5pp to the home team's win probability.")

    # Inexperience
    if features is not None and "net_inexperience" in features.index:
        inexp = features["net_inexperience"]
        if not pd.isna(inexp) and abs(inexp) > 50:
            more_exp = away if inexp > 0 else home
            lines.append(
                f"  Experience is a factor — {more_exp} has the more seasoned lineup (net inexperience: {inexp:+.0f})."
            )

    # Top factors
    factors = match["prediction"].get("top_factors", [])
    if factors:
        lines.append(f"")
        lines.append(f"  The three biggest model drivers:")
        for i, f in enumerate(factors, 1):
            lines.append(f"    {i}. {f['name']}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_breakdown(round_name: str, match_str: str, save: bool = False) -> str:
    print(f"Loading data for {round_name}: {match_str}...")

    round_data = load_next_round(round_name)
    match = find_match(round_data, match_str)
    mid = match["mid"]
    rid = round_data["rid"]
    home = match["home_team"]
    away = match["away_team"]
    home_prob = match["prediction"]["home_win_prob"]

    lineups = load_lineups(round_name)
    home_players = lineups.get(home, [])
    away_players = lineups.get(away, [])

    player_stats = load_player_stats([home, away], rid)

    # Prefer live pipeline features (full z-scores + advantage count)
    print("  Re-running feature pipeline for full breakdown...")
    features = load_features_from_pipeline(round_name, match)
    if features is None:
        print("  Falling back to cached prediction features...")
        features = load_team_features(mid)

    # Load model artifacts for logit analysis
    try:
        model, imputer, scaler, feature_bins = load_model_artifacts()
    except Exception as e:
        model = imputer = scaler = feature_bins = None
        print(f"  (Could not load model artifacts: {e})")

    # Compute logit contributions
    contributions = []
    if features is not None and model is not None and imputer is not None and feature_bins is not None:
        fvec, raw_values_map = prepare_feature_vector(features, imputer, feature_bins)
        if fvec is not None:
            contributions = compute_logit_contributions(fvec, raw_values_map, model, imputer, home, away)

    # Analyse players
    home_rows = analyse_players(home, home_players, player_stats) if home_players else []
    away_rows = analyse_players(away, away_players, player_stats) if away_players else []
    home_agg = player_contribution_to_team(home_rows)
    away_agg = player_contribution_to_team(away_rows)

    net_f6 = features["net_fantasy6"] if features is not None and "net_fantasy6" in features.index else None

    lines = []
    lines.append(section_prediction_headline(match, home, away))
    lines.append(section_narrative(match, home, away, home_rows, away_rows, features))
    lines.append(section_top_factors(match))

    if contributions:
        lines.append(section_model_logit(contributions, home, away, home_prob))

    if features is not None:
        lines.append(section_net_features(features, home, away))
        lines.append(section_z_scores(features, home, away))

    if home_rows:
        lines.append(section_player_impact(home, home_rows, home, net_f6, is_home=True))
        lines.append(section_player_detail(home, home_rows, home_agg))
    else:
        lines.append(f"\n  (No lineup data for {home} — run: make lineups)")

    if away_rows:
        lines.append(section_player_impact(away, away_rows, home, net_f6, is_home=False))
        lines.append(section_player_detail(away, away_rows, away_agg))
    else:
        lines.append(f"\n  (No lineup data for {away} — run: make lineups)")

    if contributions and feature_bins is not None:
        total_logit = sum(c["contribution"] for c in contributions)
        lines.append(section_worked_example(contributions, feature_bins, home, away, total_logit, home_prob))

    lines.append(f"\n{'═' * 70}")
    lines.append("  LEGEND")
    lines.append("  * = player with <20 career games (inexperience flag)")
    lines.append("  Fantasy6 / Disposals6 = 6-game exponentially weighted average (α=0.9)")
    lines.append("  %Team = player's share of team total fantasy6 output")
    lines.append("  Net (H-A) = home team value minus away team value")
    lines.append("  Logit contribution = model coefficient × binned feature value")
    lines.append(f"{'═' * 70}\n")

    report = "\n".join(l for l in lines if l is not None)
    print(report)

    if save:
        slug = match_str.replace(" ", "_").replace("vs", "v")
        out_path = (
            Path(__file__).parent.parent / "reports"
            / f"breakdown_{round_name.replace(' ', '_')}_{slug}.txt"
        )
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(report)
        print(f"\nSaved to {out_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate detailed match prediction breakdown")
    parser.add_argument("--round", required=True, help="Round name e.g. 'Opening Round'")
    parser.add_argument("--match", required=True, help="Match e.g. 'Sydney vs Carlton'")
    parser.add_argument("--save", action="store_true", help="Save report to reports/")
    args = parser.parse_args()

    generate_breakdown(args.round, args.match, save=args.save)
