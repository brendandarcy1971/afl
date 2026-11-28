"""
Scrape AFL match stats from FootyWire for 2026+ seasons and backfill new
columns (metres_gained, score_involvements, effective_disposals, turnovers,
intercepts, tackles_inside_50, supercoach_score) into historical player CSVs.

Appends rows to existing raw CSVs in the same schema as the AFL Tables scraper,
so `make process` works unchanged.

Usage:
    # Forward scraping (2026+)
    python3 scripts/scrape_fw_match.py --round "Opening Round"
    python3 scripts/scrape_fw_match.py --round "Round 1"
    python3 scripts/scrape_fw_match.py --mid 6037
    python3 scripts/scrape_fw_match.py --season 2026
    python3 scripts/scrape_fw_match.py --update   # auto-increment until 404

    # Backfill historical seasons (merges new columns only, preserves AFL Tables values)
    python3 scripts/scrape_fw_match.py --backfill 2024 2024
    python3 scripts/scrape_fw_match.py --backfill 2020 2025

FootyWire MID formula for 2026+: fw_mid = our_mid + 5368
  - our mid 6037 = FW mid 11405 (Opening Round, game 1, 2026)
  For backfill (2016-2025): sequential walk from FW_SEASON_ANCHORS — the offset
  formula is NOT reliable for historical seasons due to FW MID gaps.
"""

import sys
import warnings
import argparse

warnings.filterwarnings("ignore", category=FutureWarning, message=".*concatenation with empty or all-NA.*")
import json
import re
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.append(str(Path(__file__).parent.parent))
from config import Settings
from scripts.fixture_paths import resolve_fixture_path

# ── constants ────────────────────────────────────────────────────────────────

FW_BASE = "https://www.footywire.com/afl/footy/ft_match_statistics"
OUR_MID_BASE = 6037
FW_MID_BASE = 11405

# Basic tab: Player, K, HB, D, M, G, B, T, HO, GA, I50, CL, CG, R50, FF, FA, AF, SC
BASIC_HEADER = ["Player", "K", "HB", "D", "M", "G", "B", "T", "HO", "GA",
                "I50", "CL", "CG", "R50", "FF", "FA", "AF", "SC"]

# Advanced tab: Player, CP, UP, ED, DE%, CM, GA, MI5, 1%, BO, CCL, SCL, SI, MG, TO, ITC, T5, TOG%
ADV_HEADER = ["Player", "CP", "UP", "ED", "DE%", "CM", "GA", "MI5", "1%", "BO",
              "CCL", "SCL", "SI", "MG", "TO", "ITC", "T5", "TOG%"]

# Expected schema for performance CSV (matches AFL Tables output)
PERF_SCHEMA = [
    "team", "year", "games_played", "opponent", "round", "result", "jersey_num",
    "kicks", "marks", "handballs", "disposals", "goals", "behinds", "hit_outs",
    "tackles", "rebound_50s", "inside_50s", "clearances", "clangers",
    "free_kicks_for", "free_kicks_against", "brownlow_votes",
    "contested_possessions", "uncontested_possessions", "contested_marks",
    "marks_inside_50", "one_percenters", "bounces", "goal_assist",
    "percentage_of_game_played",
]

# New FW-exclusive columns added during backfill (not part of legacy AFL Tables schema)
FW_EXTRA_COLS = [
    "effective_disposals",   # ED
    "disposal_efficiency",   # DE%
    "score_involvements",    # SI
    "metres_gained",         # MG
    "turnovers",             # TO
    "intercepts",            # ITC
    "tackles_inside_50",     # T5
    "supercoach_score",      # SC
]

# Full schema including new FW columns
PERF_SCHEMA_EXTENDED = PERF_SCHEMA + FW_EXTRA_COLS

# Constant: our_mid offset to FW mid (verified: 6037→11405, 6036→11404)
FW_MID_OFFSET = 5368

# FW name → short name used in our raw CSVs
FW_TEAM_MAP = {
    "Adelaide Crows": "Adelaide", "Adelaide": "Adelaide",
    "Brisbane Lions": "Brisbane Lions", "Brisbane": "Brisbane Lions",
    "Carlton Blues": "Carlton", "Carlton": "Carlton",
    "Collingwood Magpies": "Collingwood", "Collingwood": "Collingwood",
    "Essendon Bombers": "Essendon", "Essendon": "Essendon",
    "Fremantle Dockers": "Fremantle", "Fremantle": "Fremantle",
    "Geelong Cats": "Geelong", "Geelong": "Geelong",
    "Gold Coast Suns": "Gold Coast", "Gold Coast": "Gold Coast",
    "Greater Western Sydney Giants": "Greater Western Sydney",
    "GWS Giants": "Greater Western Sydney", "GWS": "Greater Western Sydney",
    "Greater Western Sydney": "Greater Western Sydney",
    "Hawthorn Hawks": "Hawthorn", "Hawthorn": "Hawthorn",
    "Melbourne Demons": "Melbourne", "Melbourne": "Melbourne",
    "North Melbourne Kangaroos": "North Melbourne",
    "North Melbourne": "North Melbourne",
    "Port Adelaide Power": "Port Adelaide", "Port Adelaide": "Port Adelaide",
    "Richmond Tigers": "Richmond", "Richmond": "Richmond",
    "St Kilda Saints": "St Kilda", "St Kilda": "St Kilda",
    "Sydney Swans": "Sydney", "Sydney": "Sydney",
    "West Coast Eagles": "West Coast", "West Coast": "West Coast",
    "Western Bulldogs": "Western Bulldogs",
}


# ── helpers ──────────────────────────────────────────────────────────────────

def our_mid_to_fw_mid(our_mid: int) -> int:
    return our_mid + FW_MID_OFFSET


def build_match_stats_url(our_mid: int, advv: bool = False) -> str:
    """Return the live FootyWire match stat URL used by the scraper.

    The FootyWire site now requires a `mid` query parameter; the bare
    `/ft_match_statistics` route returns 404. Keep this in one place so all
    downstream fetches stay aligned with the live site contract.
    """
    fw_mid = our_mid_to_fw_mid(our_mid)
    url = f"{FW_BASE}?mid={fw_mid}"
    if advv:
        url += "&advv=Y"
    return url


def get_soup(url: str) -> BeautifulSoup:
    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def normalise_team(name: str | None) -> str:
    if name is None:
        return ""
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    if not name:
        return ""
    return FW_TEAM_MAP.get(name, name)


def to_int(val) -> int | None:
    if val is None or str(val).strip() in ("", "-"):
        return None
    try:
        return int(float(str(val).replace("%", "")))
    except (ValueError, TypeError):
        return None


def to_float(val) -> float | None:
    if val is None or str(val).strip() in ("", "-"):
        return None
    try:
        return float(str(val).replace("%", ""))
    except (ValueError, TypeError):
        return None


# ── page parsers ─────────────────────────────────────────────────────────────

def find_stat_tables(soup: BeautifulSoup, expected_header: list) -> list[tuple[str, list]]:
    """
    Find player stats tables matching the expected column header.
    Returns list of (team_name, rows) where rows = list of dicts.
    The team name is inferred from nearby text.
    """
    results = []
    all_tables = soup.find_all("table")

    for i, tbl in enumerate(all_tables):
        rows = tbl.find_all("tr")
        if not rows:
            continue
        header_cells = [td.get_text(strip=True) for td in rows[0].find_all("td")]
        if header_cells != expected_header:
            continue

        # Team name: look backwards through tables for one containing "Match Statistics"
        team_name = None
        for j in range(i - 1, max(i - 6, -1), -1):
            prev_text = all_tables[j].get_text(" ", strip=True)
            if "Match Statistics" in prev_text:
                # Extract team name before "Match Statistics"
                m = re.match(r"^([A-Za-z ]+?)\s+Match Statistics", prev_text)
                if m:
                    team_name = normalise_team(m.group(1).strip())
                    break

        # Parse player rows
        player_rows = []
        for row in rows[1:]:
            cells = [td.get_text(strip=True) for td in row.find_all("td")]
            if len(cells) < len(expected_header) - 1:
                continue
            if not cells[0] or cells[0] in ("", "Total"):
                continue
            player_rows.append(dict(zip(expected_header, cells)))

        if team_name and player_rows:
            results.append((team_name, player_rows))

    return results


def parse_quarter_scores(soup: BeautifulSoup) -> tuple[str, str, dict]:
    """
    Find the quarter score tables (Tables 23-26 pattern).
    Returns (team1, team2, scores_dict).
    scores_dict keys: t1_q1_g, t1_q1_b, ..., t2_final_g, t2_final_b
    """
    team1, team2 = None, None
    scores = {
        "t1_q1_g": 0, "t1_q1_b": 0, "t1_q2_g": 0, "t1_q2_b": 0,
        "t1_q3_g": 0, "t1_q3_b": 0, "t1_final_g": 0, "t1_final_b": 0,
        "t2_q1_g": 0, "t2_q1_b": 0, "t2_q2_g": 0, "t2_q2_b": 0,
        "t2_q3_g": 0, "t2_q3_b": 0, "t2_final_g": 0, "t2_final_b": 0,
    }

    quarter_labels = {
        "First Quarter": ("q1", "q2"),    # cumulative: q1 = raw q1, q2 = HT - q1
        "Second Quarter": ("q2", None),   # half-time score
        "Third Quarter": ("q3", None),
        "Final Quarter": ("final", None),
    }

    # Accumulate raw cumulative scores per team (FW shows cumulative)
    cumulative = {}  # quarter_label -> (t1_score_str, t2_score_str)

    all_tables = soup.find_all("table")
    for tbl in all_tables:
        cells = [td.get_text(strip=True) for td in tbl.find_all("td")]
        for label in ["First Quarter", "Second Quarter", "Third Quarter", "Final Quarter"]:
            if label in cells:
                idx = cells.index(label)
                # Structure: '', '', '', team1, label, team2, '', t1_score, 'Score', t2_score, ...
                # Find Score row
                try:
                    score_idx = cells.index("Score", idx)
                    t1_score_str = cells[score_idx - 1]
                    t2_score_str = cells[score_idx + 1]
                    # Extract team names if not yet found
                    if not team1 and idx >= 3:
                        t1_candidate = cells[idx - 1].strip()
                        t2_candidate = cells[idx + 1].strip() if idx + 1 < len(cells) else ""
                        if t1_candidate:
                            team1 = normalise_team(t1_candidate)
                        if t2_candidate:
                            team2 = normalise_team(t2_candidate)
                    cumulative[label] = (t1_score_str, t2_score_str)
                except (ValueError, IndexError):
                    pass

    def parse_score(score_str):
        """Parse '2.3 15' or '2.3' → (goals, behinds)."""
        m = re.match(r"(\d+)\.(\d+)", score_str.strip())
        if m:
            return int(m.group(1)), int(m.group(2))
        return 0, 0

    # FW quarter scores are per-quarter (not cumulative)
    label_to_key = {
        "First Quarter": "q1",
        "Second Quarter": "q2",
        "Third Quarter": "q3",
        "Final Quarter": "final",
    }
    t1_total_g, t1_total_b = 0, 0
    t2_total_g, t2_total_b = 0, 0
    for label, key in label_to_key.items():
        if label not in cumulative:
            continue
        t1_str, t2_str = cumulative[label]
        t1g, t1b = parse_score(t1_str)
        t2g, t2b = parse_score(t2_str)
        scores[f"t1_{key}_g"] = t1g
        scores[f"t1_{key}_b"] = t1b
        scores[f"t2_{key}_g"] = t2g
        scores[f"t2_{key}_b"] = t2b
        t1_total_g += t1g; t1_total_b += t1b
        t2_total_g += t2g; t2_total_b += t2b
    # final = sum of all quarters
    scores["t1_final_g"] = t1_total_g
    scores["t1_final_b"] = t1_total_b
    scores["t2_final_g"] = t2_total_g
    scores["t2_final_b"] = t2_total_b

    return team1, team2, scores


FW_ROUND_NAME_MAP = {
    "Round 0": "Opening Round",
}


def parse_match_meta(soup: BeautifulSoup) -> dict:
    """Extract round name, venue, date from the page."""
    meta = {"round": None, "venue": None, "date": None, "year": None}
    all_tables = soup.find_all("table")
    for tbl in all_tables:
        cells = [td.get_text(strip=True) for td in tbl.find_all("td")]
        for cell in cells:
            # "Round 0, SCG" or "Opening Round, MCG"
            m = re.match(r"(Round \d+|Opening Round|Grand Final|Preliminary Final|"
                         r"Semi Final|Elimination Final|Qualifying Final)[,\s]+(.+)", cell)
            if m:
                raw_round = m.group(1).strip()
                meta["round"] = FW_ROUND_NAME_MAP.get(raw_round, raw_round)
                meta["venue"] = m.group(2).strip()
                break
            # Try date cell "Thursday, 5th March 2026, 7:30 PM AEDT"
            dm = re.search(r"(\d+)\w*\s+(January|February|March|April|May|June|July|"
                           r"August|September|October|November|December)\s+(\d{4})", cell)
            if dm and not meta["date"]:
                try:
                    d = datetime.strptime(
                        f"{dm.group(1)} {dm.group(2)} {dm.group(3)}", "%d %B %Y")
                    meta["date"] = d.strftime("%Y-%m-%d %H:%M")
                    meta["year"] = d.year
                except ValueError:
                    pass
        if meta["round"] and meta["venue"]:
            break
    return meta


# ── match scraping ────────────────────────────────────────────────────────────

def _last_name(name: str) -> str:
    """Return last name of a player string."""
    return name.strip().split()[-1].lower()


def merge_player_rows(basic_rows: list[dict], adv_rows: list[dict]) -> list[dict]:
    """
    Merge basic + advanced stats by player name.
    Basic tab uses full names ("Justin McInerney").
    Advanced tab uses abbreviated names ("J McInerney").
    Match on last name (unique within a team).
    """
    # Index adv rows by last name
    adv_by_last = {_last_name(r["Player"]): r for r in adv_rows}
    merged = []
    for brow in basic_rows:
        name = brow["Player"]
        arow = adv_by_last.get(_last_name(name), {})
        merged.append((name, brow, arow))
    return merged


def _normalise_round_num(round_num: str) -> str:
    """Convert 'Round N' → 'N' to match historical CSV schema. Leaves 'Opening Round', finals etc. unchanged."""
    m = re.match(r'^Round\s+(\d+)$', str(round_num).strip(), re.IGNORECASE)
    return m.group(1) if m else round_num


def build_perf_row(player_name: str, brow: dict, arow: dict,
                   team: str, opponent: str, year: int, round_name: str,
                   result: str, games_played: int) -> dict:
    """Construct a single PERF_SCHEMA row from basic + advanced dicts."""
    row = {col: None for col in PERF_SCHEMA}
    row["team"] = team
    row["year"] = year
    row["games_played"] = games_played
    row["opponent"] = opponent
    row["round"] = _normalise_round_num(round_name)
    row["result"] = result
    row["jersey_num"] = None
    row["brownlow_votes"] = 0

    # From basic tab
    row["kicks"] = to_int(brow.get("K"))
    row["handballs"] = to_int(brow.get("HB"))
    row["disposals"] = to_int(brow.get("D"))
    row["marks"] = to_int(brow.get("M"))
    row["goals"] = to_int(brow.get("G"))
    row["behinds"] = to_int(brow.get("B"))
    row["tackles"] = to_int(brow.get("T"))
    row["hit_outs"] = to_int(brow.get("HO"))
    row["goal_assist"] = to_int(brow.get("GA"))
    row["inside_50s"] = to_int(brow.get("I50"))
    row["clearances"] = to_int(brow.get("CL"))
    row["clangers"] = to_int(brow.get("CG"))
    row["rebound_50s"] = to_int(brow.get("R50"))
    row["free_kicks_for"] = to_int(brow.get("FF"))
    row["free_kicks_against"] = to_int(brow.get("FA"))

    # From advanced tab (override goal_assist if present)
    if arow:
        row["contested_possessions"] = to_int(arow.get("CP"))
        row["uncontested_possessions"] = to_int(arow.get("UP"))
        row["contested_marks"] = to_int(arow.get("CM"))
        row["goal_assist"] = to_int(arow.get("GA"))
        row["marks_inside_50"] = to_int(arow.get("MI5"))
        row["one_percenters"] = to_int(arow.get("1%"))
        row["bounces"] = to_int(arow.get("BO"))
        row["percentage_of_game_played"] = to_float(arow.get("TOG%"))
        # clearances from advanced = CCL + SCL
        ccl = to_int(arow.get("CCL"))
        scl = to_int(arow.get("SCL"))
        if ccl is not None and scl is not None:
            row["clearances"] = ccl + scl

        # New FW-exclusive columns
        row["effective_disposals"] = to_int(arow.get("ED"))
        row["disposal_efficiency"] = to_float(arow.get("DE%"))
        row["score_involvements"] = to_int(arow.get("SI"))
        row["metres_gained"] = to_int(arow.get("MG"))
        row["turnovers"] = to_int(arow.get("TO"))
        row["intercepts"] = to_int(arow.get("ITC"))
        row["tackles_inside_50"] = to_int(arow.get("T5"))

    # supercoach_score from basic tab
    row["supercoach_score"] = to_int(brow.get("SC"))

    return row


def scrape_match(our_mid: int, fixture_game: dict, players_dir: Path,
                 skip_existing: bool = True) -> bool:
    """Scrape one match, append to raw CSVs. Returns True if scraped."""
    fw_mid = our_mid_to_fw_mid(our_mid)
    year = int(fixture_game["DateUtc"][:4])
    round_name = fixture_game["RoundName"]
    home_team = fixture_game["HomeTeam"]
    away_team = fixture_game["AwayTeam"]

    match_csv = players_dir.parent / "matches" / f"matches_{year}.csv"

    if skip_existing and match_csv.exists():
        mdf = pd.read_csv(match_csv)
        normalised_round = _normalise_round_num(round_name)
        if ((mdf["round_num"].astype(str) == normalised_round) &
                (mdf["team_1_team_name"] == home_team)).any():
            pass  # already scraped — suppressed
            return False

    # per-game fetch — suppressed for cleaner output

    try:
        basic_soup = get_soup(build_match_stats_url(our_mid))
        time.sleep(0.6)
        adv_soup = get_soup(build_match_stats_url(our_mid, advv=True))
        time.sleep(0.6)
    except Exception as e:
        print(f"  ❌ Fetch failed: {e}")
        return False

    # Parse meta + scores from basic tab
    meta = parse_match_meta(basic_soup)
    team1, team2, scores = parse_quarter_scores(basic_soup)

    # Fallback: use fixture data if page parse fails
    if not team1:
        team1 = home_team
    if not team2:
        team2 = away_team
    if not meta["year"]:
        meta["year"] = year
    if not meta["round"]:
        meta["round"] = round_name
    if not meta["venue"]:
        meta["venue"] = fixture_game.get("Location", "")

    # Always use fixture DateUtc for the date (preserves kickoff time for correct game_num ordering)
    date_utc = fixture_game.get("DateUtc", "")
    if date_utc:
        from datetime import timezone as _tz
        dt = datetime.fromisoformat(date_utc.replace("Z", "+00:00"))
        meta["date"] = dt.astimezone(_tz.utc).strftime("%Y-%m-%d %H:%M")

    # Parse player stats from both tabs
    basic_by_team = dict(find_stat_tables(basic_soup, BASIC_HEADER))
    adv_by_team = dict(find_stat_tables(adv_soup, ADV_HEADER))

    if not basic_by_team:
        print(f"  ❌ No player tables found for fw_mid={fw_mid}")
        return False

    # Compute match result
    t1_score = scores["t1_final_g"] * 6 + scores["t1_final_b"]
    t2_score = scores["t2_final_g"] * 6 + scores["t2_final_b"]
    if t1_score > t2_score:
        results_map = {team1: "W", team2: "L"}
    elif t2_score > t1_score:
        results_map = {team1: "L", team2: "W"}
    else:
        results_map = {team1: "D", team2: "D"}
    opponents_map = {team1: team2, team2: team1}

    # Write player rows and lineup
    overwrite = not skip_existing
    for team, basic_rows in basic_by_team.items():
        adv_rows = adv_by_team.get(team, [])
        merged = merge_player_rows(basic_rows, adv_rows)
        opponent = opponents_map.get(team, "Unknown")
        result = results_map.get(team, "")

        player_names = []
        for player_name, brow, arow in merged:
            games_played = _get_games_played(player_name, year, round_name, players_dir) + 1
            perf_row = build_perf_row(
                player_name=player_name,
                brow=brow, arow=arow,
                team=team, opponent=opponent,
                year=year, round_name=round_name,
                result=result, games_played=games_played,
            )
            _append_player_row(player_name, perf_row, year, round_name, players_dir,
                               overwrite=overwrite)
            player_names.append(player_name)

        _append_lineup_row(
            team=team, year=year, date=meta["date"],
            round_name=round_name, player_names=player_names,
            lineups_dir=players_dir.parent / "lineups",
            overwrite=overwrite,
        )

    # Write match row
    _append_match_row(
        round_num=meta["round"],
        venue=meta["venue"],
        date=meta["date"],
        year=year,
        team1=team1, team2=team2,
        scores=scores,
        match_csv=match_csv,
        overwrite=not skip_existing,
    )

    return True


def _get_games_played(player_name: str, year: int, round_name: str,
                      players_dir: Path) -> int:
    """Count games played this season, excluding any existing row for this round."""
    parts = player_name.strip().split()
    if len(parts) < 2:
        return 0
    first, last = parts[0].lower(), parts[-1].lower()
    matches = list(players_dir.glob(f"{last}_{first}_*_performance_details.csv"))
    if not matches:
        return 0
    try:
        df = pd.read_csv(matches[0])
        season = df[df["year"].astype(str) == str(year)]
        # Exclude the row for this round (in case of overwrite)
        season = season[season["round"].astype(str) != str(round_name)]
        return len(season)
    except Exception:
        return 0


def _append_player_row(player_name: str, perf_row: dict, year: int,
                       round_name: str, players_dir: Path,
                       overwrite: bool = False) -> None:
    parts = player_name.strip().split()
    if len(parts) < 2:
        return
    first, last = parts[0].lower(), parts[-1].lower()
    matches = list(players_dir.glob(f"{last}_{first}_*_performance_details.csv"))

    if matches:
        filename = matches[0]
    else:
        filename = players_dir / f"{last}_{first}_01011990_performance_details.csv"

    # Use extended schema (includes new FW columns)
    new_df = pd.DataFrame([perf_row], columns=PERF_SCHEMA_EXTENDED)

    if filename.exists():
        existing = pd.read_csv(filename)
        # Add missing new columns to existing CSV (null-filled)
        for col in FW_EXTRA_COLS:
            if col not in existing.columns:
                existing[col] = None
        normalised_round = _normalise_round_num(round_name)
        already = ((existing["year"].astype(str) == str(year)) &
                   (existing["round"].astype(str) == normalised_round))
        if already.any():
            if not overwrite:
                return
            # Remove the old row and replace
            existing = existing[~already]
        existing = existing.loc[:, existing.notna().any()]
        combined = pd.concat([existing, new_df], ignore_index=True)
        # Ensure column order matches extended schema
        combined = combined.reindex(columns=PERF_SCHEMA_EXTENDED)
    else:
        combined = new_df

    combined.to_csv(filename, index=False)


def _append_lineup_row(team: str, year: int, date: str, round_name: str,
                       player_names: list, lineups_dir: Path,
                       overwrite: bool = False) -> None:
    """Append a played-lineup row to data/raw/lineups/team_lineups_{team}.csv."""
    lineups_dir.mkdir(parents=True, exist_ok=True)
    team_slug = team.replace(" ", "_").lower()
    lineup_file = lineups_dir / f"team_lineups_{team_slug}.csv"

    new_row = pd.DataFrame([{
        "year": year,
        "date": date,
        "round_num": round_name,
        "team_name": team,
        "players": ";".join(player_names),
    }])

    if lineup_file.exists():
        existing = pd.read_csv(lineup_file)
        already = ((existing["year"].astype(str) == str(year)) &
                   (existing["round_num"].astype(str) == str(round_name)))
        if already.any():
            if not overwrite:
                return
            existing = existing[~already]
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row

    combined.to_csv(lineup_file, index=False)


def _append_match_row(round_num: str, venue: str, date: str, year: int,
                      team1: str, team2: str, scores: dict,
                      match_csv: Path, overwrite: bool = False) -> None:
    round_num = _normalise_round_num(round_num)
    row = {
        "round_num": round_num,
        "venue": venue,
        "date": date,
        "year": year,
        "attendance": None,
        "team_1_team_name": team1,
        "team_1_q1_goals":    scores["t1_q1_g"],
        "team_1_q1_behinds":  scores["t1_q1_b"],
        "team_1_q2_goals":    scores["t1_q2_g"],
        "team_1_q2_behinds":  scores["t1_q2_b"],
        "team_1_q3_goals":    scores["t1_q3_g"],
        "team_1_q3_behinds":  scores["t1_q3_b"],
        "team_1_final_goals":   scores["t1_final_g"],
        "team_1_final_behinds": scores["t1_final_b"],
        "team_2_team_name": team2,
        "team_2_q1_goals":    scores["t2_q1_g"],
        "team_2_q1_behinds":  scores["t2_q1_b"],
        "team_2_q2_goals":    scores["t2_q2_g"],
        "team_2_q2_behinds":  scores["t2_q2_b"],
        "team_2_q3_goals":    scores["t2_q3_g"],
        "team_2_q3_behinds":  scores["t2_q3_b"],
        "team_2_final_goals":   scores["t2_final_g"],
        "team_2_final_behinds": scores["t2_final_b"],
    }
    new_df = pd.DataFrame([row])
    match_csv.parent.mkdir(parents=True, exist_ok=True)

    if match_csv.exists():
        existing = pd.read_csv(match_csv)
        already = ((existing["round_num"].astype(str) == str(round_num)) &
                   (existing["team_1_team_name"] == team1))
        if already.any():
            if not overwrite:
                return
            existing = existing[~already]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(match_csv, index=False)


# ── backfill ──────────────────────────────────────────────────────────────────

def _backfill_player_row(player_name: str, fw_data: dict, year: int,
                         round_name: str, players_dir: Path) -> bool:
    """
    Merge FW-only columns into an existing historical player row.
    Preserves all AFL Tables values; only fills null FW columns.
    Returns True if row was found and updated.
    """
    parts = player_name.strip().split()
    if len(parts) < 2:
        return False
    first, last = parts[0].lower(), parts[-1].lower()
    matches = list(players_dir.glob(f"{last}_{first}_*_performance_details.csv"))
    if not matches:
        return False

    filename = matches[0]
    try:
        df = pd.read_csv(filename)
    except Exception:
        return False

    # Add missing FW columns
    for col in FW_EXTRA_COLS:
        if col not in df.columns:
            df[col] = None

    mask = ((df["year"].astype(str) == str(year)) &
            (df["round"].astype(str) == str(round_name)))
    if not mask.any():
        return False

    # Only fill columns that are currently null
    for col in FW_EXTRA_COLS:
        if col in fw_data:
            df.loc[mask & df[col].isna(), col] = fw_data[col]

    df.to_csv(filename, index=False)
    return True



# Known FW MID anchors per season (verified by live fetch).
# The offset formula (our_mid + 5368) is NOT reliable — FW's numbering has gaps
# and discontinuities (historical 1960s games share the same MID range as modern
# games). Instead we walk sequentially from a known anchor and match by team+date.
FW_SEASON_ANCHORS = {
    2016: 9299,   # first game after 2015 finals (EF: West Coast vs WB = 9298)
    2017: 9307,   # verified: 2017 R1 Carlton vs Richmond
    2018: 9514,   # verified: 2018 R1 Richmond vs Carlton (Thu 22 Mar 2018)
    2019: 9722,   # verified: 2019 R1 Collingwood vs Geelong (Fri 22 Mar 2019)
    2020: 9928,   # verified: 2020 R1 Richmond vs Carlton (Thu 19 Mar 2020)
    2021: 10130,  # approximate — sequential walk handles any gaps
    2022: 10550,  # verified: 2022 R1 Hawthorn vs North Melbourne (Sun 20 Mar 2022)
    2023: 10757,  # verified: 2023 R1 GWS vs Adelaide (Sun 19 Mar 2023)
    2024: 10973,  # verified: 2024 R1 Essendon vs Hawthorn (Sat 16 Mar 2024)
    2025: 11188,  # verified: 2025 Opening Round game 1
    2026: 11405,  # verified: 2026 Opening Round game 1
}


def _parse_fw_date(title: str):
    """
    Extract a date.date() from a FW page title like:
    'AFL Match Statistics : Richmond defeats Carlton at MCG Round 1 Thursday, 22nd March 2018'
    Returns None if not parseable.
    """
    # Match pattern: 'Weekday, DDth/st/nd/rd Month YYYY'
    m = re.search(r'\b(\d{1,2})(?:st|nd|rd|th)\s+(\w+)\s+(\d{4})\b', title)
    if not m:
        return None
    try:
        day, month_str, year = m.group(1), m.group(2), m.group(3)
        return datetime.strptime(f"{day} {month_str} {year}", "%d %B %Y").date()
    except ValueError:
        return None


def _extract_fw_teams(title: str):
    """
    Extract (home_team, away_team) from FW page title like:
    'AFL Match Statistics : Richmond defeats Carlton at MCG Round 1 ...'
    or 'AFL Match Statistics : Richmond defeated by Carlton at MCG ...'
    Returns (None, None) if not parseable.
    """
    # Pattern: 'TeamA (defeats|defeated by|drew with) TeamB at Venue'
    m = re.search(
        r':\s+(.+?)\s+(defeats|defeated by|drew with)\s+(.+?)\s+at\s+',
        title
    )
    if not m:
        return None, None
    t1, verb, t2 = m.group(1).strip(), m.group(2), m.group(3).strip()
    if verb == "defeated by":
        # t1 lost to t2, so t2 is the winner but t1 is still listed first (home)
        return normalise_team(t1), normalise_team(t2)
    return normalise_team(t1), normalise_team(t2)


def backfill_season(year_from: int, year_to: int, players_dir: Path) -> None:
    """
    Backfill FW-exclusive columns (metres_gained, score_involvements, etc.)
    into existing historical player CSVs for seasons year_from..year_to.

    Walks FW MIDs sequentially from a known season anchor and matches games
    to our data by (home_team, away_team, match_date). This is robust to FW's
    non-uniform MID numbering (offset formula was unreliable).
    """
    mdf_path = players_dir.parent.parent / "processed" / "v1" / "mdf_processed.parquet"
    if not mdf_path.exists():
        print(f"ERROR: {mdf_path} not found. Run `make process` first.")
        return

    if year_from not in FW_SEASON_ANCHORS:
        print(f"ERROR: No FW anchor known for year {year_from}. Add to FW_SEASON_ANCHORS.")
        return

    next_year_anchor = FW_SEASON_ANCHORS.get(year_to + 1)
    if next_year_anchor is None:
        # Latest-season backfills do not have a future anchor yet. Use a generous
        # fallback window and let the script stop naturally on the first 404 page.
        next_year_anchor = FW_SEASON_ANCHORS[year_to] + 1500
        print(f"Warning: no FW anchor known for year {year_to + 1}; using fallback stop point {next_year_anchor}.")

    mdf = pd.read_parquet(mdf_path)
    games = mdf[
        (mdf["year"] >= year_from) & (mdf["year"] <= year_to)
    ][["mid", "year", "round_num", "team_1_team_name", "team_2_team_name", "date"]].drop_duplicates()

    # Build lookup: (team_a_norm, team_b_norm, date) -> game row
    game_lookup = {}
    for _, g in games.iterrows():
        team_1 = g["team_1_team_name"]
        team_2 = g["team_2_team_name"]
        if pd.isna(team_1) or pd.isna(team_2):
            continue
        if str(team_1).strip() == "" or str(team_2).strip() == "":
            continue

        d = g["date"]
        if hasattr(d, "date"):
            d = d.date()
        key = (normalise_team(team_1), normalise_team(team_2), d)
        game_lookup[key] = g
        # Also add reversed key so team order doesn't matter
        key_rev = (normalise_team(team_2), normalise_team(team_1), d)
        game_lookup[key_rev] = g

    fw_mid_start = FW_SEASON_ANCHORS[year_from]
    fw_mid_end = next_year_anchor
    total_fw = fw_mid_end - fw_mid_start
    total_games = len(games)

    print(f"Backfilling {year_from}–{year_to} ({total_games} games).")
    print(f"Walking FW MIDs {fw_mid_start}–{fw_mid_end - 1} ({total_fw} candidates)...")

    updated_rows = 0
    matched_games = 0
    skipped_no_match = 0
    skipped_no_adv = 0
    errors = 0

    for fw_mid in range(fw_mid_start, fw_mid_end):
        # Fetch basic tab to identify the game
        basic_url = f"{FW_BASE}?mid={fw_mid}"
        try:
            resp = requests.get(basic_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 404:
                skipped_no_match += 1
                continue
            resp.raise_for_status()
            basic_soup = BeautifulSoup(resp.text, "html.parser")
        except Exception as e:
            print(f"  [{fw_mid}] ❌ Fetch error: {e}")
            errors += 1
            time.sleep(1)
            continue

        if is_page_not_found(basic_soup):
            skipped_no_match += 1
            continue

        title = basic_soup.title.text if basic_soup.title else ""
        fw_date = _parse_fw_date(title)
        fw_team1, fw_team2 = _extract_fw_teams(title)

        if not fw_date or not fw_team1:
            skipped_no_match += 1
            continue

        key = (fw_team1, fw_team2, fw_date)
        if key not in game_lookup:
            # Not a game we need — silent skip (common for historical games in same MID range)
            skipped_no_match += 1
            time.sleep(0.3)
            continue

        game = game_lookup[key]
        year = int(game["year"])
        round_name = str(game["round_num"])
        team1 = game["team_1_team_name"]
        team2 = game["team_2_team_name"]
        matched_games += 1

        print(f"  [fw={fw_mid}] matched: {year} {round_name} {team1} vs {team2}")

        # Fetch advanced tab
        try:
            time.sleep(0.8)
            adv_soup = get_soup(f"{FW_BASE}?mid={fw_mid}&advv=Y")
            time.sleep(0.8)
        except Exception as e:
            print(f"    ❌ Advanced fetch failed: {e}")
            errors += 1
            continue

        if is_page_not_found(adv_soup):
            print(f"    ⚠ No advanced tab (fw_mid={fw_mid})")
            skipped_no_adv += 1
            continue

        adv_by_team = dict(find_stat_tables(adv_soup, ADV_HEADER))
        basic_by_team = dict(find_stat_tables(basic_soup, BASIC_HEADER))

        if not adv_by_team:
            print(f"    ⚠ No advanced tables found")
            skipped_no_adv += 1
            continue

        for team, adv_rows in adv_by_team.items():
            basic_rows = basic_by_team.get(team, [])
            basic_by_last = {_last_name(r["Player"]): r for r in basic_rows}

            for arow in adv_rows:
                pname = arow["Player"]
                brow = basic_by_last.get(_last_name(pname), {})
                fw_data = {
                    "effective_disposals": to_int(arow.get("ED")),
                    "disposal_efficiency": to_float(arow.get("DE%")),
                    "score_involvements": to_int(arow.get("SI")),
                    "metres_gained": to_int(arow.get("MG")),
                    "turnovers": to_int(arow.get("TO")),
                    "intercepts": to_int(arow.get("ITC")),
                    "tackles_inside_50": to_int(arow.get("T5")),
                    "supercoach_score": to_int(brow.get("SC")),
                }
                if _backfill_player_row(pname, fw_data, year, round_name, players_dir):
                    updated_rows += 1

        # Progress report every 50 matched games
        if matched_games % 50 == 0:
            print(f"  Progress: {matched_games}/{total_games} games matched, "
                  f"{updated_rows} player-rows updated (fw_mid={fw_mid})")

    print(f"\n✅ Backfill done: {matched_games} games matched, {updated_rows} player-rows updated.")
    print(f"   Skipped: {skipped_no_match} (no match), {skipped_no_adv} (no advanced tab), {errors} errors.")
    if updated_rows:
        print("Run `make process` to rebuild parquets with new columns.")


# ── main ─────────────────────────────────────────────────────────────────────

def load_fixture() -> list:
    path = resolve_fixture_path()
    with open(path) as f:
        return json.load(f)


def is_page_not_found(soup: BeautifulSoup) -> bool:
    return "Page Not Found" in soup.get_text()


def scrape_update(players_dir: Path, skip: bool) -> None:
    """Increment FW MIDs from the base until a 'Page Not Found' is hit."""
    fw_mid = FW_MID_BASE
    our_mid = OUR_MID_BASE
    scraped = 0
    checked = 0

    fixture = load_fixture()
    fixture_by_mid = {g["mid"]: g for g in fixture}

    print(f"Starting auto-update from FW MID {fw_mid}...")
    while True:
        basic_url = f"{FW_BASE}?mid={fw_mid}"
        try:
            resp = requests.get(basic_url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            basic_soup = BeautifulSoup(resp.text, "html.parser")
        except Exception as e:
            print(f"  ❌ Fetch error at fw_mid={fw_mid}: {e}")
            break

        if is_page_not_found(basic_soup):
            print(f"  ⏹  fw_mid={fw_mid} — page not found (no more played games)")
            break

        checked += 1

        # Use fixture game if available (preserves exact DateUtc for correct ordering)
        fixture_game = fixture_by_mid.get(our_mid)
        if not fixture_game:
            meta = parse_match_meta(basic_soup)
            team1, team2, _ = parse_quarter_scores(basic_soup)
            year = meta["year"] or 2026
            round_name = meta["round"] or ""
            fixture_game = {
                "DateUtc": f"{year}-01-01T00:00:00",
                "RoundName": round_name,
                "HomeTeam": team1 or "",
                "AwayTeam": team2 or "",
                "Location": meta["venue"] or "",
            }

        result = scrape_match(our_mid, fixture_game, players_dir, skip_existing=skip)
        if result:
            scraped += 1

        fw_mid += 1
        our_mid += 1
        time.sleep(0.6)

    print(f"\n✅ Done. Checked {checked} games, scraped {scraped} new.")
    if scraped:
        print("Run `make process` to rebuild parquets.")


def main():
    parser = argparse.ArgumentParser(description="Scrape FootyWire match stats (2026+)")
    parser.add_argument("--round", dest="round_name",
                        help='Round name e.g. "Round 1" or "Opening Round"')
    parser.add_argument("--mid", type=int, help="Our internal mid (e.g. 6037)")
    parser.add_argument("--season", type=int, help="Scrape all games for a season year")
    parser.add_argument("--update", action="store_true",
                        help="Auto-scrape all played games by incrementing FW MIDs until empty page")
    parser.add_argument("--backfill", nargs=2, type=int, metavar=("FROM_YEAR", "TO_YEAR"),
                        help="Backfill FW-exclusive columns into historical CSVs, e.g. --backfill 2020 2025")
    parser.add_argument("--no-skip", action="store_true",
                        help="Re-scrape even if already exists")
    args = parser.parse_args()

    settings = Settings()
    players_dir = settings.PLAYERS_DIR

    skip = not args.no_skip

    if args.backfill:
        backfill_season(args.backfill[0], args.backfill[1], players_dir)
        return

    if args.update:
        scrape_update(players_dir, skip)
        return

    fixture = load_fixture()

    if args.mid:
        games = [g for g in fixture if g["mid"] == args.mid]
    elif args.round_name:
        games = [g for g in fixture
                 if g["RoundName"].lower() == args.round_name.lower()]
    elif args.season:
        games = [g for g in fixture if int(g["DateUtc"][:4]) == args.season]
    else:
        parser.error("Specify --round, --mid, --season, or --update")

    if not games:
        print("No games found for the given filter.")
        sys.exit(1)

    print(f"Scraping {len(games)} game(s)...")
    scraped = sum(scrape_match(g["mid"], g, players_dir, skip_existing=skip)
                  for g in games)
    print(f"\n✅ Done. Scraped {scraped}/{len(games)} games.")
    if scraped:
        print("Run `make process` to rebuild parquets.")


if __name__ == "__main__":
    main()
