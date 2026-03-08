"""
Scrape ALL FootyWire match data (fw_mid=1 to max) and store raw.

Stores two outputs:
  data/raw/fw_raw/meta.csv         — one row per fw_mid (match metadata)
  data/raw/fw_raw/players.csv      — one row per player per match (all stats)

Both files are append-only and resume-safe: already-scraped fw_mids are skipped.
Stops after N consecutive 404s (default: 50) to detect end of populated MIDs.

Usage:
    python3 scripts/scrape_fw_raw.py                    # full scrape from fw=1
    python3 scripts/scrape_fw_raw.py --start 9307       # resume/partial from fw_mid
    python3 scripts/scrape_fw_raw.py --start 1 --end 500
    python3 scripts/scrape_fw_raw.py --start 11000 --end 11408
"""

import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ── constants ─────────────────────────────────────────────────────────────────

FW_BASE = "https://www.footywire.com/afl/footy/ft_match_statistics"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

OUT_DIR = Path(__file__).parent.parent / "data" / "raw" / "fw_raw"
META_CSV = OUT_DIR / "meta.csv"
PLAYERS_CSV = OUT_DIR / "players.csv"

# Basic tab columns (in order from FW page) — modern format (AF/SC added ~2000s)
BASIC_HEADER = ["Player", "K", "HB", "D", "M", "G", "B", "T", "HO", "GA",
                "I50", "CL", "CG", "R50", "FF", "FA", "AF", "SC"]

# Legacy basic header used for older seasons (no GA, I50, CL, CG, R50, AF, SC)
BASIC_HEADER_LEGACY = ["Player", "K", "HB", "D", "M", "G", "B", "T", "HO", "FF", "FA"]

# All recognised basic headers
ALL_BASIC_HEADERS = [BASIC_HEADER, BASIC_HEADER_LEGACY]

# Advanced tab columns (in order from FW page)
ADV_HEADER = ["Player", "CP", "UP", "ED", "DE%", "CM", "GA", "MI5", "1%", "BO",
              "CCL", "SCL", "SI", "MG", "TO", "ITC", "T5", "TOG%"]

META_FIELDS = [
    "fw_mid", "title", "year", "round", "home_team", "away_team", "venue",
    "match_date",
    # quarter scores
    "home_q1", "home_q2", "home_q3", "home_q4", "home_et",
    "away_q1", "away_q2", "away_q3", "away_q4", "away_et",
    "home_score", "away_score",
]

PLAYER_FIELDS = [
    "fw_mid", "team", "player",
    # basic
    "kicks", "handballs", "disposals", "marks", "goals", "behinds",
    "tackles", "hit_outs", "goal_assist", "inside_50s", "clearances",
    "clangers", "rebound_50s", "free_kicks_for", "free_kicks_against",
    "afl_fantasy", "supercoach",
    # advanced
    "contested_possessions", "uncontested_possessions",
    "effective_disposals", "disposal_efficiency",
    "contested_marks", "marks_inside_50", "one_percenters", "bounces",
    "centre_clearances", "stoppage_clearances",
    "score_involvements", "metres_gained", "turnovers",
    "intercepts", "tackles_inside_50", "time_on_ground_pct",
]

CONSECUTIVE_404_LIMIT = 500


# ── helpers ───────────────────────────────────────────────────────────────────

def fetch(url: str, timeout: int = 15):
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    return resp


def soup_from(resp) -> BeautifulSoup:
    return BeautifulSoup(resp.text, "html.parser")


def is_not_found(soup: BeautifulSoup) -> bool:
    return "Page Not Found" in (soup.title.text if soup.title else "") or \
           "Page Not Found" in soup.get_text()[:500]


def parse_date(title: str):
    """Extract date from FW title: '...Thursday, 22nd March 2018' -> date object or None."""
    m = re.search(r'\b(\d{1,2})(?:st|nd|rd|th)\s+(\w+)\s+(\d{4})\b', title)
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date()
    except ValueError:
        return None


def parse_year_from_date(d) -> int | None:
    if d:
        return d.year
    return None


def parse_round(title: str) -> str:
    """Extract round string from title: 'Round 1', 'Preliminary Final', etc."""
    # Match 'Round N', 'Opening Round', or final type names
    m = re.search(
        r'\b(Opening Round|Round \d+|Elimination Final|Qualifying Final|'
        r'First Semi Final|Second Semi Final|Semi Final|Preliminary Final|Grand Final)\b',
        title, re.IGNORECASE
    )
    return m.group(1) if m else ""


def parse_venue(title: str) -> str:
    """Extract venue: '...at MCG Round 1...' -> 'MCG'."""
    m = re.search(r'\bat\s+(.+?)\s+(?:Round|Elimination|Qualifying|Semi|Preliminary|Grand)', title)
    return m.group(1).strip() if m else ""


def parse_teams_from_title(title: str):
    """
    Extract (team1, team2) from title like:
    'AFL Match Statistics : Richmond defeats Carlton at MCG Round 1 ...'
    Returns (home_team, away_team) — note FW lists winner first regardless of home/away.
    We just store both and let the merge figure out home/away from our data.
    """
    m = re.search(
        r':\s+(.+?)\s+(defeats|defeated by|drew with)\s+(.+?)\s+at\s+',
        title
    )
    if not m:
        return "", ""
    t1, verb, t2 = m.group(1).strip(), m.group(2), m.group(3).strip()
    # For consistency: store (t1, t2) — t1 defeated t2, or t1 was defeated by t2
    return t1, t2


def find_stat_table(soup: BeautifulSoup, expected_headers) -> list[tuple[str, list]]:
    """
    Find player stat tables matching any of the expected headers.
    expected_headers: a single list or a list of lists.
    Returns list of (team_name, [row_dicts]).
    """
    if expected_headers and not isinstance(expected_headers[0], list):
        expected_headers = [expected_headers]

    results = []
    tables = soup.find_all("table")

    for i, tbl in enumerate(tables):
        rows = tbl.find_all("tr")
        if not rows:
            continue
        header = [td.get_text(strip=True) for td in rows[0].find_all("td")]

        matched_header = None
        for eh in expected_headers:
            if header == eh:
                matched_header = eh
                break
        if not matched_header:
            continue

        # Find team name from nearby preceding table containing "Match Statistics"
        team_name = ""
        for j in range(i - 1, max(i - 8, -1), -1):
            prev = tables[j].get_text(" ", strip=True)
            if "Match Statistics" in prev:
                mm = re.match(r"^([A-Za-z ]+?)\s+Match Statistics", prev)
                if mm:
                    team_name = mm.group(1).strip()
                break

        player_rows = []
        for row in rows[1:]:
            cells = [td.get_text(strip=True) for td in row.find_all("td")]
            if len(cells) != len(matched_header):
                continue
            player_rows.append(dict(zip(matched_header, cells)))

        if player_rows:
            results.append((team_name, player_rows))

    return results


def parse_quarter_scores(soup: BeautifulSoup):
    """
    Extract quarter-by-quarter scores and teams from the scoreboard table.
    FW layout: a table containing rows like:
      ['Team', 'Q1', 'Q2', 'Q3', 'Q4', 'Total']  (header)
      ['Carlton', '1.2', '3.5', '5.8', '7.11', '53']
      ['Richmond', '4.3', '8.7', '11.11', '16.14', '110']
    Returns dict with home_team, away_team, q1-q4, and total scores.
    """
    scores = {
        "home_team": "", "away_team": "",
        "home_q1": "", "home_q2": "", "home_q3": "", "home_q4": "", "home_et": "",
        "away_q1": "", "away_q2": "", "away_q3": "", "away_q4": "", "away_et": "",
        "home_score": "", "away_score": "",
    }

    # FW score table uses <th> for Q1-Q4/Final headers and <td> for team rows.
    # The <td> cells for scores are unclosed in the HTML, so we find the table
    # by locating the <th> header row containing "Q1", then read the next two rows.
    # FW score rows use unclosed <td> tags — BS4 merges them into one cell.
    # Parse directly from the raw HTML response text.
    # Structure per team row:
    #   <td class="leftbold" ...><a href="...">TeamName</a></td>
    #   <td align="center">G.B \n<td align="center">G.B \n... <td align="center">Total\n</tr>
    raw = soup.decode() if hasattr(soup, 'decode') else str(soup)

    score_row_pattern = re.compile(
        r'class="leftbold"[^>]*>\s*<a[^>]*>([^<]+)</a></td>\s*'  # team name
        r'<td[^>]*>\s*(\d+\.\d+)\s*\n'                            # Q1
        r'<td[^>]*>\s*(\d+\.\d+)\s*\n'                            # Q2
        r'<td[^>]*>\s*(\d+\.\d+)\s*\n'                            # Q3
        r'<td[^>]*>\s*(\d+\.\d+)\s*\n'                            # Q4
        r'(?:<td[^>]*>\s*(\d+\.\d+)\s*\n)?'                       # ET (optional)
        r'<td[^>]*>\s*(\d+)',                                      # Total
        re.DOTALL
    )
    for tidx, m in enumerate(score_row_pattern.finditer(raw)):
        if tidx >= 2:
            break
        prefix = "home_" if tidx == 0 else "away_"
        key_team = "home_team" if tidx == 0 else "away_team"
        scores[key_team] = m.group(1).strip()
        scores[f"{prefix}q1"] = m.group(2)
        scores[f"{prefix}q2"] = m.group(3)
        scores[f"{prefix}q3"] = m.group(4)
        scores[f"{prefix}q4"] = m.group(5)
        if m.group(6):
            scores[f"{prefix}et"] = m.group(6)
        scores[f"{prefix}score"] = m.group(7)

    return scores


def load_done_mids(path: Path) -> set:
    """Load set of fw_mids already scraped from existing CSV."""
    done = set()
    if not path.exists():
        return done
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                done.add(int(row["fw_mid"]))
            except (KeyError, ValueError):
                pass
    return done


def write_meta_row(row: dict, first: bool):
    mode = "w" if first else "a"
    with open(META_CSV, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        if first:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in META_FIELDS})


def write_player_rows(rows: list[dict], first: bool):
    mode = "w" if first else "a"
    with open(PLAYERS_CSV, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PLAYER_FIELDS)
        if first:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in PLAYER_FIELDS})


# ── main scrape ───────────────────────────────────────────────────────────────

def scrape_match(fw_mid: int) -> tuple[dict, list[dict]] | None:
    """
    Fetch basic + advanced tabs for fw_mid.
    Returns (meta_row, player_rows) or None if not found.
    """
    # Basic tab
    resp = fetch(f"{FW_BASE}?mid={fw_mid}")
    if resp.status_code == 404:
        return None
    basic_soup = soup_from(resp)
    if is_not_found(basic_soup):
        return None

    title = basic_soup.title.text.strip() if basic_soup.title else ""

    match_date = parse_date(title)
    team1, team2 = parse_teams_from_title(title)
    quarter_scores = parse_quarter_scores(basic_soup)

    meta = {
        "fw_mid": fw_mid,
        "title": title,
        "year": parse_year_from_date(match_date) or "",
        "round": parse_round(title),
        "home_team": quarter_scores["home_team"] or team1,
        "away_team": quarter_scores["away_team"] or team2,
        "venue": parse_venue(title),
        "match_date": match_date.isoformat() if match_date else "",
        **{k: v for k, v in quarter_scores.items() if k not in ("home_team", "away_team")},
    }

    # Basic player stats — accept modern or legacy header
    basic_tables = find_stat_table(basic_soup, ALL_BASIC_HEADERS)
    basic_by_team = {team: rows for team, rows in basic_tables}

    # Advanced tab
    time.sleep(0.5)
    resp_adv = fetch(f"{FW_BASE}?mid={fw_mid}&advv=Y")
    adv_by_team = {}
    if resp_adv.status_code == 200:
        adv_soup = soup_from(resp_adv)
        if not is_not_found(adv_soup):
            adv_tables = find_stat_table(adv_soup, ADV_HEADER)
            adv_by_team = {team: rows for team, rows in adv_tables}

    # Merge player rows
    all_teams = set(basic_by_team) | set(adv_by_team)
    player_rows = []

    for team in all_teams:
        basic_rows = basic_by_team.get(team, [])
        adv_rows = adv_by_team.get(team, [])

        # Index adv rows by last name for merging
        adv_by_last = {}
        for r in adv_rows:
            last = r["Player"].split(",")[0].strip() if "," in r["Player"] else r["Player"].split()[-1]
            adv_by_last[last.lower()] = r

        for brow in basic_rows:
            pname = brow["Player"]
            last = pname.split(",")[0].strip() if "," in pname else pname.split()[-1]
            arow = adv_by_last.get(last.lower(), {})

            player_rows.append({
                "fw_mid": fw_mid,
                "team": team,
                "player": pname,
                # basic
                "kicks": brow.get("K", ""),
                "handballs": brow.get("HB", ""),
                "disposals": brow.get("D", ""),
                "marks": brow.get("M", ""),
                "goals": brow.get("G", ""),
                "behinds": brow.get("B", ""),
                "tackles": brow.get("T", ""),
                "hit_outs": brow.get("HO", ""),
                "goal_assist": brow.get("GA", ""),
                "inside_50s": brow.get("I50", ""),
                "clearances": brow.get("CL", ""),
                "clangers": brow.get("CG", ""),
                "rebound_50s": brow.get("R50", ""),
                "free_kicks_for": brow.get("FF", ""),
                "free_kicks_against": brow.get("FA", ""),
                "afl_fantasy": brow.get("AF", ""),
                "supercoach": brow.get("SC", ""),
                # advanced
                "contested_possessions": arow.get("CP", ""),
                "uncontested_possessions": arow.get("UP", ""),
                "effective_disposals": arow.get("ED", ""),
                "disposal_efficiency": arow.get("DE%", ""),
                "contested_marks": arow.get("CM", ""),
                "marks_inside_50": arow.get("MI5", ""),
                "one_percenters": arow.get("1%", ""),
                "bounces": arow.get("BO", ""),
                "centre_clearances": arow.get("CCL", ""),
                "stoppage_clearances": arow.get("SCL", ""),
                "score_involvements": arow.get("SI", ""),
                "metres_gained": arow.get("MG", ""),
                "turnovers": arow.get("TO", ""),
                "intercepts": arow.get("ITC", ""),
                "tackles_inside_50": arow.get("T5", ""),
                "time_on_ground_pct": arow.get("TOG%", ""),
            })

    return meta, player_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=11408)
    parser.add_argument("--max-consecutive-404", type=int, default=CONSECUTIVE_404_LIMIT)
    parser.add_argument("--force", action="store_true", help="Re-scrape already-scraped MIDs")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load already-scraped MIDs from both files (use meta as source of truth)
    done_mids = set() if args.force else load_done_mids(META_CSV)
    print(f"Already scraped: {len(done_mids)} matches. Resuming from fw_mid={args.start}...")

    meta_first_write = not META_CSV.exists() or args.force
    players_first_write = not PLAYERS_CSV.exists() or args.force

    consecutive_404s = 0
    scraped = 0
    skipped_done = 0
    skipped_404 = 0

    for fw_mid in range(args.start, args.end + 1):
        if fw_mid in done_mids:
            skipped_done += 1
            continue

        try:
            result = scrape_match(fw_mid)
        except Exception as e:
            print(f"  [{fw_mid}] ERROR: {e}")
            time.sleep(2)
            continue

        if result is None:
            consecutive_404s += 1
            skipped_404 += 1
            if consecutive_404s >= args.max_consecutive_404:
                print(f"  [{fw_mid}] {consecutive_404s} consecutive 404s — stopping.")
                break
            time.sleep(0.2)
            continue

        consecutive_404s = 0
        meta, player_rows = result

        write_meta_row(meta, first=meta_first_write)
        meta_first_write = False

        if player_rows:
            write_player_rows(player_rows, first=players_first_write)
            players_first_write = False

        scraped += 1
        label = f"{meta['year']} {meta['round']} {meta['home_team']} vs {meta['away_team']}"
        print(f"  [{fw_mid}] ✓ {label} ({len(player_rows)} players)")

        if scraped % 100 == 0:
            print(f"\n  --- Progress: {scraped} scraped, {skipped_404} 404s, fw_mid={fw_mid} ---\n")

        time.sleep(0.8)

    print(f"\nDone. Scraped {scraped} matches, skipped {skipped_done} already done, {skipped_404} 404s.")
    print(f"Output: {META_CSV}, {PLAYERS_CSV}")


if __name__ == "__main__":
    main()
