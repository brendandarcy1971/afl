#!/usr/bin/env python3
"""
Scrape announced AFL team lineups from FootyWire and write to
data/raw/next_round_lineups.json in the format expected by TeamFeatureEngineer:

    [{"RoundName": "Round 1", "team": "Sydney", "players": ["Player A", ...]}, ...]

Usage:
    python3 scripts/scrape_lineups.py --round "Opening Round"
    python3 scripts/scrape_lineups.py --round "Round 1" --dry-run
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import Settings

# FootyWire team name → canonical model team name
FOOTYWIRE_TEAM_MAP = {
    "Adelaide Crows": "Adelaide",
    "Adelaide": "Adelaide",
    "Brisbane Lions": "Brisbane Lions",
    "Brisbane": "Brisbane Lions",
    "Carlton": "Carlton",
    "Collingwood": "Collingwood",
    "Essendon": "Essendon",
    "Fremantle": "Fremantle",
    "Geelong Cats": "Geelong",
    "Geelong": "Geelong",
    "Gold Coast Suns": "Gold Coast",
    "Gold Coast": "Gold Coast",
    "GWS Giants": "Greater Western Sydney",
    "Greater Western Sydney": "Greater Western Sydney",
    "GWS": "Greater Western Sydney",
    "Hawthorn": "Hawthorn",
    "Melbourne": "Melbourne",
    "North Melbourne": "North Melbourne",
    "Kangaroos": "North Melbourne",
    "Port Adelaide": "Port Adelaide",
    "Richmond": "Richmond",
    "St Kilda": "St Kilda",
    "Sydney Swans": "Sydney",
    "Sydney": "Sydney",
    "West Coast Eagles": "West Coast",
    "West Coast": "West Coast",
    "Western Bulldogs": "Western Bulldogs",
    "Bulldogs": "Western Bulldogs",
}

FOOTYWIRE_URL = "https://www.footywire.com/afl/footy/afl_team_selections"

# Prefixes that should keep their capitalisation pattern (e.g. Mc, Mac, O')
_MC_RE = __import__("re").compile(r"^(mc|mac)(.)", __import__("re").IGNORECASE)
_O_RE = __import__("re").compile(r"^o-")


def _slug_to_name(slug: str) -> str:
    """
    Convert a FootyWire player slug to a properly capitalised name.

    Handles:
      "isaac-heeney"      → "Isaac Heeney"
      "hugh-mccluggage"   → "Hugh McCluggage"
      "oscar-mcinerney"   → "Oscar McInerney"
      "connor-o-sullivan" → "Connor O'Sullivan"
      "sam-de-koning"     → "Sam De Koning"
    """
    import re
    parts = slug.split("-")
    result = []
    i = 0
    while i < len(parts):
        word = parts[i]
        # Handle O' surnames: "o", "sullivan" → "O'Sullivan"
        if word.lower() == "o" and i + 1 < len(parts):
            result.append("O'" + parts[i + 1].capitalize())
            i += 2
            continue
        # Handle Mc/Mac prefixes: "mccluggage" or split "mc","cluggage"
        mc_match = re.match(r"^(mc|mac)(.+)$", word, re.IGNORECASE)
        if mc_match:
            prefix = mc_match.group(1).capitalize()  # "Mc" or "Mac"
            rest = mc_match.group(2).capitalize()
            result.append(prefix + rest)
            i += 1
            continue
        # Handle split Mc: word="mc", next="cluggage"
        if word.lower() in ("mc", "mac") and i + 1 < len(parts):
            result.append(word.capitalize() + parts[i + 1].capitalize())
            i += 2
            continue
        result.append(word.capitalize())
        i += 1
    return " ".join(result)
HEADERS = {
    "User-Agent": "AFL-Predict lineup scraper - brendan@footyscience.com.au"
}


def fetch_page(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    time.sleep(1)
    return BeautifulSoup(resp.content, "html.parser")


def parse_lineups(soup: BeautifulSoup) -> list[dict]:
    """
    Parse team lineups from the FootyWire afl_team_selections page.

    The page renders match selection tables. Each match has two team columns.
    Player names appear as <a> links with href like:
        pp-sydney-swans--isaac-heeney
    or as plain text in table cells (abbreviated: "I Heeney").

    We extract full names from link hrefs where available, falling back to
    the visible abbreviated text.
    """
    lineups = []

    # Find all tables that contain player data
    # Each match selection is typically in a <table> with class containing 'tbtitle'
    # Player links use href pattern: pp-TEAM--PLAYER

    # Collect all player anchor tags grouped by their team section
    # Strategy: find team header cells, then collect player links beneath them

    # The page uses a layout where each "match" has two halves (home/away team)
    # Team names appear in bold headers; players listed below by position

    teams_seen = {}  # team_name -> [player_name, ...]

    # Find team header links (e.g. /afl/footy/th-sydney-swans)
    team_headers = soup.find_all("a", href=lambda h: h and "/footy/th-" in h)

    # Build a list of (team_element, canonical_name) pairs
    team_sections = []
    for th in team_headers:
        raw_name = th.get_text(strip=True)
        canonical = FOOTYWIRE_TEAM_MAP.get(raw_name)
        if canonical:
            team_sections.append((th, canonical))

    if not team_sections:
        print("  Warning: no team headers found via /footy/th- links")
        # Fallback: look for bold text that matches known team names
        for tag in soup.find_all(["b", "strong", "td"]):
            text = tag.get_text(strip=True)
            if text in FOOTYWIRE_TEAM_MAP:
                team_sections.append((tag, FOOTYWIRE_TEAM_MAP[text]))

    # For each team header, walk forward in the DOM to collect player links
    # Player hrefs look like: pp-geelong-cats--rhys-stanley
    all_player_links = soup.find_all("a", href=lambda h: h and h.startswith("pp-"))

    # Group player links by team slug derived from href
    team_slug_to_players: dict[str, list[str]] = {}
    for a in all_player_links:
        href = a.get("href", "")
        # href format: pp-TEAM-SLUG--FIRSTNAME-LASTNAME
        if "--" not in href:
            continue
        parts = href[3:]  # strip leading "pp-"
        team_slug, player_slug = parts.split("--", 1)
        # Convert slug to display name: "isaac-heeney" → "Isaac Heeney"
        player_name = _slug_to_name(player_slug)
        if team_slug not in team_slug_to_players:
            team_slug_to_players[team_slug] = []
        if player_name not in team_slug_to_players[team_slug]:
            team_slug_to_players[team_slug].append(player_name)

    # Map team slug → canonical name
    # slug examples: "sydney-swans", "geelong-cats", "north-melbourne"
    slug_to_canonical: dict[str, str] = {}
    for slug in team_slug_to_players:
        # Try direct match via display name reconstruction
        display = _slug_to_name(slug)
        if display in FOOTYWIRE_TEAM_MAP:
            slug_to_canonical[slug] = FOOTYWIRE_TEAM_MAP[display]
        else:
            # Try partial matches
            for fw_name, canonical in FOOTYWIRE_TEAM_MAP.items():
                fw_slug = fw_name.lower().replace(" ", "-")
                if slug == fw_slug or slug.startswith(fw_slug) or fw_slug.startswith(slug):
                    slug_to_canonical[slug] = canonical
                    break

    for slug, players in team_slug_to_players.items():
        canonical = slug_to_canonical.get(slug)
        if not canonical:
            print(f"  Warning: could not map team slug '{slug}' to canonical name")
            continue
        lineups.append({
            "team": canonical,
            "players": players,
        })

    return lineups


def scrape_lineups(round_name: str, dry_run: bool = False) -> list[dict]:
    print(f"Fetching team selections from FootyWire...")
    soup = fetch_page(FOOTYWIRE_URL)

    # Extract page title to show what round is currently displayed
    title_tag = soup.find("title")
    page_title = title_tag.get_text(strip=True) if title_tag else "unknown"
    print(f"  Page: {page_title}")

    lineups = parse_lineups(soup)

    if not lineups:
        print("ERROR: No lineups parsed from page. The page structure may have changed.")
        sys.exit(1)

    # Attach RoundName to each entry
    for entry in lineups:
        entry["RoundName"] = round_name

    # Sort by team name for readability
    lineups.sort(key=lambda x: x["team"])

    print(f"\nParsed {len(lineups)} team lineup(s):")
    for entry in lineups:
        print(f"  {entry['team']}: {len(entry['players'])} players")
        if entry['players']:
            print(f"    First 5: {', '.join(entry['players'][:5])}")

    return lineups


def save_lineups(lineups: list[dict], round_name: str) -> Path:
    settings = Settings()
    out_path = Path(settings.RAW_DATA_DIR) / "next_round_lineups.json"

    # If file exists, merge: keep other rounds, replace this round's data
    existing = []
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        existing = [e for e in existing if e.get("RoundName") != round_name]

    merged = existing + lineups
    merged.sort(key=lambda x: (x.get("RoundName", ""), x.get("team", "")))

    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)

    return out_path


def main():
    parser = argparse.ArgumentParser(description="Scrape AFL team lineups from FootyWire")
    parser.add_argument(
        "--round", required=True,
        help='Round name matching fixture RoundName, e.g. "Opening Round" or "Round 1"'
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Parse and print lineups but do not write to file"
    )
    args = parser.parse_args()

    lineups = scrape_lineups(args.round, dry_run=args.dry_run)

    if args.dry_run:
        print("\n[Dry run] Would write:")
        print(json.dumps(lineups, indent=2))
    else:
        out_path = save_lineups(lineups, args.round)
        print(f"\nWritten to {out_path} ({len(lineups)} teams for '{args.round}')")


if __name__ == "__main__":
    main()
