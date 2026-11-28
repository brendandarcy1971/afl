#!/usr/bin/env python3
"""Download the current AFL fixture from FootyWire and save it in the raw fixture format used by the app.

The project expects a list of match objects with keys like:
  - mid
  - rid
  - RoundName
  - DateUtc
  - Location
  - HomeTeam
  - AwayTeam
  - HomeTeamScore
  - AwayTeamScore

This script fetches the live FootyWire fixture page for the chosen year and writes:
  data/raw/{year}_fixture_adjusted.json
  data/raw/{year}_fixture.json
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

TEAM_ALIASES = {
    "Brisbane": "Brisbane Lions",
    "GWS": "Greater Western Sydney",
    "Western": "Western Bulldogs",
    "Gold Coast SUNS": "Gold Coast",
    "Sydney Swans": "Sydney",
    "Geelong Cats": "Geelong",
    "North Melbourne Kangaroos": "North Melbourne",
    "Port Adelaide Power": "Port Adelaide",
    "West Coast Eagles": "West Coast",
    "Western Bulldogs Bulldogs": "Western Bulldogs",
    "Greater Western Sydney Giants": "Greater Western Sydney",
}

TEAM_NAMES = [
    "Adelaide", "Brisbane Lions", "Carlton", "Collingwood", "Essendon",
    "Fremantle", "Geelong", "Gold Coast", "Greater Western Sydney", "Hawthorn",
    "Melbourne", "North Melbourne", "Port Adelaide", "Richmond", "St Kilda",
    "Sydney", "West Coast", "Western Bulldogs",
]


def fetch_fixture_page(year: int) -> str:
    url = f"https://www.footywire.com/afl/footy/ft_match_list?year={year}"
    response = requests.get(
        url,
        timeout=30,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    response.raise_for_status()
    return response.text


def normalize_team_name(name: str) -> str:
    value = name.strip().replace("\u00a0", " ")
    if value in TEAM_ALIASES:
        return TEAM_ALIASES[value]
    for alias, canonical in TEAM_ALIASES.items():
        if value.startswith(alias + " "):
            return canonical
    return value


def parse_match_row(text: str, year: int):
    match = re.match(
        r"^(?P<day>Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+"
        r"(?P<date>\d{1,2})\s+"
        r"(?P<month>[A-Za-z]{3})\s+"
        r"(?P<time>\d{1,2}:\d{2}(?:am|pm))\s+"
        r"(?P<body>.+)$",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None

    month = MONTHS[match.group("month").title()]
    day = int(match.group("date"))
    time_text = match.group("time").lower()
    hour = int(time_text.split(":")[0])
    minute = int(time_text.split(":")[1][:-2])
    if "pm" in time_text and hour < 12:
        hour += 12
    if "am" in time_text and hour == 12:
        hour = 0

    body = match.group("body").strip()
    if " v " not in body:
        return None
    home_text, tail = body.split(" v ", 1)
    home = normalize_team_name(home_text.strip())

    venue_match = None
    candidates = sorted(set(TEAM_NAMES + list(TEAM_ALIASES.keys())), key=len, reverse=True)
    for team in candidates:
        if tail.startswith(team):
            away = normalize_team_name(team)
            venue = tail[len(team):].strip()
            venue_match = (away, venue)
            break

    if venue_match is None:
        # Fallback: assume the last token group is the venue after a single away-team segment.
        parts = tail.split()
        if len(parts) < 2:
            return None
        away = normalize_team_name(" ".join(parts[:-1]))
        venue = parts[-1]
    else:
        away, venue = venue_match

    date_obj = datetime(year, month, day, hour, minute)
    utc_dt = date_obj - timedelta(hours=11)
    date_utc = utc_dt.strftime("%Y-%m-%d %H:%M:%SZ")

    return {
        "DateUtc": date_utc,
        "Location": venue,
        "HomeTeam": home,
        "AwayTeam": away,
    }


def build_fixture(year: int):
    html = fetch_fixture_page(year)
    soup = BeautifulSoup(html, "html.parser")
    round_anchors = list(soup.select('a[name^="round_"]'))
    if not round_anchors:
        raise RuntimeError(f"No fixture anchors found for year {year} on FootyWire.")

    matches = []
    rid = 4000

    for anchor in round_anchors:
        row = anchor.find_parent("tr")
        if row is None:
            continue
        round_name = row.get_text(" ", strip=True).replace("\xa0", " ").strip()
        if not round_name.startswith("Round "):
            continue

        round_matches = []
        for sib in row.next_siblings:
            if getattr(sib, "name", None) != "tr":
                continue
            text = " ".join(part.strip() for part in sib.get_text(" ", strip=True).split())
            if not text:
                continue
            if text.startswith("Round "):
                break
            if text.startswith("Date "):
                continue
            parsed = parse_match_row(text, year)
            if parsed is None:
                continue
            round_matches.append({
                "mid": len(matches) + len(round_matches) + 7000,
                "rid": rid,
                "RoundName": round_name,
                "DateUtc": parsed["DateUtc"],
                "Location": parsed["Location"],
                "HomeTeam": parsed["HomeTeam"],
                "AwayTeam": parsed["AwayTeam"],
                "HomeTeamScore": None,
                "AwayTeamScore": None,
            })

        if not round_matches:
            # skip over non-match blocks without rounding; continue scanning later anchors
            continue

        matches.extend(round_matches)
        rid += 1

    if not matches:
        raise RuntimeError(f"No match rows extracted for year {year}.")

    return matches


def save_fixture(year: int, matches):
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    adjusted_path = RAW_DIR / f"{year}_fixture_adjusted.json"
    with open(adjusted_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2)

    plain = [{
        "MatchNumber": i + 1,
        "RoundNumber": m["rid"] - 4000,
        "DateUtc": m["DateUtc"],
        "Location": m["Location"],
        "HomeTeam": m["HomeTeam"],
        "AwayTeam": m["AwayTeam"],
        "Group": None,
        "HomeTeamScore": None,
        "AwayTeamScore": None,
    } for i, m in enumerate(matches)]

    plain_path = RAW_DIR / f"{year}_fixture.json"
    with open(plain_path, "w", encoding="utf-8") as f:
        json.dump(plain, f, indent=2)

    print(f"Saved {len(matches)} matches to {adjusted_path.name} and {plain_path.name}")


def main():
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2027
    matches = build_fixture(year)
    save_fixture(year, matches)


if __name__ == "__main__":
    main()
