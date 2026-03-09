"""
Probe FootyWire MID gaps to find missing match pages.

For each unmatched mdf game (post-2010), we know the game sits between two
known fw_mids. This script probes every fw_mid in those ranges, checks the
page title for team+date match, and if found appends the result to
data/raw/fw_raw/meta.csv and data/raw/fw_raw/players.csv.

Usage:
    python3 scripts/probe_fw_gaps.py           # probe all known gaps, dry-run
    python3 scripts/probe_fw_gaps.py --write   # write matches into fw_raw CSVs
"""

import argparse
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Import shared helpers from scrape_fw_raw
sys.path.insert(0, str(Path(__file__).parent))
from scrape_fw_raw import (
    FW_BASE, HEADERS, META_CSV, PLAYERS_CSV, META_FIELDS, PLAYER_FIELDS,
    fetch, soup_from, is_not_found, parse_date,
    parse_teams_from_title, write_meta_row, write_player_rows,
    scrape_match,
)

# ── unmatched games (post-2010, excluding None vs None corrupt row) ──────────

# Each entry: (our_mid, year, round_label, t1, t2, date_str, fw_lo, fw_hi)
# fw_lo / fw_hi: the surrounding fw_mids from meta.csv (gap to probe is lo+1 .. hi-1)
GAPS = [
    # 2011 R7  Geelong vs North Melbourne 2011-05-07 — between fw=5184 (Apr 26) and fw=5200 (May 13)
    (3009, 2011, "Round 7",  "Geelong", "North Melbourne", "2011-05-07", 5184, 5200),
    # 2011 R13 Brisbane Lions vs Richmond  2011-06-18 — between fw=5236 (Jun 12) and fw=5250 (Jun 25)
    (3059, 2011, "Round 13", "Brisbane", "Richmond",        "2011-06-18", 5236, 5250),
    # 2012 R14 Geelong vs Port Adelaide    2012-07-01 — between fw=5445 (Jun 22) and fw=5464 (Jul 7)
    (3272, 2012, "Round 14", "Geelong", "Port Adelaide",    "2012-07-01", 5445, 5464),
    # 2013 R8  Hawthorn vs GWS             2013-05-18 — between fw=5609 (May 11) and fw=5624 (May 25)
    (3430, 2013, "Round 8",  "Hawthorn", "GWS",             "2013-05-18", 5609, 5624),
    # 2013 R9  Collingwood vs Sydney       2013-05-24 — between fw=5617 (May 18) and fw=5631 (May 31)
    (3437, 2013, "Round 9",  "Collingwood", "Sydney",        "2013-05-24", 5617, 5631),
    # 2013 R9  North Melbourne vs Adelaide 2013-05-26 — between fw=5621 (May 19) and fw=5633 (Jun 1)
    (3445, 2013, "Round 9",  "North Melbourne", "Adelaide",  "2013-05-26", 5621, 5633),
    # 2014 R10 Geelong vs North Melbourne  2014-05-23 — between fw=5830 (May 17) and fw=5838 (May 29)
    (3647, 2014, "Round 10", "Geelong", "North Melbourne",  "2014-05-23", 5830, 5838),
    # 2014 R21 Collingwood vs Brisbane     2014-08-16 — between fw=5927 (Aug 10) and fw=5940 (Aug 23)
    (3748, 2014, "Round 21", "Collingwood", "Brisbane",     "2014-08-16", 5927, 5940),
    # 2015 R9  Hawthorn vs Gold Coast      2015-05-30 — between fw=6031 (May 23) and fw=6047 (Jun 6)
    (3853, 2015, "Round 9",  "Hawthorn", "Gold Coast",      "2015-05-30", 6031, 6047),
    # 2015 R9  West Coast vs Geelong       2015-05-31 — between fw=6028 (May 23) and fw=6048 (Jun 6)
    (3858, 2015, "Round 9",  "West Coast", "Geelong",       "2015-05-31", 6028, 6048),
    # 2015 GF  West Coast vs Hawthorn      2015-10-03 — fw=6170 last scraped, probe 6171..6185
    (3984, 2015, "Grand Final", "West Coast", "Hawthorn",   "2015-10-03", 6170, 6185),
    # 2016 R1  Port Adelaide vs St Kilda   2016-03-27 — before fw=6182 (Apr 2)
    (3991, 2016, "Round 1",  "Port Adelaide", "St Kilda",   "2016-03-27", 6172, 6182),
    # 2017 R5  Fremantle vs North Melbourne 2017-04-22 — between fw=9336 (Apr 15) and fw=9356 (Apr 29)
    (4231, 2017, "Round 5",  "Fremantle", "North Melbourne","2017-04-22", 9336, 9356),
    # 2017 R15 Hawthorn vs Collingwood     2017-07-02 — between fw=9417 (Jun 24) and fw=9434 (Jul 8)
    (4317, 2017, "Round 15", "Hawthorn", "Collingwood",     "2017-07-02", 9417, 9434),
    # 2018 R5  Sydney vs Adelaide          2018-04-20 — between fw=9544 (Apr 14) and fw=9560 (Apr 28)
    (4435, 2018, "Round 5",  "Sydney", "Adelaide",          "2018-04-20", 9544, 9560),
    # 2020 R3  Collingwood vs St Kilda     2020-06-20 — between fw=10134 (Jun 14) and fw=10145 (Jun 26)
    (4834, 2020, "Round 3",  "Collingwood", "St Kilda",     "2020-06-20", 10134, 10145),
    # 2023 R9  Adelaide vs St Kilda        2023-05-14 — between fw=10816 (May 6) and fw=10834 (May 20)
    (5468, 2023, "Round 9",  "Adelaide", "St Kilda",        "2023-05-14", 10816, 10834),
    # 2024 R7  Brisbane Lions vs Geelong   2024-04-20 — between fw=11011 (Apr 14) and fw=11023 (Apr 25)
    (5656, 2024, "Round 7",  "Brisbane", "Geelong",         "2024-04-20", 11011, 11023),
]

TEAM_NORM = {
    'greater western sydney': 'gws', 'gws giants': 'gws',
    'brisbane lions': 'brisbane', 'brisbane bears': 'brisbane',
    'gold coast suns': 'gold coast',
    'west coast eagles': 'west coast',
    'adelaide crows': 'adelaide',
    'sydney swans': 'sydney',
    'western bulldogs': 'bulldogs', 'footscray': 'bulldogs',
    'north melbourne kangaroos': 'north melbourne',
}

def norm(t):
    t = t.lower().strip()
    return TEAM_NORM.get(t, t)


def teams_match(t1_fw, t2_fw, t1_want, t2_want):
    """True if (t1_fw, t2_fw) matches (t1_want, t2_want) in either order."""
    a, b = norm(t1_fw), norm(t2_fw)
    c, d = norm(t1_want), norm(t2_want)
    return (a == c and b == d) or (a == d and b == c)


def load_done_mids():
    if not META_CSV.exists():
        return set()
    df = pd.read_csv(META_CSV, usecols=['fw_mid'])
    return set(df['fw_mid'].dropna().astype(int).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true',
                        help='Write matched pages into fw_raw CSVs')
    parser.add_argument('--delay', type=float, default=1.0)
    args = parser.parse_args()

    done_mids = load_done_mids()

    found_total = 0
    not_found_total = 0

    for (our_mid, year, round_label, t1, t2, date_str, fw_lo, fw_hi) in GAPS:
        target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        print(f"\n{'='*70}")
        print(f"Searching: our_mid={our_mid} | {year} {round_label} | {t1} vs {t2} | {date_str}")
        print(f"  Probing fw_mid range: {fw_lo+1} .. {fw_hi-1}  ({fw_hi - fw_lo - 1} candidates)")

        found_fw_mid = None

        for fw_mid in range(fw_lo + 1, fw_hi):
            if fw_mid in done_mids:
                # Already in meta — check if it matches our target
                # (shouldn't happen since we filtered unmatched, but be safe)
                continue

            url = f"{FW_BASE}?mid={fw_mid}"
            try:
                resp = fetch(url)
            except Exception as e:
                print(f"  fw={fw_mid}: request error: {e}")
                time.sleep(args.delay)
                continue

            if resp.status_code == 404:
                print(f"  fw={fw_mid}: 404")
                time.sleep(args.delay)
                continue

            soup = soup_from(resp)
            if is_not_found(soup):
                print(f"  fw={fw_mid}: not found page")
                time.sleep(args.delay)
                continue

            title = soup.title.text.strip() if soup.title else ""
            fw_date = parse_date(title)
            fw_t1, fw_t2 = parse_teams_from_title(title)

            # Date check: within ±1 day (some FW dates off by 1)
            date_ok = fw_date and abs((fw_date - target_date).days) <= 1
            teams_ok = fw_t1 and teams_match(fw_t1, fw_t2, t1, t2)

            print(f"  fw={fw_mid}: {fw_t1} vs {fw_t2} | {fw_date} | date_ok={date_ok} teams_ok={teams_ok}")

            if date_ok and teams_ok:
                found_fw_mid = fw_mid
                print(f"  *** MATCH FOUND: fw_mid={fw_mid} ***")

                if args.write:
                    result = None
                    for attempt in range(3):
                        try:
                            result = scrape_match(fw_mid)
                            break
                        except Exception as e:
                            print(f"  scrape_match attempt {attempt+1} failed: {e} — retrying...")
                            time.sleep(5)
                    if result:
                        meta_row, player_rows = result
                        meta_first = not META_CSV.exists()
                        write_meta_row(meta_row, meta_first)
                        print(f"  Wrote meta row for fw_mid={fw_mid}")
                        if player_rows:
                            pl_first = not PLAYERS_CSV.exists()
                            write_player_rows(player_rows, pl_first)
                            print(f"  Wrote {len(player_rows)} player rows for fw_mid={fw_mid}")
                    else:
                        print(f"  scrape_match returned None for fw_mid={fw_mid} — skipping write")

                break

            time.sleep(args.delay)

        if found_fw_mid:
            found_total += 1
        else:
            not_found_total += 1
            print(f"  *** NOT FOUND in range {fw_lo+1}..{fw_hi-1} ***")

    print(f"\n{'='*70}")
    print(f"Summary: {found_total} found, {not_found_total} not found")
    if not args.write and found_total:
        print("Re-run with --write to append matched pages to fw_raw CSVs.")


if __name__ == "__main__":
    main()
