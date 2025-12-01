#!/usr/bin/env python3
"""
Flexible AFL Match Finder - Find matches by various criteria.
Returns RID, MID, dates, teams, and venues.
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config import Settings


def load_matches():
    """Load match data."""
    settings = Settings()
    mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")
    # Convert date to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(mdf['date']):
        mdf['date'] = pd.to_datetime(mdf['date'])
    return mdf


def print_matches(matches, title="Matches Found"):
    """Print matches in a nice format."""
    if matches.empty:
        print("No matches found.")
        return

    print(f"\n{'='*80}")
    print(f"{title} ({len(matches)} match{'es' if len(matches) > 1 else ''})")
    print(f"{'='*80}\n")

    for idx, row in matches.iterrows():
        # Handle NaN values for RID (finals rounds may not have RIDs yet)
        rid_str = f"{int(row['rid']):<8}" if pd.notna(row['rid']) else "N/A     "
        print(f"RID: {rid_str} MID: {int(row['mid']):<8} Round: {row['round_num']:<4} Year: {int(row['year'])}")
        print(f"Date: {row['date'].strftime('%Y-%m-%d %H:%M') if pd.notna(row['date']) else 'N/A'}")
        print(f"Teams: {row['team_1_team_name']} vs {row['team_2_team_name']}")
        print(f"Venue: {row['venue']}")
        print(f"{'-'*80}\n")


def find_by_team(mdf, team, year=None):
    """Find all matches for a team (optionally in a specific year)."""
    # Filter by team (home or away)
    matches = mdf[
        (mdf['team_1_team_name'].str.contains(team, case=False, na=False)) |
        (mdf['team_2_team_name'].str.contains(team, case=False, na=False))
    ]

    if year:
        matches = matches[matches['year'] == year]

    return matches.sort_values('date')


def find_by_month(mdf, year, month):
    """Find all matches in a specific month."""
    matches = mdf[
        (mdf['year'] == year) &
        (mdf['date'].dt.month == month)
    ]
    return matches.sort_values('date')


def find_by_date_range(mdf, start_date, end_date):
    """Find matches between two dates."""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    matches = mdf[(mdf['date'] >= start) & (mdf['date'] <= end)]
    return matches.sort_values('date')


def find_by_teams(mdf, team1, team2, year=None):
    """Find matches between two specific teams."""
    matches = mdf[
        (
            ((mdf['team_1_team_name'].str.contains(team1, case=False, na=False)) &
             (mdf['team_2_team_name'].str.contains(team2, case=False, na=False))) |
            ((mdf['team_1_team_name'].str.contains(team2, case=False, na=False)) &
             (mdf['team_2_team_name'].str.contains(team1, case=False, na=False)))
        )
    ]

    if year:
        matches = matches[matches['year'] == year]

    return matches.sort_values('date')


def find_by_round(mdf, year, round_num):
    """Find all matches in a specific round."""
    matches = mdf[(mdf['year'] == year) & (mdf['round_num'] == round_num)]
    return matches.sort_values('mid')


def find_by_venue(mdf, venue, year=None):
    """Find all matches at a specific venue."""
    matches = mdf[mdf['venue'].str.contains(venue, case=False, na=False)]

    if year:
        matches = matches[matches['year'] == year]

    return matches.sort_values('date')


def export_to_csv(matches, filename):
    """Export matches to CSV."""
    output_cols = ['rid', 'mid', 'year', 'round_num', 'date',
                   'team_1_team_name', 'team_2_team_name', 'venue']
    matches[output_cols].to_csv(filename, index=False)
    print(f"\n✅ Exported {len(matches)} matches to {filename}")


def main():
    parser = argparse.ArgumentParser(
        description="Flexible AFL Match Finder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find all Geelong matches in 2025
  python3 scripts/find_match.py --team Geelong --year 2025

  # Find matches in September 2025
  python3 scripts/find_match.py --month 9 --year 2025

  # Find matches between two teams
  python3 scripts/find_match.py --teams Geelong "Brisbane Lions" --year 2025

  # Find matches in a date range
  python3 scripts/find_match.py --start-date 2025-08-01 --end-date 2025-09-30

  # Find all matches in Round 20, 2025
  python3 scripts/find_match.py --round 20 --year 2025

  # Find all MCG matches in 2025
  python3 scripts/find_match.py --venue MCG --year 2025

  # Find Grand Final
  python3 scripts/find_match.py --round 30 --year 2025

  # Export to CSV
  python3 scripts/find_match.py --team Carlton --year 2025 --export carlton_2025.csv

  # Find all Richmond home games in August 2024
  python3 scripts/find_match.py --team Richmond --month 8 --year 2024
        """
    )

    # Search criteria
    parser.add_argument('--team', help='Find matches for this team')
    parser.add_argument('--teams', nargs=2, help='Find matches between two teams')
    parser.add_argument('--year', type=int, help='Filter by year')
    parser.add_argument('--month', type=int, help='Filter by month (1-12)')
    parser.add_argument('--round', type=int, help='Find matches in specific round')
    parser.add_argument('--venue', help='Find matches at specific venue')
    parser.add_argument('--start-date', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', help='End date (YYYY-MM-DD)')

    # Output options
    parser.add_argument('--export', help='Export results to CSV file')
    parser.add_argument('--limit', type=int, help='Limit number of results')

    args = parser.parse_args()

    # Load data
    mdf = load_matches()
    matches = mdf.copy()
    title_parts = []

    # Apply filters sequentially (allowing combinations)
    if args.round and args.year:
        matches = find_by_round(matches, args.year, args.round)
        title_parts.append(f"{args.year} Round {args.round}")

    elif args.month and args.year:
        matches = find_by_month(matches, args.year, args.month)
        month_name = datetime(2000, args.month, 1).strftime('%B')
        title_parts.append(f"{month_name} {args.year}")

    elif args.start_date and args.end_date:
        matches = find_by_date_range(matches, args.start_date, args.end_date)
        title_parts.append(f"{args.start_date} to {args.end_date}")

    elif args.year:
        # Year only filter
        matches = matches[matches['year'] == args.year]
        title_parts.append(f"{args.year}")

    # Apply team filter (can combine with above)
    if args.teams:
        team1, team2 = args.teams[0], args.teams[1]
        matches = matches[
            (
                ((matches['team_1_team_name'].str.contains(team1, case=False, na=False)) &
                 (matches['team_2_team_name'].str.contains(team2, case=False, na=False))) |
                ((matches['team_1_team_name'].str.contains(team2, case=False, na=False)) &
                 (matches['team_2_team_name'].str.contains(team1, case=False, na=False)))
            )
        ]
        title_parts.append(f"{team1} vs {team2}")

    elif args.team:
        matches = matches[
            (matches['team_1_team_name'].str.contains(args.team, case=False, na=False)) |
            (matches['team_2_team_name'].str.contains(args.team, case=False, na=False))
        ]
        title_parts.append(f"{args.team}")

    # Apply venue filter (can combine with above)
    if args.venue:
        matches = matches[matches['venue'].str.contains(args.venue, case=False, na=False)]
        title_parts.append(f"at {args.venue}")

    # Check if any filters were applied
    if not title_parts:
        parser.print_help()
        return

    # Sort by date
    matches = matches.sort_values('date')

    # Build title
    title = " - ".join(title_parts) + " Matches"

    # Apply limit if specified
    if args.limit and matches is not None:
        matches = matches.head(args.limit)

    # Output results
    if matches is not None:
        print_matches(matches, title)

        # Export if requested
        if args.export:
            export_to_csv(matches, args.export)

        # Summary
        if not matches.empty:
            print(f"📊 Summary:")
            print(f"   Total matches: {len(matches)}")
            # Filter out NaN RIDs for summary
            valid_rids = matches['rid'].dropna().unique().tolist()
            if valid_rids:
                print(f"   RIDs: {[int(rid) for rid in valid_rids]}")
            if matches['rid'].isna().any():
                print(f"   Matches without RID: {matches['rid'].isna().sum()} (likely finals)")
            print(f"   Years: {sorted(matches['year'].unique().tolist())}")


if __name__ == "__main__":
    main()
