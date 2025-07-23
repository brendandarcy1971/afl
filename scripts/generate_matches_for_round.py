#!/usr/bin/env python3
"""
Generate suggested_matches format for a given round ID.

This script reads match data for a specific round and outputs the matches
in the format used by the prediction scripts, along with match IDs.

Examples:
    # Generate Python code format
    python3 scripts/generate_matches_for_round.py 2370
    
    # Generate JSON format
    python3 scripts/generate_matches_for_round.py 2370 --format json
    
    # Generate CSV format  
    python3 scripts/generate_matches_for_round.py 2370 --format csv
"""

import sys
import argparse
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import Settings


def load_match_data():
    """Load processed match data."""
    settings = Settings()
    mdf_path = settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet"
    
    if not mdf_path.exists():
        raise FileNotFoundError(f"Match data not found at {mdf_path}")
    
    return pd.read_parquet(mdf_path)


def get_matches_for_round(rid: int):
    """Get all matches for a specific round ID."""
    print(f"Loading match data for round {rid}...")
    mdf = load_match_data()
    
    # Filter matches for the specified round
    round_matches = mdf[mdf['rid'] == rid].copy()
    
    if round_matches.empty:
        print(f"No matches found for round {rid}")
        return []
    
    print(f"Found {len(round_matches)} matches for round {rid}")
    
    # Sort by mid to ensure consistent ordering
    round_matches = round_matches.sort_values('mid')
    
    suggested_matches = []
    match_details = []
    
    for _, match in round_matches.iterrows():
        # Extract match details (team_1 is home, team_2 is away)
        home_team = match['team_1_team_name']
        away_team = match['team_2_team_name'] 
        venue = match['venue']
        mid = match['mid']
        
        # Create suggested_matches format
        suggested_match = (home_team, away_team, venue)
        suggested_matches.append(suggested_match)
        
        # Store additional details
        match_details.append({
            'mid': mid,
            'home_team': home_team,
            'away_team': away_team,
            'venue': venue,
            'rid': rid
        })
    
    return suggested_matches, match_details


def format_suggested_matches_code(suggested_matches, match_details):
    """Format the suggested_matches as Python code."""
    print(f"\n# Suggested matches for round {match_details[0]['rid']} ({len(suggested_matches)} matches)")
    print("suggested_matches = [")
    
    for match, details in zip(suggested_matches, match_details):
        home, away, venue = match
        mid = details['mid']
        print(f"    (\"{home}\", \"{away}\", \"{venue}\"),  # mid: {mid}")
    
    print("]")
    
    print(f"\n# Match details with MIDs:")
    print("match_details = [")
    for details in match_details:
        print(f"    {details},")
    print("]")


def main():
    parser = argparse.ArgumentParser(description="Generate suggested_matches for a round")
    parser.add_argument("rid", type=int, help="Round ID to generate matches for")
    parser.add_argument("--format", choices=["code", "json", "csv"], default="code", 
                       help="Output format (default: code)")
    
    args = parser.parse_args()
    
    try:
        suggested_matches, match_details = get_matches_for_round(args.rid)
        
        if not suggested_matches:
            return
        
        if args.format == "code":
            format_suggested_matches_code(suggested_matches, match_details)
        elif args.format == "json":
            import json
            output = {
                'rid': args.rid,
                'suggested_matches': suggested_matches,
                'match_details': match_details
            }
            print(json.dumps(output, indent=2))
        elif args.format == "csv":
            df = pd.DataFrame(match_details)
            print(df.to_csv(index=False))
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()