"""Fill in results for a completed 2026 round in season_2026.json.

Usage:
    python3 scripts/update_season_results.py --round "Opening Round"

Prerequisites:
    Run `make scrape && make process` first to ensure mdf_processed.parquet
    contains the latest results for the completed round.
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
from config import Settings
from scripts.generate_web_data import WebDataGenerator


def recalculate_season_summary(rounds: list) -> dict:
    rounds_with_results = [
        r for r in rounds
        if any(m['result'] is not None for m in r['matches'])
    ]
    total = sum(
        sum(1 for m in r['matches'] if m['result'] is not None)
        for r in rounds_with_results
    )
    correct = sum(
        sum(1 for m in r['matches'] if m['result'] is not None and m['result'].get('correct'))
        for r in rounds_with_results
    )
    high_conf = [
        m for r in rounds_with_results
        for m in r['matches']
        if m['result'] is not None and m['prediction']['confidence'] == 'high'
    ]
    high_conf_correct = sum(1 for m in high_conf if m['result'].get('correct'))

    return {
        'rounds_completed': len(rounds_with_results),
        'rounds_predicted': len(rounds),
        'total_matches_with_results': total,
        'correct_predictions': correct,
        'accuracy': round(100 * correct / total, 1) if total > 0 else None,
        'high_confidence_accuracy': round(100 * high_conf_correct / len(high_conf), 1) if high_conf else None,
    }


def fill_round(round_entry: dict, mdf_by_mid: dict, generator) -> tuple[int, int]:
    """Fill results for a single round entry. Returns (filled, skipped)."""
    filled = 0
    skipped = 0
    round_name = round_entry['round_name']

    for match in round_entry['matches']:
        if match['result'] is not None:
            continue  # already filled

        mid = match['mid']
        row = mdf_by_mid.get(mid)

        if row is None:
            skipped += 1
            continue

        winning_team = generator.get_winning_team(row)
        if winning_team is None:
            skipped += 1
            continue

        home_score = generator.calculate_score_string(row['team_1_final_goals'], row['team_1_final_behinds'])
        away_score = generator.calculate_score_string(row['team_2_final_goals'], row['team_2_final_behinds'])
        margin = generator.get_margin(row)
        correct = match['prediction']['predicted_winner'] == winning_team

        match['result'] = {
            'home_score': home_score,
            'away_score': away_score,
            'winning_team': winning_team,
            'margin': margin,
            'correct': correct,
        }
        filled += 1
        status = '✓' if correct else '✗'
        print(f"  {status} {match['home_team']} vs {match['away_team']}: {winning_team} won")

    # Update round summary
    matches_with_results = [m for m in round_entry['matches'] if m['result'] is not None]
    correct_count = sum(1 for m in matches_with_results if m['result']['correct'])
    round_entry['summary'] = {
        'total_matches': len(round_entry['matches']),
        'correct': correct_count,
        'accuracy': round(100 * correct_count / len(matches_with_results), 1) if matches_with_results else None,
    }
    if filled:
        print(f"  → {round_name}: {correct_count}/{len(matches_with_results)} correct ({round_entry['summary']['accuracy']}%)")

    return filled, skipped


def main():
    parser = argparse.ArgumentParser(description='Fill results into season_2026.json for completed rounds')
    parser.add_argument('--round', help='Round name e.g. "Opening Round" or "Round 1"')
    parser.add_argument('--all', action='store_true', help='Update all rounds that have results available')
    args = parser.parse_args()

    if not args.round and not args.all:
        parser.error("Specify --round 'Round Name' or --all")

    settings = Settings()
    season_path = Path(__file__).parent.parent / 'web' / 'public' / 'season_2026.json'

    if not season_path.exists():
        print("❌ season_2026.json not found. Run `make predict` first.")
        sys.exit(1)

    with open(season_path) as f:
        season = json.load(f)

    mdf_path = settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet'
    if not mdf_path.exists():
        print("❌ mdf_processed.parquet not found. Run `make process` first.")
        sys.exit(1)

    mdf = pd.read_parquet(mdf_path)
    mdf_2026 = mdf[mdf['year'] == 2026]
    mdf_by_mid = {int(row['mid']): row for _, row in mdf_2026.iterrows()}

    generator = WebDataGenerator()

    if args.all:
        rounds_to_process = season['rounds']
    else:
        round_entry = next((r for r in season['rounds'] if r['round_name'] == args.round), None)
        if round_entry is None:
            print(f"❌ Round '{args.round}' not found in season_2026.json.")
            print(f"   Run `make predict ROUND='{args.round}'` first.")
            sys.exit(1)
        rounds_to_process = [round_entry]

    total_filled = 0
    total_skipped = 0

    for round_entry in rounds_to_process:
        print(f"\n--- {round_entry['round_name']} ---")
        filled, skipped = fill_round(round_entry, mdf_by_mid, generator)
        total_filled += filled
        total_skipped += skipped
        if filled == 0 and skipped == 0:
            print(f"  ℹ️  Already up to date")

    if total_filled == 0 and not args.all:
        print(f"\n⚠️  No new results found. Check that `make process` has been run.")
        sys.exit(1)

    season['season_summary'] = recalculate_season_summary(season['rounds'])
    season['generated_at'] = datetime.now(timezone.utc).isoformat()

    with open(season_path, 'w') as f:
        json.dump(season, f, indent=2)

    print(f"\n✅ season_2026.json updated ({total_filled} results filled, {total_skipped} skipped)")


if __name__ == '__main__':
    main()
