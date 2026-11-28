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
from scripts.fixture_paths import resolve_fixture_year, resolve_public_data_path
from scripts.generate_web_data import WebDataGenerator

CURRENT_YEAR = resolve_fixture_year()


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
        if m['result'] is not None and m.get('prediction') and m['prediction']['confidence'] == 'high'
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


def freeze_next_round(season_path: Path) -> None:
    """Freeze current next_round.json and phase_next_round.json predictions into their
    respective season files before they get overwritten by the next make predict run.
    Skips silently if the round is already frozen.
    """
    web_dir = season_path.parent
    _freeze_logistic(season_path, web_dir / 'next_round.json')
    _freeze_phase(web_dir / f'phase_season_{CURRENT_YEAR}.json', web_dir / 'phase_next_round.json')


def _freeze_logistic(season_path: Path, next_round_path: Path) -> None:
    if not next_round_path.exists():
        return
    with open(next_round_path) as f:
        nr = json.load(f)
    round_name = nr.get('round_name')
    if not round_name:
        return
    with open(season_path) as f:
        season = json.load(f)
    if round_name in {r['round_name'] for r in season['rounds']}:
        return
    matches = [
        {
            'mid': m['mid'],
            'home_team': m['home_team'],
            'away_team': m['away_team'],
            'venue': m['venue'],
            'prediction': m.get('prediction'),
            'result': None,
        }
        for m in nr.get('matches', [])
    ]
    season['rounds'].append({
        'rid': nr['rid'],
        'round_name': round_name,
        'year': nr.get('year', CURRENT_YEAR),
        'predicted_at': nr.get('predicted_at'),
        'matches': matches,
        'summary': {'total_matches': len(matches), 'correct': None, 'accuracy': None},
    })
    tmp = season_path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(season, f, indent=2)
    tmp.replace(season_path)
    print(f"✅ Froze {round_name} logistic predictions into {season_path.name}")


def _freeze_phase(phase_season_path: Path, phase_next_round_path: Path) -> None:
    if not phase_next_round_path.exists():
        return
    with open(phase_next_round_path) as f:
        nr = json.load(f)
    round_name = nr.get('round_name')
    if not round_name:
        return
    if phase_season_path.exists():
        with open(phase_season_path) as f:
            phase_season = json.load(f)
    else:
        phase_season = {'season': CURRENT_YEAR, 'rounds': []}

    rounds = phase_season.setdefault('rounds', [])
    existing = next((r for r in rounds if r['round_name'] == round_name), None)

    # Skip only if this round already has results filled in — that means it's been
    # played and the live predictions are already frozen. A round with no results
    # is either a future retrodict or an unfrozen played round; replace it.
    if existing is not None:
        has_results = any(m.get('result') is not None for m in existing.get('matches', []))
        if has_results:
            return
        rounds.remove(existing)

    new_entry = {
        'rid': nr['rid'],
        'round_name': round_name,
        'year': nr.get('year', CURRENT_YEAR),
        'generated_at': nr.get('generated_at'),
        'model': nr.get('model', 'phase_nn'),
        'matches': [{**m, 'result': None} for m in nr.get('matches', [])],
        'summary': nr.get('summary', {}),
    }
    # Insert in rid order
    insert_at = next((i for i, r in enumerate(rounds) if r['rid'] > new_entry['rid']), len(rounds))
    rounds.insert(insert_at, new_entry)

    tmp = phase_season_path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(phase_season, f, indent=2)
    tmp.replace(phase_season_path)
    print(f"✅ Froze {round_name} Phase NN predictions into {phase_season_path.name}")


def fill_phase_round(round_entry: dict, mdf_by_mid: dict, generator) -> tuple[int, int]:
    """Fill results into a phase_season_2026.json round entry. Returns (filled, skipped)."""
    filled = 0
    skipped = 0
    round_name = round_entry['round_name']

    for match in round_entry['matches']:
        if match.get('result') is not None:
            continue

        mid = match['mid']
        row = mdf_by_mid.get(mid)
        if row is None:
            skipped += 1
            continue

        winning_team = generator.get_winning_team(row)
        if winning_team is None:
            skipped += 1
            continue

        predicted_winner = match.get('prediction', {}).get('predicted_winner')
        home_score = generator.calculate_score_string(row['team_1_final_goals'], row['team_1_final_behinds'])
        away_score = generator.calculate_score_string(row['team_2_final_goals'], row['team_2_final_behinds'])
        margin = generator.get_margin(row)
        correct = predicted_winner == winning_team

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

    matches_with_results = [m for m in round_entry['matches'] if m.get('result') is not None]
    correct_count = sum(1 for m in matches_with_results if m['result']['correct'])
    round_entry['summary'] = round_entry.get('summary', {})
    round_entry['summary']['correct'] = correct_count
    round_entry['summary']['accuracy'] = round(100 * correct_count / len(matches_with_results), 1) if matches_with_results else None
    if filled:
        print(f"  → {round_name}: {correct_count}/{len(matches_with_results)} correct ({round_entry['summary']['accuracy']}%)")

    return filled, skipped


def main():
    parser = argparse.ArgumentParser(description='Fill results into the active season JSON for completed rounds')
    parser.add_argument('--round', help='Round name e.g. "Opening Round" or "Round 1"')
    parser.add_argument('--all', action='store_true', help='Update all rounds that have results available')
    args = parser.parse_args()

    if not args.round and not args.all:
        parser.error("Specify --round 'Round Name' or --all")

    settings = Settings()
    web_dir = Path(__file__).parent.parent / 'web' / 'public'
    season_path = web_dir / f'season_{CURRENT_YEAR}.json'
    phase_season_path = web_dir / f'phase_season_{CURRENT_YEAR}.json'

    if not season_path.exists():
        print(f"❌ {season_path.name} not found. Run `make predict` first.")
        sys.exit(1)

    # Freeze current next_round.json predictions before anything else, so they
    # are never lost if make predict for the next round runs first.
    freeze_next_round(season_path)

    with open(season_path) as f:
        season = json.load(f)

    mdf_path = settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet'
    if not mdf_path.exists():
        print("❌ mdf_processed.parquet not found. Run `make process` first.")
        sys.exit(1)

    mdf = pd.read_parquet(mdf_path)
    mdf_active = mdf[mdf['year'] == CURRENT_YEAR]
    mdf_by_mid = {int(row['mid']): row for _, row in mdf_active.iterrows()}

    generator = WebDataGenerator()

    if args.all:
        rounds_to_process = season['rounds']
    else:
        round_entry = next((r for r in season['rounds'] if r['round_name'] == args.round), None)
        if round_entry is None:
            print(f"❌ Round '{args.round}' not found in {season_path.name}.")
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

    print(f"\n✅ {season_path.name} updated ({total_filled} results filled, {total_skipped} skipped)")

    # Fill phase results for rounds that have phase predictions
    if not phase_season_path.exists():
        return

    with open(phase_season_path) as f:
        phase_season = json.load(f)

    round_names_to_process = {r['round_name'] for r in rounds_to_process}
    phase_rounds_to_process = [
        r for r in phase_season['rounds']
        if r['round_name'] in round_names_to_process
    ]

    phase_filled = 0
    if phase_rounds_to_process:
        print(f"\n--- Phase NN results ---")
        for round_entry in phase_rounds_to_process:
            filled, _ = fill_phase_round(round_entry, mdf_by_mid, generator)
            phase_filled += filled
        if phase_filled:
            tmp = phase_season_path.with_suffix('.tmp')
            with open(tmp, 'w') as f:
                json.dump(phase_season, f, indent=2)
            tmp.replace(phase_season_path)
            print(f"✅ {phase_season_path.name} updated ({phase_filled} results filled)")


if __name__ == '__main__':
    main()
