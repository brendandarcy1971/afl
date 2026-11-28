#!/usr/bin/env python3
"""
Predict next round of AFL matches using the active fixture source.

Usage:
    python3 scripts/predict_next_round.py --round "Opening Round"
    python3 scripts/predict_next_round.py --round "Round 1"
"""

import sys
import json
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
from config.settings import Settings
from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year


FIXTURE_PATH = resolve_fixture_path()
CURRENT_YEAR = resolve_fixture_year()


def load_round_from_fixture(round_name: str) -> dict:
    """
    Load matches for a given RoundName from the active fixture source.

    Returns a dict with keys: round_name, rid, matches (list of match dicts).
    """
    with open(FIXTURE_PATH) as f:
        all_matches = json.load(f)

    round_matches = [m for m in all_matches if m['RoundName'] == round_name]
    if not round_matches:
        available = sorted({m['RoundName'] for m in all_matches})
        raise ValueError(
            f"Round '{round_name}' not found in fixture. "
            f"Available rounds: {', '.join(available)}"
        )

    # All matches in a round share the same rid
    rid = round_matches[0]['rid']
    return {'round_name': round_name, 'rid': rid, 'matches': round_matches}


def predict_round(fixture_data, save_results=True):
    """
    Predict matches for a round using fixture data loaded from the active fixture source.

    Args:
        fixture_data: Dict with round_name, rid, matches
        save_results: Whether to save predictions to file
    """
    round_name = fixture_data['round_name']
    rid = fixture_data['rid']
    matches_raw = fixture_data['matches']

    matches = [(m['HomeTeam'], m['AwayTeam'], m['Location']) for m in matches_raw]

    print(f"\n{'='*80}")
    print(f"🏈 AFL {CURRENT_YEAR} - {round_name}")
    print(f"{'='*80}")
    print(f"RID: {rid}")
    print(f"Number of Matches: {len(matches)}")
    print(f"\nFixture:")

    for i, m in enumerate(matches_raw, 1):
        print(f"  {i:2d}. {m['DateUtc']}: {m['HomeTeam']} vs {m['AwayTeam']} @ {m['Location']}")

    print(f"\n{'='*80}")
    print(f"Generating Predictions...")
    print(f"{'='*80}\n")

    # Initialize pipeline
    pipeline = SimplePredictionPipeline()

    import pandas as pd
    settings = Settings()
    pldf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
    max_available_round = int(pldf['rid'].max())

    # Use the real rid from the fixture — it's already beyond historical data
    # so future prediction mode triggers correctly in feature engineering
    target_round = rid

    print(f"📅 Latest round in historical data: {max_available_round}")
    print(f"📅 Predicting {round_name} (rid={target_round})")
    print(f"   Using player stats from the most recent season\n")

    # Generate predictions
    result = pipeline.predict_matches(
        matches=matches,
        target_round=target_round,
        save_report=save_results,
        round_name=round_name
    )

    predictions = result['predictions']
    features = result['features']

    # Format and display predictions
    summary = pipeline.format_predictions(predictions, round_name)
    print(summary)

    # Generate detailed report
    report = pipeline.generate_prediction_report(
        predictions,
        features,
        round_name,
        target_round,
        match_details=None
    )

    # Save if requested
    if save_results:
        slug = round_name.lower().replace(' ', '_')
        filename = f"{CURRENT_YEAR}_{slug}_predictions.csv"
        pipeline.save_predictions(predictions, filename)

        report_path = pipeline.save_report_to_file(report, f"{CURRENT_YEAR}_{slug}_report")

        print(f"\n✅ Results saved:")
        print(f"   - Predictions: {filename}")
        print(f"   - Report: {report_path}")

    return predictions


def main():
    """Main entry point with command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict an AFL round from the active fixture source",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/predict_next_round.py --round "Opening Round"
  python scripts/predict_next_round.py --round "Round 1"
  python scripts/predict_next_round.py --round "Round 1" --no-save
        """
    )

    parser.add_argument('--round', required=True,
                        help='RoundName to predict, e.g. "Opening Round" or "Round 1"')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to files')

    args = parser.parse_args()
    save_results = not args.no_save

    try:
        fixture_data = load_round_from_fixture(args.round)
        predict_round(fixture_data, save_results)
    except Exception as e:
        print(f"\n❌ Error predicting round: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"✅ Prediction complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
