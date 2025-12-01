#!/usr/bin/env python3
"""
Predict next round of AFL matches using fixtures from data/raw/next_round.py

Usage:
    python3 scripts/predict_next_round.py
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
from config.settings import Settings

# Import the next round fixtures
import importlib.util
spec = importlib.util.spec_from_file_location("next_round", project_root / "data" / "raw" / "next_round.py")
fixtures_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures_module)

next_round = fixtures_module.next_round


def convert_fixtures_to_matches(fixture_data):
    """
    Convert fixture dictionary to list of (home_team, away_team, venue) tuples.

    Args:
        fixture_data: Dictionary with 'matches' key containing list of match dicts

    Returns:
        List of (home_team, away_team, venue) tuples
    """
    matches = []
    for match in fixture_data['matches']:
        home_team = match['home_team']
        away_team = match['away_team']
        venue = match['venue']
        matches.append((home_team, away_team, venue))

    return matches


def predict_round(fixture_data, save_results=True):
    """
    Predict matches for the next round using fixture data.

    Args:
        fixture_data: Dictionary containing round information and matches
        save_results: Whether to save predictions to file
    """
    # Extract round details
    round_num = fixture_data['round_num']
    year = fixture_data['year']
    round_name = fixture_data.get('round_name', f'Round {round_num}')

    # Convert fixtures to match tuples
    matches = convert_fixtures_to_matches(fixture_data)

    print(f"\n{'='*80}")
    print(f"🏈 AFL {year} - {round_name}")
    print(f"{'='*80}")
    print(f"Round Number: {round_num}")
    print(f"Number of Matches: {len(matches)}")
    print(f"\nFixture:")

    for i, match in enumerate(fixture_data['matches'], 1):
        print(f"  {i:2d}. {match['day']} {match['date']}: "
              f"{match['home_team']} vs {match['away_team']} @ {match['venue']}")

    print(f"\n{'='*80}")
    print(f"Generating Predictions...")
    print(f"{'='*80}\n")

    # Initialize pipeline
    pipeline = SimplePredictionPipeline()

    # Get the latest round from historical data
    import pandas as pd
    settings = Settings()

    # Use the processed player data to get the latest available round
    pldf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
    max_available_round = int(pldf['rid'].max())

    # For future predictions, use a high round number (9000 + round_num)
    # The feature engineering system will use the latest available round's data
    # but maintain the target round ID for predictions
    target_round = 9000 + round_num

    print(f"📅 Latest round in historical data: {max_available_round}")
    print(f"📅 Predicting {year} {round_name} (round {target_round})")
    print(f"   Using player stats from the most recent season\n")

    # Generate predictions
    result = pipeline.predict_matches(
        matches=matches,
        target_round=target_round,
        save_report=save_results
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
        # Save predictions CSV
        filename = f"{year}_{round_name.lower().replace(' ', '_')}_predictions.csv"
        pipeline.save_predictions(predictions, filename)

        # Save detailed report
        report_filename = f"{year}_{round_name.lower().replace(' ', '_')}_report"
        report_path = pipeline.save_report_to_file(report, report_filename)

        print(f"\n✅ Results saved:")
        print(f"   - Predictions: {filename}")
        print(f"   - Report: {report_path}")

    return predictions


def main():
    """Main entry point with command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict next round of AFL matches using fixture data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/predict_next_round.py              # Predict and save results
  python scripts/predict_next_round.py --no-save    # Display only, don't save
        """
    )

    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to files')

    args = parser.parse_args()

    # Predict the round
    save_results = not args.no_save

    try:
        predict_round(next_round, save_results)
    except Exception as e:
        print(f"\n❌ Error predicting next round: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"✅ Prediction complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
