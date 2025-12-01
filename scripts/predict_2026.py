#!/usr/bin/env python3
"""
Predict 2026 AFL matches using fixtures from data/raw/2026_fixtures.py

Usage:
    python3 scripts/predict_2026.py --round opening  # Predict Opening Round
    python3 scripts/predict_2026.py --round 1        # Predict Round 1
    python3 scripts/predict_2026.py --all            # Predict both rounds
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
from config.settings import Settings

# Import the 2026 fixtures
# Add data/raw to path and import the fixtures module
import importlib.util
spec = importlib.util.spec_from_file_location("fixtures_2026", project_root / "data" / "raw" / "2026_fixtures.py")
fixtures_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures_module)

opening_round_2026 = fixtures_module.opening_round_2026
round_1_2026 = fixtures_module.round_1_2026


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


def predict_round(round_name, fixture_data, save_results=True):
    """
    Predict matches for a specific round using fixture data.

    Args:
        round_name: Name of the round (e.g., "Opening Round 2026")
        fixture_data: Dictionary containing round information and matches
        save_results: Whether to save predictions to file
    """
    # Extract round details
    round_num = fixture_data['round_num']
    year = fixture_data['year']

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
    from config.settings import Settings
    settings = Settings()

    # Use the processed player data to get the latest available round
    pldf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
    max_available_round = int(pldf['rid'].max())

    # For 2026 predictions, use a high round number (9000 + round_num)
    # The feature engineering system will use the latest available round's data
    # but maintain the target round ID for predictions
    target_round = 9000 + round_num

    print(f"📅 Latest round in historical data: {max_available_round}")
    print(f"📅 Predicting 2026 {round_name} (round {target_round})")
    print(f"   Using player stats from the 2025 season\n")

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
        filename = f"2026_{round_name.lower().replace(' ', '_')}_predictions.csv"
        pipeline.save_predictions(predictions, filename)

        # Save detailed report
        report_filename = f"2026_{round_name.lower().replace(' ', '_')}_report"
        report_path = pipeline.save_report_to_file(report, report_filename)

        print(f"\n✅ Results saved:")
        print(f"   - Predictions: {filename}")
        print(f"   - Report: {report_path}")

    return predictions


def main():
    """Main entry point with command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict 2026 AFL matches using fixture data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/predict_2026.py --round opening     # Predict Opening Round only
  python scripts/predict_2026.py --round 1           # Predict Round 1 only
  python scripts/predict_2026.py --all               # Predict both rounds
  python scripts/predict_2026.py --round opening --no-save  # Don't save results
        """
    )

    parser.add_argument('--round', type=str, choices=['opening', '1'],
                        help='Which round to predict (opening or 1)')
    parser.add_argument('--all', action='store_true',
                        help='Predict all available rounds')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to files')

    args = parser.parse_args()

    # Determine which rounds to predict
    if args.all:
        rounds_to_predict = [
            ('Opening Round', opening_round_2026),
            ('Round 1', round_1_2026)
        ]
    elif args.round == 'opening':
        rounds_to_predict = [('Opening Round', opening_round_2026)]
    elif args.round == '1':
        rounds_to_predict = [('Round 1', round_1_2026)]
    else:
        # Default: show help
        parser.print_help()
        print("\n❌ Please specify --round opening, --round 1, or --all")
        sys.exit(1)

    # Predict each round
    save_results = not args.no_save

    for round_name, fixture_data in rounds_to_predict:
        try:
            predict_round(round_name, fixture_data, save_results)
        except Exception as e:
            print(f"\n❌ Error predicting {round_name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*80}")
    print(f"✅ Prediction complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
