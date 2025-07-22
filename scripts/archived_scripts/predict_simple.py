#!/usr/bin/env python3
"""
Simple AFL Prediction Script
Uses the simple prediction pipeline for easy match predictions.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from pipelines.simple_prediction_pipeline import SimplePredictionPipeline
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
from config.settings import Settings


def predict_matches(matches=None, round_name="Round 19", save_results=True):
    """
    Simple match prediction function.
    
    Args:
        matches: List of (home_team, away_team, venue) tuples
        round_name: Name for the round
        save_results: Whether to save results to CSV
    
    Returns:
        DataFrame with predictions
    """
    
    # Use default fixture if no matches provided
    if matches is None:
        matches = [
            ("Essendon", "Greater Western Sydney", "Docklands"),
            ("Brisbane Lions", "Western Bulldogs", "Gabba"),
            ("Hawthorn", "Port Adelaide", "Bellerive Oval"),
            ("Sydney", "North Melbourne", "S.C.G."),
            ("Carlton", "Melbourne", "M.C.G."),
            ("West Coast", "Richmond", "Perth Stadium"),
            ("Geelong", "St Kilda", "Kardinia Park"),
            ("Collingwood", "Fremantle", "M.C.G."),
            ("Adelaide", "Gold Coast", "Adelaide Oval")
        ]
    
    print(f"🏈 Predicting {len(matches)} matches for {round_name}")
    print("-" * 50)
    
    # Show fixture
    for i, (home, away, venue) in enumerate(matches, 1):
        print(f"{i:2d}. {home} vs {away} @ {venue}")
    print()
    
    # Initialize pipeline and predict
    try:
        pipeline = SimplePredictionPipeline()
        predictions = pipeline.predict_matches(matches)
        
        # Format and show results
        summary = pipeline.format_predictions(predictions, round_name)
        print(summary)
        
        # Save if requested
        if save_results:
            filename = f"{round_name.lower().replace(' ', '_')}_predictions.csv"
            pipeline.save_predictions(predictions, filename)
        
        return predictions
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return None


def generate_features_only():
    """Generate prediction features (xdf) without predictions."""
    print("🔧 Generating prediction features (xdf)...")
    
    # Default fixture for feature generation
    matches = [
        ("Essendon", "Greater Western Sydney", "Docklands"),
        ("Brisbane Lions", "Western Bulldogs", "Gabba"),
        ("Hawthorn", "Port Adelaide", "Bellerive Oval"),
        ("Sydney", "North Melbourne", "S.C.G."),
        ("Carlton", "Melbourne", "M.C.G."),
        ("West Coast", "Richmond", "Perth Stadium"),
        ("Geelong", "St Kilda", "Kardinia Park"),
        ("Collingwood", "Fremantle", "M.C.G."),
        ("Adelaide", "Gold Coast", "Adelaide Oval")
    ]
    
    # Initialize feature engineer
    feature_engineer = TeamFeatureEngineer()
    
    # Generate features
    features_df = feature_engineer.engineer_prediction_features(
        target_round=1001,
        suggested_matches=matches,
        save=False
    )
    
    # Save features
    settings = Settings()
    output_path = settings.PROCESSED_VERSION_DIR / "xdf_prediction.csv"
    features_df.to_csv(output_path, index=False)
    
    print(f"✅ Features saved to: {output_path}")
    print(f"📊 Generated {len(features_df)} rows with {len(features_df.columns)} columns")
    
    return features_df


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Simple AFL Match Prediction Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/predict_simple.py                    # Predict default fixture
  python scripts/predict_simple.py --features-only    # Generate features only
  python scripts/predict_simple.py --round "Round 20" # Predict with custom round name
        """
    )
    
    parser.add_argument('--features-only', action='store_true',
                        help='Generate features only (no predictions)')
    parser.add_argument('--round', type=str, default="Round 19",
                        help='Round name for predictions')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to CSV')
    
    args = parser.parse_args()
    
    if args.features_only:
        generate_features_only()
    else:
        predict_matches(
            round_name=args.round,
            save_results=not args.no_save
        )


if __name__ == "__main__":
    main()