#!/usr/bin/env python3
"""
AFL Prediction Script - Simple prediction pipeline with model predictions.

Usage:
python3 scripts/predict.py --mid 6011

"""

import sys
import argparse
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
from config.settings import Settings

def load_match_by_mid(mid: int):
    """Load a single match by MID from match data."""
    try:
        settings = Settings()
        mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")

        # Filter for the specific match
        match_row = mdf[mdf['mid'] == mid]

        if match_row.empty:
            print(f"❌ No match found with MID {mid}")
            return None, None, None

        match = match_row.iloc[0]

        # Extract match details (team_1 is home, team_2 is away)
        home_team = match['team_1_team_name']
        away_team = match['team_2_team_name']
        venue = match['venue']
        rid = match['rid']

        print(f"✅ Found match: {home_team} vs {away_team} @ {venue}")
        print(f"   MID: {mid}, RID: {int(rid) if pd.notna(rid) else 'N/A'}, Round: {match['round_num']}, Year: {match['year']}")

        # Create suggested_matches format (single match)
        suggested_match = [(home_team, away_team, venue)]

        # Store match details
        match_details = [{
            'mid': mid,
            'home_team': home_team,
            'away_team': away_team,
            'venue': venue,
            'rid': int(rid) if pd.notna(rid) else None,
            'round_name': f"Round {match['round_num']}",
            'year': int(match['year']) if pd.notna(match['year']) else None
        }]

        return suggested_match, match_details, int(rid) if pd.notna(rid) else None

    except Exception as e:
        print(f"❌ Error loading match {mid}: {e}")
        return None, None, None

def load_matches_for_round(rid: int):
    """Load matches for a specific round from match data."""
    try:
        settings = Settings()
        mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")

        # Filter matches for the specified round
        round_matches = mdf[mdf['rid'] == rid].copy()

        if round_matches.empty:
            return None, None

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

    except Exception as e:
        print(f"Warning: Could not load matches for round {rid}: {e}")
        return None, None

def generate_prediction_xdf(target_round=None):
    """Generate prediction features and save to CSV."""
    
    # Auto-detect latest round and predict next round (if not specified)
    settings = Settings()
    pldf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
    latest_round = pldf['rid'].max()
    
    if target_round is None:
        target_round = latest_round + 1
        print(f"Latest round in data: {latest_round}")
        print(f"Auto-detected target round: {target_round}")
    else:
        print(f"Latest round in data: {latest_round}")
        print(f"Using specified target round: {target_round}")
    
    # Try to load matches from data for the target round
    suggested_matches, match_details = load_matches_for_round(target_round)
    
    if suggested_matches is None:
        print(f"⚠️  No matches found for round {target_round} in data, using default fixture...")
        # Default AFL Round fixture - July 17-20 (fallback)
        suggested_matches = [
            # Thursday, Jul 17
            ("Essendon", "Greater Western Sydney", "Docklands"),  # Marvel Stadium = Docklands
            
            # Friday, Jul 18  
            ("Brisbane Lions", "Western Bulldogs", "Gabba"),
            
            # Saturday, Jul 19
            ("Hawthorn", "Port Adelaide", "Bellerive Oval"),  # UTAS Stadium = Bellerive Oval
            ("Sydney", "North Melbourne", "S.C.G."),  # SCG
            ("Carlton", "Melbourne", "M.C.G."),  # MCG
            ("West Coast", "Richmond", "Perth Stadium"),  # Optus Stadium = Perth Stadium
            
            # Sunday, Jul 20
            ("Geelong", "St Kilda", "Kardinia Park"),  # GMHBA Stadium = Kardinia Park
            ("Collingwood", "Fremantle", "M.C.G."),  # MCG
            ("Adelaide", "Gold Coast", "Adelaide Oval")
        ]
        match_details = None
    else:
        print(f"✅ Loaded {len(suggested_matches)} matches from data for round {target_round}")
    
    print("Generating prediction xdf from AFL fixture...")
    print(f"Matches to predict: {len(suggested_matches)}")
    
    # Show the matches
    print("\nFixture:")
    for i, (home, away, venue) in enumerate(suggested_matches, 1):
        if match_details and i <= len(match_details):
            mid = match_details[i-1]['mid']
            print(f"{i:2d}. {home} vs {away} @ {venue} (mid: {mid})")
        else:
            print(f"{i:2d}. {home} vs {away} @ {venue}")
    
    # Initialize feature engineer
    feature_engineer = TeamFeatureEngineer()
    
    # Generate prediction features
    prediction_df = feature_engineer.engineer_prediction_features(
        target_round=target_round,
        suggested_matches=suggested_matches,
        save=False  # We'll save manually
    )
    
    # Save to processed directory as CSV
    settings = Settings()
    output_path = settings.PROCESSED_VERSION_DIR / "xdf_prediction.csv"
    
    prediction_df.to_csv(output_path, index=False)
    print(f"\n✅ Prediction xdf saved to: {output_path}")
    
    # Print summary
    print(f"\nPrediction Summary:")
    print(f"- Matches predicted: {len(prediction_df)}")
    print(f"- Target round: {target_round}")
    print(f"- Features generated: {len(prediction_df.columns)}")
    
    # Show the data
    print(f"\nPrediction Features:")
    print("="*100)
    
    # Show key columns
    display_cols = ['home_team', 'away_team', 'venue', 'net_fantasy6', 
                   'net_disposal6', 'net_team_won', 'away_team_travel']
    
    print(prediction_df[display_cols].to_string(index=False))
    
    # Show feature ranges
    print(f"\nFeature Ranges:")
    print("-"*40)
    diff_columns = ['net_fantasy6', 'net_disposal6', 'net_inexperience', 'net_team_won', 
                   'net_team_margin', 'net_team_more_shots', 'net_team_shot_margin']
    
    for col in diff_columns:
        if col in prediction_df.columns:
            min_val = prediction_df[col].min()
            max_val = prediction_df[col].max()
            print(f"{col:<20}: {min_val:>8.1f} to {max_val:>8.1f}")
    
    print(f"\nTravel teams: {prediction_df['away_team_travel'].sum()}")
    
    # Generate comprehensive report that includes both features and predictions
    print("\n🔮 Generating predictions for comprehensive report...")
    
    # Use the simple prediction pipeline to get both features and predictions
    from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
    
    try:
        # Initialize pipeline and get predictions
        pipeline = SimplePredictionPipeline()
        result = pipeline.predict_matches(suggested_matches, target_round=target_round, save_report=False)
        
        predictions = result['predictions']
        
        # Generate comprehensive report that includes features + predictions
        comprehensive_report = pipeline.generate_prediction_report(
            predictions, prediction_df, "New Round", target_round
        )
        
        # Save comprehensive report
        report_filename = "new_round_comprehensive_report"
        report_path = pipeline.save_report_to_file(comprehensive_report, report_filename)
        
        print(f"📄 Comprehensive report saved to: {report_path}")
        
    except Exception as e:
        print(f"⚠️  Could not generate predictions for report: {e}")
        print("📄 Saving features-only report instead...")
        
        # Fall back to features-only report
        from pathlib import Path
        from datetime import datetime
        
        lines = []
        lines.append("AFL New Round Prediction Features Report")
        lines.append("=" * 80)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        lines.append("Prediction Summary:")
        lines.append(f"- Matches predicted: {len(prediction_df)}")
        lines.append(f"- Target round: {target_round}")
        lines.append(f"- Features generated: {len(prediction_df.columns)}")
        lines.append("")
        lines.append("Prediction Features:")
        lines.append("=" * 100)
        lines.append(prediction_df[display_cols].to_string(index=False))
        lines.append("")
        lines.append("Feature Ranges:")
        lines.append("-" * 40)
        for col in diff_columns:
            if col in prediction_df.columns:
                min_val = prediction_df[col].min()
                max_val = prediction_df[col].max()
                lines.append(f"{col:<20}: {min_val:>8.1f} to {max_val:>8.1f}")
        lines.append("")
        lines.append(f"Travel teams: {prediction_df['away_team_travel'].sum()}")
        
        # Save fallback report
        reports_dir = Path(__file__).parent.parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"new_round_features_report_{timestamp}.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        print(f"📄 Features-only report saved to: {report_path}")
    
    return prediction_df

def predict_matches(matches=None, round_name="new round", save_results=True, target_round=None, match_mid=None):
    """
    Simple match prediction function using the prediction pipeline.

    Args:
        matches: List of (home_team, away_team, venue) tuples
        round_name: Name for the round
        save_results: Whether to save results to CSV
        target_round: Round number to predict (None = auto-detect)
        match_mid: Match ID to predict (single match)

    Returns:
        DataFrame with predictions
    """

    # Initialize match_details variable
    match_details = None

    # If MID is specified, load that specific match
    if match_mid is not None:
        loaded_matches, match_details, rid = load_match_by_mid(match_mid)
        if loaded_matches is None:
            return None
        matches = loaded_matches
        target_round = rid
        round_name = f"Match {match_mid}"

    # Use default fixture if no matches provided
    elif matches is None:
        # If target_round is specified, try to load matches from data
        if target_round is not None:
            loaded_matches, match_details = load_matches_for_round(target_round)
            if loaded_matches is not None:
                matches = loaded_matches
                print(f"✅ Loaded {len(matches)} matches from data for round {target_round}")
            else:
                print(f"⚠️  No matches found for round {target_round} in data, using default fixture...")

        # Use default fixture if still no matches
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

    print(f"\n🏈 Predicting {len(matches)} match{'es' if len(matches) > 1 else ''} for {round_name}")
    print("-" * 50)

    # Show fixture
    for i, (home, away, venue) in enumerate(matches, 1):
        print(f"{i:2d}. {home} vs {away} @ {venue}")
    print()
    
    # Initialize pipeline and predict
    try:
        pipeline = SimplePredictionPipeline()
        result = pipeline.predict_matches(matches, target_round=target_round)
        
        predictions = result['predictions']
        features = result['features']
        target_round = result['target_round']
        
        # Generate and show formatted summary
        summary = pipeline.format_predictions(predictions, round_name)
        print(summary)

        # Generate detailed report
        report = pipeline.generate_prediction_report(predictions, features, round_name, target_round, match_details)
        
        # Save if requested
        if save_results:
            # Save predictions CSV
            filename = f"{round_name.lower().replace(' ', '_')}_predictions.csv"
            pipeline.save_predictions(predictions, filename)
            
            # Save detailed report to reports folder
            report_filename = f"{round_name.lower().replace(' ', '_')}_complete_report"
            pipeline.save_report_to_file(report, report_filename)
            
            # Also save features to xdf_prediction.csv (same as --features mode)
            xdf_output_path = Settings().PROCESSED_VERSION_DIR / "xdf_prediction.csv"
            features.to_csv(xdf_output_path, index=False)
            print(f"✅ Features also saved to: {xdf_output_path}")
        
        return predictions
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return None

def main():
    """Main entry point with command line arguments."""
    parser = argparse.ArgumentParser(
        description="AFL Match Prediction Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/predict.py                    # Generate features only (legacy mode)
  python scripts/predict.py --predict         # Generate match predictions
  python scripts/predict.py --features        # Generate features only
  python scripts/predict.py --predict --round "Round 20"  # Custom round name
  python scripts/predict.py --predict --mid 15106  # Predict specific match (Grand Final)
  python scripts/predict.py --predict --target-round 3018  # Predict all matches in round
        """
    )

    # Mode selection
    parser.add_argument('--predict', action='store_true',
                        help='Generate match predictions with probabilities')
    parser.add_argument('--features', action='store_true',
                        help='Generate prediction features (xdf) only')
    parser.add_argument('--mid', type=int, default=None,
                        help='Match ID to predict (single match)')
    parser.add_argument('--round', type=str, default="next round",
                        help='Name for the round being predicted')
    parser.add_argument('--target-round', type=int, default=None,
                        help='Target round number (default: auto-detect latest + 1)')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to CSV')

    args = parser.parse_args()

    # Default behavior (no arguments) - legacy mode
    if not args.predict and not args.features:
        print("🔧 Legacy mode: Generating prediction features (xdf)...")
        generate_prediction_xdf()
        return

    # Features mode
    if args.features:
        print("🔧 Generating prediction features (xdf)...")
        generate_prediction_xdf(target_round=args.target_round)
        return

    # Prediction mode
    if args.predict:
        predict_matches(
            round_name=args.round,
            save_results=not args.no_save,
            target_round=args.target_round,
            match_mid=args.mid
        )

if __name__ == "__main__":
    main()