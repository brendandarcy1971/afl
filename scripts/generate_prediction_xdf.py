#!/usr/bin/env python3
"""
Generate prediction xdf using actual AFL fixture and save to CSV.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
from config import Settings

def generate_prediction_xdf():
    """Generate prediction features and save to CSV."""
    
    # AFL Round fixture - July 17-20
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
    
    print("Generating prediction xdf from AFL fixture...")
    print(f"Matches to predict: {len(suggested_matches)}")
    
    # Show the matches
    print("\nFixture:")
    for i, (home, away, venue) in enumerate(suggested_matches, 1):
        print(f"{i:2d}. {home} vs {away} @ {venue}")
    
    # Initialize feature engineer
    feature_engineer = TeamFeatureEngineer()
    
    # Generate prediction features
    target_round = 1001  # Next round to predict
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
    
    return prediction_df

if __name__ == "__main__":
    generate_prediction_xdf()