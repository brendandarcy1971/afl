#!/usr/bin/env python3
"""
Test script for prediction feature generation.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer

def test_prediction_features():
    """Test the prediction feature generation with sample matches."""
    
    # Sample matches for prediction
    suggested_matches = [
        ("Richmond", "Carlton", "M.C.G."),
        ("Collingwood", "Essendon", "M.C.G."),
        ("Geelong", "Hawthorn", "M.C.G."),
        ("Adelaide", "Port Adelaide", "Adelaide Oval"),
        ("Brisbane Lions", "Gold Coast", "Gabba"),
        ("Sydney", "GWS", "S.C.G."),
        ("Fremantle", "West Coast", "Perth Stadium"),
        ("Melbourne", "Western Bulldogs", "M.C.G."),
        ("North Melbourne", "St Kilda", "Docklands")
    ]
    
    # Initialize feature engineer
    feature_engineer = TeamFeatureEngineer()
    
    # Create prediction features
    try:
        print("Testing prediction feature generation...")
        prediction_df = feature_engineer.engineer_prediction_features(
            target_round=1001,  # Future round
            suggested_matches=suggested_matches,
            save=True
        )
        
        print("\n" + "="*50)
        print("PREDICTION FEATURES SUMMARY")
        print("="*50)
        print(f"Shape: {prediction_df.shape}")
        print(f"Columns: {list(prediction_df.columns)}")
        
        if not prediction_df.empty:
            print("\nSample prediction features:")
            print(prediction_df[['home_team', 'away_team', 'venue', 'net_fantasy6', 
                               'net_disposal6', 'away_team_travel']].head())
            
            print("\nFeature ranges:")
            numeric_cols = ['net_fantasy6', 'net_disposal6', 'net_inexperience', 
                          'net_team_won', 'net_team_margin', 'net_team_more_shots', 
                          'net_team_shot_margin']
            for col in numeric_cols:
                if col in prediction_df.columns:
                    print(f"{col}: {prediction_df[col].min():.2f} to {prediction_df[col].max():.2f}")
            
            print(f"\nTravel feature: {prediction_df['away_team_travel'].sum()} teams traveling")
        
        print("\n✅ Prediction features generated successfully!")
        return prediction_df
        
    except Exception as e:
        print(f"\n❌ Error generating prediction features: {e}")
        raise

if __name__ == "__main__":
    test_prediction_features()