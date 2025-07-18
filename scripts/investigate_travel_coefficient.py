#!/usr/bin/env python3
"""
Investigate the away_team_travel coefficient meaning
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from config.settings import Settings

def investigate_travel_coefficient():
    """Investigate what the away_team_travel coefficient actually means"""
    
    print("🔍 INVESTIGATING AWAY_TEAM_TRAVEL COEFFICIENT")
    print("=" * 50)
    
    settings = Settings()
    
    # Load the model to understand the coefficient
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    model = joblib.load(model_path)
    
    # Get the coefficient
    if hasattr(model, 'steps'):
        logistic_model = model.steps[-1][1]
    else:
        logistic_model = model
    
    if len(logistic_model.coef_.shape) == 1:
        coefficients = logistic_model.coef_
    else:
        coefficients = logistic_model.coef_[0]
    print(f"Model has {len(coefficients)} coefficients")
    
    # Load training data to understand the relationship
    print("\n📊 TRAINING DATA ANALYSIS")
    print("=" * 30)
    
    # Load processed data
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    
    print(f"Training data shape: {xdf.shape}")
    print(f"Target shape: {ydf.shape}")
    
    # Check if away_team_travel is in the original features
    print(f"away_team_travel in features: {'away_team_travel' in xdf.columns}")
    
    if 'away_team_travel' in xdf.columns:
        travel_data = xdf['away_team_travel']
        
        # Handle target data - it might be multi-dimensional
        if len(ydf.shape) == 1:
            home_wins = ydf.values
        else:
            # Take the first column if multi-dimensional
            home_wins = ydf.iloc[:, 0].values
        
        # Ensure same length
        min_len = min(len(travel_data), len(home_wins))
        travel_data = travel_data[:min_len]
        home_wins = home_wins[:min_len]
        
        print(f"\n📈 TRAVEL VS HOME WIN ANALYSIS")
        print("=" * 35)
        
        print(f"Total matches: {len(travel_data)}")
        print(f"Away team travels (1): {sum(travel_data == 1)}")
        print(f"No travel (0): {sum(travel_data == 0)}")
        
        # Win rates by travel status
        travel_matches = travel_data == 1
        no_travel_matches = travel_data == 0
        
        if sum(travel_matches) > 0:
            travel_home_win_rate = home_wins[travel_matches].mean()
            print(f"Home win rate when away team travels: {travel_home_win_rate:.3f}")
        
        if sum(no_travel_matches) > 0:
            no_travel_home_win_rate = home_wins[no_travel_matches].mean()
            print(f"Home win rate when no travel: {no_travel_home_win_rate:.3f}")
        
        # Overall home win rate
        overall_home_win_rate = home_wins.mean()
        print(f"Overall home win rate: {overall_home_win_rate:.3f}")
        
        print(f"\n🎯 COEFFICIENT INTERPRETATION")
        print("=" * 35)
        
        # Find the travel coefficient
        travel_coeff = None
        if hasattr(model, 'steps'):
            # The last coefficient should be away_team_travel
            travel_coeff = coefficients[-1]
        
        if travel_coeff is not None:
            print(f"away_team_travel coefficient: {travel_coeff:.4f}")
            
            if travel_coeff > 0:
                print("✅ POSITIVE coefficient means:")
                print("   When away_team_travel = 1, it INCREASES home team win probability")
                print("   This makes sense: away team traveling = home team advantage")
            else:
                print("❌ NEGATIVE coefficient means:")
                print("   When away_team_travel = 1, it DECREASES home team win probability")
                print("   This would be counterintuitive")
        
        print(f"\n💡 LOGICAL INTERPRETATION")
        print("=" * 30)
        print("The model learns that:")
        print("• away_team_travel = 1 → Away team has to travel")
        print("• This gives the HOME team an advantage")
        print("• So positive coefficient is correct:")
        print("  Travel = 1 → Higher home win probability")
        print("  Travel = 0 → Lower home win probability")
        
        # Calculate the effect size
        if travel_coeff is not None:
            # Convert logistic coefficient to probability change
            baseline_odds = overall_home_win_rate / (1 - overall_home_win_rate)
            travel_odds = baseline_odds * np.exp(travel_coeff)
            travel_probability = travel_odds / (1 + travel_odds)
            
            print(f"\n📊 EFFECT SIZE CALCULATION")
            print("=" * 30)
            print(f"Baseline home win rate: {overall_home_win_rate:.3f}")
            print(f"With travel advantage: {travel_probability:.3f}")
            print(f"Travel advantage: +{travel_probability - overall_home_win_rate:.3f}")
    
    else:
        print("❌ away_team_travel not found in training features")
        print("Checking column names...")
        print(f"Available columns: {list(xdf.columns)}")

if __name__ == "__main__":
    investigate_travel_coefficient()