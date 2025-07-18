#!/usr/bin/env python3
"""
Analyze the away_team_travel coefficient properly
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from config.settings import Settings

def analyze_travel_coefficient():
    """Analyze the away_team_travel coefficient meaning"""
    
    print("🔍 AWAY_TEAM_TRAVEL COEFFICIENT ANALYSIS")
    print("=" * 45)
    
    settings = Settings()
    
    # Load processed data
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    
    # Get the actual travel and home win data
    travel_data = xdf['away_team_travel']
    home_wins = ydf['home_team_won']
    
    # Remove None values
    valid_mask = home_wins.notna()
    travel_data = travel_data[valid_mask]
    home_wins = home_wins[valid_mask]
    
    print(f"Dataset: {len(travel_data)} matches (after removing None values)")
    print(f"Away team travels: {sum(travel_data)} matches")
    print(f"No travel: {sum(~travel_data)} matches")
    
    print(f"\n📊 HOME WIN RATES BY TRAVEL STATUS")
    print("=" * 40)
    
    # Calculate win rates - align indices
    travel_matches = travel_data.values == True
    no_travel_matches = travel_data.values == False
    
    home_win_with_travel = home_wins.values[travel_matches].mean()
    home_win_no_travel = home_wins.values[no_travel_matches].mean()
    overall_home_win_rate = home_wins.mean()
    
    print(f"When away team travels: {home_win_with_travel:.3f} ({home_win_with_travel:.1%})")
    print(f"When no travel: {home_win_no_travel:.3f} ({home_win_no_travel:.1%})")
    print(f"Overall home win rate: {overall_home_win_rate:.3f} ({overall_home_win_rate:.1%})")
    
    travel_advantage = home_win_with_travel - home_win_no_travel
    print(f"\nTravel advantage: {travel_advantage:+.3f} ({travel_advantage:+.1%})")
    
    print(f"\n🎯 COEFFICIENT INTERPRETATION")
    print("=" * 35)
    
    # From the model report, we know away_team_travel coefficient = 0.1427
    coeff = 0.1427
    
    print(f"away_team_travel coefficient: {coeff:.4f}")
    
    if coeff > 0:
        print("✅ POSITIVE coefficient means:")
        print("   • away_team_travel = True → INCREASES home team win probability")
        print("   • This makes perfect sense!")
        print("   • When away team travels → home team gets advantage")
    else:
        print("❌ NEGATIVE coefficient would mean:")
        print("   • away_team_travel = True → DECREASES home team win probability")
        print("   • This would be counterintuitive")
    
    # Convert coefficient to probability effect
    baseline_prob = overall_home_win_rate
    baseline_odds = baseline_prob / (1 - baseline_prob)
    travel_odds = baseline_odds * np.exp(coeff)
    travel_prob = travel_odds / (1 + travel_odds)
    
    print(f"\n📈 EFFECT SIZE")
    print("=" * 20)
    print(f"Baseline home win probability: {baseline_prob:.3f}")
    print(f"With travel coefficient: {travel_prob:.3f}")
    print(f"Travel effect: {travel_prob - baseline_prob:+.3f}")
    
    print(f"\n💡 SUMMARY")
    print("=" * 15)
    print("The model correctly learned that:")
    print("• When away_team_travel = True → Home team advantage")
    print("• This increases home win probability")
    print("• The positive coefficient (0.1427) makes logical sense")
    print("• Travel disadvantages the away team, helping the home team")
    
    print(f"\n⚠️  IMPORTANT NOTE")
    print("=" * 20)
    print("This means the Essendon vs GWS prediction is influenced by:")
    print("• Home ground advantage (bias = 0.1477)")
    print("• Travel disadvantage for GWS (travel = 0.1427)")
    print("• These two factors (0.2904 combined) dominate the prediction")
    print("• Even though GWS has better performance in all other metrics")

if __name__ == "__main__":
    analyze_travel_coefficient()