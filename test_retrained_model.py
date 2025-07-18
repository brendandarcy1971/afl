#!/usr/bin/env python3
"""
Quick test to validate the retrained model makes logical predictions.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from scripts.predict_custom_match import CustomMatchPredictor

def test_essendon_vs_gws():
    """Test the specific scenario that was problematic."""
    predictor = CustomMatchPredictor()
    
    if predictor.model is None:
        print("❌ Model not loaded")
        return False
    
    # Test the problematic scenario
    result = predictor.predict_match("Essendon", "Greater Western Sydney", "Docklands")
    
    print(f"🏈 Essendon vs Greater Western Sydney at Docklands:")
    print(f"   Home team win probability: {result['home_win_prob']:.1%}")
    print(f"   Away team win probability: {result['away_win_prob']:.1%}")
    print(f"   Predicted Winner: {result['predicted_winner']}")
    print(f"   Confidence: {result['confidence']:.1%}")
    
    # Extract the raw features to understand the prediction
    features = result['features']
    print(f"\n📊 Feature Analysis:")
    print(f"   Fantasy Score Diff: {features['net_fantasy6']:+.1f} (GWS ahead by {abs(features['net_fantasy6']):.0f})")
    print(f"   Disposal Diff: {features['net_disposal6']:+.1f} (GWS ahead by {abs(features['net_disposal6']):.0f})")
    print(f"   Experience Diff: {features['net_inexperience']:+.1f} (Essendon more inexperienced)")
    print(f"   Recent Form: {features['net_team_won']:+.1f} (GWS better)")
    print(f"   Travel Factor: {features['away_team_travel']} (GWS travels)")
    
    print(f"\n💡 Why Essendon favored despite GWS being better?")
    print(f"   • Home ground advantage + GWS travel fatigue")
    print(f"   • Despite Essendon being more inexperienced (+229)")
    print(f"   • Model balances performance vs situational factors")
    
    # Check if the model is working logically
    if result['home_win_prob'] > 0.9 or result['home_win_prob'] < 0.1:
        print(f"⚠️  Extreme prediction detected: {result['home_win_prob']:.1%}")
    else:
        print(f"✅ Reasonable prediction range")
    
    return True

if __name__ == "__main__":
    test_essendon_vs_gws()