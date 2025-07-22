#!/usr/bin/env python3
"""
Detailed analysis of Essendon vs GWS prediction
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.predict_custom_match import CustomMatchPredictor
import pandas as pd
import numpy as np

def analyze_essendon_gws():
    """Detailed analysis of Essendon vs GWS prediction"""
    
    print("🔍 ESSENDON vs GWS - DETAILED ANALYSIS")
    print("=" * 50)
    
    # Initialize predictor
    predictor = CustomMatchPredictor()
    
    if predictor.model is None:
        print("❌ Model not loaded")
        return
    
    # Get detailed prediction
    result = predictor.predict_match('Essendon', 'Greater Western Sydney', 'Docklands', verbose=True)
    
    if result is None:
        print("❌ Prediction failed")
        return
    
    print("\n🏆 PREDICTION BREAKDOWN")
    print("=" * 30)
    print(f"Home Team: {result['home_team']}")
    print(f"Away Team: {result['away_team']}")
    print(f"Venue: {result['venue']}")
    print(f"Home Win Probability: {result['home_win_prob']:.3f}")
    print(f"Away Win Probability: {result['away_win_prob']:.3f}")
    print(f"Predicted Winner: {result['predicted_winner']}")
    print(f"Confidence: {result['confidence']:.3f}")
    
    print("\n📊 RAW FEATURES")
    print("=" * 20)
    features = result['features']
    
    # Show all features with explanations
    feature_explanations = {
        'net_fantasy6': 'Fantasy score differential (home - away)',
        'net_disposal6': 'Disposal differential (home - away)', 
        'net_inexperience': 'Inexperience differential (home - away)',
        'net_team_won': 'Team wins differential (home - away)',
        'net_team_margin': 'Team margin differential (home - away)',
        'net_team_more_shots': 'Shot advantage differential (home - away)',
        'net_team_shot_margin': 'Shot margin differential (home - away)',
        'away_team_travel': 'Travel factor (1 if away team travels)'
    }
    
    for feature, value in features.items():
        explanation = feature_explanations.get(feature, 'Unknown feature')
        print(f"{feature:25} = {value:8.2f} | {explanation}")
    
    print("\n🎯 FEATURE INTERPRETATION")
    print("=" * 30)
    
    # Analyze each feature
    print(f"Fantasy Form: {features['net_fantasy6']:+.1f}")
    if features['net_fantasy6'] > 0:
        print(f"   ✅ Essendon has better fantasy form (+{features['net_fantasy6']:.1f} points)")
    else:
        print(f"   ❌ GWS has better fantasy form ({features['net_fantasy6']:.1f} points)")
    
    print(f"Disposal Form: {features['net_disposal6']:+.1f}")
    if features['net_disposal6'] > 0:
        print(f"   ✅ Essendon has better disposal form (+{features['net_disposal6']:.1f} disposals)")
    else:
        print(f"   ❌ GWS has better disposal form ({features['net_disposal6']:.1f} disposals)")
    
    print(f"Experience: {features['net_inexperience']:+.1f}")
    if features['net_inexperience'] > 0:
        print(f"   ❌ Essendon is MORE inexperienced (+{features['net_inexperience']:.1f} inexperience points)")
        print(f"       This means GWS is more experienced (advantage to GWS)")
    else:
        print(f"   ✅ Essendon is MORE experienced ({features['net_inexperience']:.1f} inexperience points)")
    
    print(f"Team Form (Wins): {features['net_team_won']:+.1f}")
    if features['net_team_won'] > 0:
        print(f"   ✅ Essendon has won more recent games (+{features['net_team_won']:.1f} wins)")
    else:
        print(f"   ❌ GWS has won more recent games ({features['net_team_won']:.1f} wins)")
    
    print(f"Team Margin: {features['net_team_margin']:+.1f}")
    if features['net_team_margin'] > 0:
        print(f"   ✅ Essendon has better recent margins (+{features['net_team_margin']:.1f} points)")
    else:
        print(f"   ❌ GWS has better recent margins ({features['net_team_margin']:.1f} points)")
    
    print(f"Travel Factor: {features['away_team_travel']}")
    if features['away_team_travel'] > 0:
        print(f"   ✈️  GWS must travel (slight disadvantage)")
    else:
        print(f"   🏠 No travel disadvantage")
    
    print("\n🤔 PREDICTION LOGIC")
    print("=" * 25)
    print("Despite GWS having:")
    print("- Better fantasy form (-1469.9 points)")
    print("- Better disposal form (-131.0 disposals)")
    print("- More experience (+229.0 inexperience = GWS more experienced)")
    print("- Better team form (-4.0 wins)")
    print("- Better margins (-272.0 points)")
    print()
    print("The model predicts Essendon (57.2%) because:")
    print("1. Home ground advantage at Docklands")
    print("2. Model trained on historical patterns where negative differentials")
    print("   in multiple categories can still result in home wins")
    print("3. Mean imputation may have filled missing values in ways that")
    print("   favor the home team in this specific combination")
    print()
    print("⚠️  This prediction seems counterintuitive given the raw metrics")
    print("    and suggests the model may have learned historical home bias")
    print("    patterns that override individual performance metrics.")

if __name__ == "__main__":
    analyze_essendon_gws()