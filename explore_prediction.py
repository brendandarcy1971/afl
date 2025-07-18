#!/usr/bin/env python3
"""
Detailed exploration of Essendon prediction with feature breakdown.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from scripts.predict_custom_match import CustomMatchPredictor

def explore_essendon_prediction():
    """Detailed exploration of the Essendon vs GWS prediction."""
    predictor = CustomMatchPredictor()
    
    if predictor.model is None:
        print("❌ Model not loaded")
        return
    
    print("🔍 DETAILED ESSENDON vs GWS PREDICTION ANALYSIS")
    print("=" * 60)
    
    # Get the prediction with all details
    result = predictor.predict_match("Essendon", "Greater Western Sydney", "Docklands")
    
    if result is None:
        print("❌ Prediction failed")
        return
    
    # Basic prediction summary
    print(f"\n🏈 MATCH PREDICTION:")
    print(f"   Home: {result['home_team']} ({result['home_win_prob']:.1%})")
    print(f"   Away: {result['away_team']} ({result['away_win_prob']:.1%})")
    print(f"   Winner: {result['predicted_winner']} (Confidence: {result['confidence']:.1%})")
    
    # Feature breakdown
    features = result['features']
    print(f"\n📊 FEATURE BREAKDOWN:")
    print(f"   Performance Features:")
    print(f"     • Fantasy Score Diff: {features['net_fantasy6']:+.1f} (negative = away team better)")
    print(f"     • Disposal Diff: {features['net_disposal6']:+.1f} (negative = away team better)")
    print(f"     • Experience Diff: {features['net_inexperience']:+.1f} (positive = home team more experienced)")
    
    print(f"\n   Team Performance (Last 6 Games):")
    print(f"     • Win Rate Diff: {features['net_team_won']:+.1f} (negative = away team won more)")
    print(f"     • Margin Diff: {features['net_team_margin']:+.1f} (negative = away team better margins)")
    print(f"     • Shot Advantage Diff: {features['net_team_more_shots']:+.1f}")
    print(f"     • Shot Margin Diff: {features['net_team_shot_margin']:+.1f}")
    
    print(f"\n   Venue & Travel:")
    print(f"     • Away Team Travel: {features['away_team_travel']} (1 = travels, 0 = local)")
    
    # Analysis
    print(f"\n🤔 ANALYSIS:")
    fantasy_favor = "GWS" if features['net_fantasy6'] < 0 else "Essendon"
    disposal_favor = "GWS" if features['net_disposal6'] < 0 else "Essendon"
    experience_favor = "Essendon" if features['net_inexperience'] > 0 else "GWS"
    form_favor = "GWS" if features['net_team_won'] < 0 else "Essendon"
    
    print(f"   • Player Performance: {fantasy_favor} ahead by {abs(features['net_fantasy6']):.0f} fantasy points")
    print(f"   • Ball Movement: {disposal_favor} ahead by {abs(features['net_disposal6']):.0f} disposals")
    print(f"   • Experience: {experience_favor} more experienced")
    print(f"   • Recent Form: {form_favor} better recent form")
    print(f"   • Home Advantage: Essendon (playing at home)")
    print(f"   • Travel Factor: GWS travels from Sydney")
    
    # Why Essendon still favored?
    print(f"\n💡 WHY ESSENDON FAVORED DESPITE GWS BEING BETTER?")
    print(f"   1. Home ground advantage (Docklands)")
    print(f"   2. GWS must travel from Sydney")
    print(f"   3. Experience advantage (229 games more)")
    print(f"   4. Model weights these factors against raw performance")
    
    return result

def compare_teams():
    """Compare teams in different scenarios."""
    predictor = CustomMatchPredictor()
    
    print(f"\n🔄 SCENARIO COMPARISON:")
    print("=" * 40)
    
    # Essendon home vs GWS
    result1 = predictor.predict_match("Essendon", "Greater Western Sydney", "Docklands")
    if result1:
        print(f"Essendon (H) vs GWS (A) at Docklands: {result1['home_win_prob']:.1%}")
    
    # GWS home vs Essendon (if they could play at home)
    try:
        result2 = predictor.predict_match("Greater Western Sydney", "Essendon", "S.C.G.")
        if result2:
            print(f"GWS (H) vs Essendon (A) at SCG: {result2['home_win_prob']:.1%}")
    except:
        print("GWS home scenario not available")
    
    # Neutral venue comparison
    try:
        result3 = predictor.predict_match("Essendon", "Greater Western Sydney", "M.C.G.")
        if result3:
            print(f"Essendon vs GWS at MCG (neutral): {result3['home_win_prob']:.1%}")
    except:
        print("MCG scenario not available")

if __name__ == "__main__":
    explore_essendon_prediction()
    compare_teams()