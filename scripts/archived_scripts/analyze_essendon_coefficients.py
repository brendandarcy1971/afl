#!/usr/bin/env python3
"""
Analyze Essendon vs GWS prediction using feature importance from the model report
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from config.settings import Settings

def analyze_essendon_prediction():
    """Analyze Essendon vs GWS prediction using feature importance"""
    
    print("🔍 ESSENDON vs GWS - FEATURE IMPORTANCE ANALYSIS")
    print("=" * 55)
    
    # Essendon vs GWS features
    features = {
        'net_fantasy6': -1469.90,
        'net_disposal6': -131.00,
        'net_inexperience': 229.00,
        'net_team_won': -4.00,
        'net_team_margin': -272.00,
        'net_team_more_shots': -1.00,
        'net_team_shot_margin': -37.00,
        'away_team_travel': 1.00
    }
    
    # Feature importance from the latest model report
    feature_importance = {
        '1': 0.1477,  # Bias term
        'net_team_shot_margin_binned_extreme_pos': 0.1477,
        'net_team_margin_binned_extreme_pos': 0.1472,
        'away_team_travel': 0.1427,
        'net_team_won_binned_very_pos': 0.1103,
        'net_team_more_shots_binned_very_pos': 0.1046,
        'net_fantasy6_binned_extreme_pos': 0.0439,
        'net_disposal6_binned_extreme_pos': 0.0372,
        'net_team_more_shots_binned_extreme_pos': 0.0331,
        'net_team_won_binned_extreme_pos': 0.0192,
        'net_team_won_binned_neg': 0.0151,
        'net_team_more_shots_binned_neg': 0.0093,
        'net_team_won_binned_very_neg': 0.0031,
        'net_inexperience_binned_very_pos': 0.0014,
        'net_fantasy6_binned_very_neg': 0.0009,
        'net_fantasy6_binned_pos': 0.0006,
        'net_inexperience_binned_neg': 0.0006,
        'net_team_margin_binned_very_neg': 0.0006,
        'net_team_more_shots_binned_very_neg': 0.0003,
        'net_inexperience_binned_extreme_pos': 0.0002,
        'net_disposal6_binned_neg': 0.0001,
        # Several features with 0.0000 importance
    }
    
    # Load binning configuration
    settings = Settings()
    CUSTOM_BINS = settings.CUSTOM_BINS
    BIN_LABELS = settings.BIN_LABELS
    
    print("📊 FEATURE BINNING AND IMPORTANCE:")
    print("=" * 40)
    
    total_positive_impact = 0
    total_negative_impact = 0
    
    for feature, value in features.items():
        if feature == 'away_team_travel':
            # Binary feature - direct impact
            importance = feature_importance.get('away_team_travel', 0)
            impact = importance * value
            total_positive_impact += impact
            print(f"{feature:25} = {value:8.2f} -> Binary feature")
            print(f"  Importance: {importance:.4f}, Impact: +{impact:.4f}")
        else:
            # Continuous feature - find which bin it falls into
            bin_idx = np.digitize([value], CUSTOM_BINS)[0] - 1
            bin_idx = max(0, min(bin_idx, len(BIN_LABELS) - 1))
            bin_label = BIN_LABELS[bin_idx]
            
            # Find the corresponding feature importance
            binned_feature_name = f'{feature}_binned_{bin_label}'
            importance = feature_importance.get(binned_feature_name, 0.0)
            
            # Calculate impact (positive values contribute to home team win)
            impact = importance  # The coefficient itself is the impact
            
            if bin_label in ['extreme_pos', 'very_pos', 'pos']:
                total_positive_impact += impact
                direction = "✅ Positive"
            else:
                total_negative_impact += impact
                direction = "❌ Negative"
            
            print(f"{feature:25} = {value:8.2f} -> {bin_label}")
            print(f"  Binned feature: {binned_feature_name}")
            print(f"  Importance: {importance:.4f}, {direction} impact")
    
    print(f"\n🎯 PREDICTION ANALYSIS:")
    print("=" * 25)
    
    # Calculate bias impact
    bias_impact = feature_importance.get('1', 0)
    
    print(f"Bias term (home advantage): +{bias_impact:.4f}")
    print(f"Total positive impact: +{total_positive_impact:.4f}")
    print(f"Total negative impact: +{total_negative_impact:.4f}")
    print(f"Net impact: {bias_impact + total_positive_impact - total_negative_impact:.4f}")
    
    print(f"\n💡 KEY INSIGHTS:")
    print("=" * 20)
    
    # Find which features are actually contributing
    contributing_features = []
    for feature, value in features.items():
        if feature == 'away_team_travel':
            if value > 0:
                contributing_features.append(f"Travel disadvantage for GWS (+{feature_importance.get('away_team_travel', 0):.4f})")
        else:
            bin_idx = np.digitize([value], CUSTOM_BINS)[0] - 1
            bin_idx = max(0, min(bin_idx, len(BIN_LABELS) - 1))
            bin_label = BIN_LABELS[bin_idx]
            binned_feature_name = f'{feature}_binned_{bin_label}'
            importance = feature_importance.get(binned_feature_name, 0.0)
            
            if importance > 0.001:  # Only show significant contributions
                contributing_features.append(f"{feature} ({bin_label}): {importance:.4f}")
    
    print("Significant contributing factors:")
    for factor in contributing_features:
        print(f"  • {factor}")
    
    print(f"\n⚠️  EXPLANATION:")
    print("=" * 20)
    print("Despite GWS having better form in all metrics, Essendon wins because:")
    print("1. Strong bias term (home advantage): +0.1477")
    print("2. GWS travel factor: +0.1427 (heavily weights against away team)")
    print("3. Most negative metrics have very low importance weights")
    print("4. The model learned that extreme negative differentials")
    print("   still favor home teams due to home ground advantage")
    print()
    print("This explains why the model predicts Essendon despite GWS's")
    print("superior performance - the home bias and travel factors")
    print("outweigh the negative performance differentials.")

if __name__ == "__main__":
    analyze_essendon_prediction()