#!/usr/bin/env python3
"""
Validate Essendon vs GWS prediction against model calibration analysis
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from config.settings import Settings

def load_model_components():
    """Load model and related components"""
    settings = Settings()
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    model = joblib.load(model_path)
    
    # Load test data for calibration analysis
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    
    return model, xdf, ydf

def analyze_calibration_for_prediction(model, xdf, ydf, prediction_prob=0.572):
    """Analyze model calibration around the Essendon prediction probability"""
    
    print("🔍 MODEL CALIBRATION ANALYSIS")
    print("=" * 40)
    
    # Make predictions on test set
    predictions = model.predict_proba(xdf)
    if len(predictions[0]) > 1:
        home_probs = predictions[:, 1]
    else:
        home_probs = predictions[:, 0]
    
    # Convert y values to binary (assuming 1 = home win)
    y_binary = ydf.values.ravel()
    
    # Analyze calibration around 0.572 probability
    prob_range = 0.05  # ±5% around prediction
    mask = (home_probs >= prediction_prob - prob_range) & (home_probs <= prediction_prob + prob_range)
    
    similar_predictions = home_probs[mask]
    actual_outcomes = y_binary[mask]
    
    print(f"Essendon prediction probability: {prediction_prob:.3f}")
    print(f"Similar predictions (±{prob_range:.1%}): {len(similar_predictions)}")
    
    if len(similar_predictions) > 0:
        actual_win_rate = actual_outcomes.mean()
        mean_predicted_prob = similar_predictions.mean()
        
        print(f"Mean predicted probability: {mean_predicted_prob:.3f}")
        print(f"Actual win rate: {actual_win_rate:.3f}")
        print(f"Calibration ratio: {actual_win_rate/mean_predicted_prob:.3f}")
        
        if actual_win_rate < mean_predicted_prob:
            print("⚠️  Model OVERESTIMATES win probability in this range")
            print(f"   Expected wins: {mean_predicted_prob:.1%}")
            print(f"   Actual wins: {actual_win_rate:.1%}")
        else:
            print("✅ Model is well-calibrated in this range")
    
    # Broader calibration analysis
    print("\n📊 OVERALL CALIBRATION ANALYSIS")
    print("=" * 35)
    
    # Bin predictions
    bins = np.linspace(0.5, 1.0, 6)  # 0.5-0.6, 0.6-0.7, etc.
    bin_indices = np.digitize(home_probs, bins)
    
    for i in range(1, len(bins)):
        mask = bin_indices == i
        if np.sum(mask) > 0:
            bin_probs = home_probs[mask]
            bin_outcomes = y_binary[mask]
            
            mean_prob = bin_probs.mean()
            actual_rate = bin_outcomes.mean()
            count = len(bin_probs)
            
            print(f"Bin {bins[i-1]:.1f}-{bins[i]:.1f}: "
                  f"Predicted={mean_prob:.3f}, Actual={actual_rate:.3f}, "
                  f"Count={count}, Calibration={actual_rate/mean_prob:.3f}")

def analyze_feature_bins_for_essendon():
    """Analyze how Essendon's features map to model bins"""
    
    print("\n🎯 ESSENDON FEATURE BINNING ANALYSIS")
    print("=" * 40)
    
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
    
    # Load binning configuration
    settings = Settings()
    CUSTOM_BINS = settings.CUSTOM_BINS
    BIN_LABELS = settings.BIN_LABELS
    
    print("Feature binning for Essendon vs GWS:")
    for feature, value in features.items():
        if feature != 'away_team_travel':  # Skip binary feature
            # Find which bin this value falls into
            bin_idx = np.digitize([value], CUSTOM_BINS)[0] - 1
            bin_idx = max(0, min(bin_idx, len(BIN_LABELS) - 1))  # Clamp to valid range
            bin_label = BIN_LABELS[bin_idx]
            
            print(f"  {feature:25} = {value:8.2f} -> {bin_label}")
    
    print(f"  {'away_team_travel':25} = {features['away_team_travel']:8.2f} -> Binary (1=travel)")

def load_and_analyze_coefficients():
    """Load and analyze model coefficients"""
    
    print("\n🔍 MODEL COEFFICIENTS ANALYSIS")
    print("=" * 35)
    
    # Load the model
    settings = Settings()
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    model = joblib.load(model_path)
    
    # Load one-hot encoder to understand feature names
    ohe_path = settings.PROCESSED_VERSION_DIR / "ohe.pkl"
    ohe = joblib.load(ohe_path)
    
    # Get coefficients from the logistic regression model
    if hasattr(model, 'coef_'):
        coefficients = model.coef_[0]
    else:
        print("❌ Cannot extract coefficients from model")
        return
    
    # Get feature names from one-hot encoder
    feature_names = ohe.get_feature_names_out()
    
    print(f"Model has {len(coefficients)} coefficients")
    print(f"Feature names: {len(feature_names)}")
    
    # Add binary feature name
    all_feature_names = list(feature_names) + ['away_team_travel']
    
    if len(coefficients) == len(all_feature_names):
        # Sort coefficients by absolute value
        coef_data = list(zip(all_feature_names, coefficients))
        coef_data.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print("\nTop 10 most influential features:")
        for i, (name, coef) in enumerate(coef_data[:10]):
            direction = "positive" if coef > 0 else "negative"
            print(f"{i+1:2d}. {name:35} = {coef:8.4f} ({direction})")
    else:
        print(f"❌ Feature count mismatch: {len(coefficients)} coefficients vs {len(all_feature_names)} features")

def main():
    """Main analysis function"""
    
    print("🔍 ESSENDON vs GWS PREDICTION VALIDATION")
    print("=" * 50)
    
    # Load model components
    model, xdf, ydf = load_model_components()
    
    # Analyze calibration
    analyze_calibration_for_prediction(model, xdf, ydf)
    
    # Analyze feature binning
    analyze_feature_bins_for_essendon()
    
    # Analyze coefficients
    load_and_analyze_coefficients()
    
    print("\n🎯 SUMMARY")
    print("=" * 15)
    print("The Essendon vs GWS prediction should be evaluated against:")
    print("1. Model calibration in the 0.57 probability range")
    print("2. How negative feature values are binned and weighted")
    print("3. Whether the model coefficients explain the prediction")
    print("4. Historical performance of similar feature combinations")

if __name__ == "__main__":
    main()