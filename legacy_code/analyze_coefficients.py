#!/usr/bin/env python3
"""
Analyze feature coefficients for continuous and binned features in the AFL model.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from config.settings import Settings

def analyze_feature_coefficients():
    """Analyze and display feature coefficients for both continuous and binned features."""
    
    settings = Settings()
    
    # Load the trained model
    model_path = settings.PROCESSED_VERSION_DIR / 'model.pkl'
    ohe_path = settings.PROCESSED_VERSION_DIR / 'ohe.pkl'
    
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return
        
    if not ohe_path.exists():
        print(f"❌ OneHotEncoder file not found: {ohe_path}")
        return
    
    # Load model and OneHotEncoder
    print("📊 FEATURE COEFFICIENT ANALYSIS")
    print("=" * 50)
    
    try:
        model = joblib.load(model_path)
        ohe = joblib.load(ohe_path)
        
        # Extract the logistic regression component
        logistic_model = model.steps[-1][1]  # Assuming it's the last step
        
        # Get coefficients
        if hasattr(logistic_model, 'coef_'):
            coefficients = logistic_model.coef_[0] if logistic_model.coef_.ndim > 1 else logistic_model.coef_
            intercept = logistic_model.intercept_[0] if hasattr(logistic_model, 'intercept_') else 0
        else:
            print("❌ Model doesn't have coefficients attribute")
            return
            
        # Get feature names from OneHotEncoder
        binned_feature_names = ohe.get_feature_names_out()
        
        # Complete feature names (binned features + binary feature)
        feature_names = list(binned_feature_names) + ['away_team_travel']
        
        print(f"\n📋 MODEL SUMMARY")
        print(f"Model Type: {type(logistic_model).__name__}")
        print(f"Number of features: {len(coefficients)}")
        print(f"Number of feature names: {len(feature_names)}")
        print(f"Intercept (bias): {intercept:.6f}")
        print(f"Non-zero coefficients: {np.count_nonzero(coefficients)}")
        print(f"Max |coefficient|: {np.max(np.abs(coefficients)):.6f}")
        
        # Debug: print shapes and first few values
        print(f"\nDEBUG INFO:")
        print(f"Coefficients shape: {coefficients.shape}")
        print(f"Coefficients[:5]: {coefficients[:5]}")
        print(f"Feature names[:5]: {feature_names[:5]}")
        print(f"Binned feature names: {list(binned_feature_names)}")
        
        # Handle length mismatch
        min_length = min(len(coefficients), len(feature_names))
        coefficients = coefficients[:min_length]
        feature_names = feature_names[:min_length]
        
        # Create coefficient dataframe
        coef_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        })
        
        # Sort by absolute coefficient value
        coef_df = coef_df.sort_values('abs_coefficient', ascending=False)
        
        print(f"\n🔍 ALL FEATURE COEFFICIENTS")
        print("-" * 60)
        print(f"{'Feature':<30} {'Coefficient':<15} {'|Coeff|':<10}")
        print("-" * 60)
        print(f"{'INTERCEPT (bias)':<30} {intercept:<15.6f} {abs(intercept):<10.6f}")
        
        for _, row in coef_df.iterrows():
            print(f"{row['feature']:<30} {row['coefficient']:<15.6f} {row['abs_coefficient']:<10.6f}")
        
        # Analyze by feature type
        print(f"\n📈 ANALYSIS BY FEATURE TYPE")
        print("=" * 50)
        
        # Continuous features (binned)
        continuous_features = [
            'net_fantasy6', 'net_disposal6', 'net_inexperience', 
            'net_team_won', 'net_team_margin', 'net_team_more_shots', 'net_team_shot_margin'
        ]
        
        print(f"\n🔢 CONTINUOUS FEATURES (BINNED)")
        print("-" * 40)
        
        for base_feature in continuous_features:
            feature_coefs = coef_df[coef_df['feature'].str.contains(base_feature, na=False)]
            if not feature_coefs.empty:
                print(f"\n{base_feature}:")
                for _, row in feature_coefs.iterrows():
                    # Extract bin name from feature name
                    bin_name = row['feature'].split('_')[-1]
                    print(f"  {bin_name:<15}: {row['coefficient']:>8.6f}")
                
                max_coef = feature_coefs['abs_coefficient'].max()
                print(f"  Max |coeff|: {max_coef:.6f}")
            else:
                print(f"{base_feature}: No coefficients found")
        
        # Binary features
        print(f"\n🔘 BINARY FEATURES")
        print("-" * 40)
        binary_feature_coefs = coef_df[coef_df['feature'] == 'away_team_travel']
        if not binary_feature_coefs.empty:
            row = binary_feature_coefs.iloc[0]
            print(f"away_team_travel: {row['coefficient']:.6f}")
        
        # Top influential features
        print(f"\n⭐ TOP 10 MOST INFLUENTIAL FEATURES")
        print("-" * 50)
        top_features = coef_df.head(10)
        for i, (_, row) in enumerate(top_features.iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<25} {row['coefficient']:>10.6f}")
        
        # Check for problems
        print(f"\n⚠️  POTENTIAL ISSUES")
        print("-" * 30)
        
        zero_coefs = np.count_nonzero(coefficients == 0)
        if zero_coefs == len(coefficients):
            print("🚨 ALL coefficients are zero - model not trained properly!")
        elif zero_coefs > len(coefficients) * 0.8:
            print(f"⚠️  {zero_coefs}/{len(coefficients)} coefficients are zero - possible overfitting")
        
        max_coef = np.max(np.abs(coefficients))
        if max_coef < 1e-6:
            print("⚠️  All coefficients very small - possible undertraining")
        elif max_coef > 10:
            print("⚠️  Some coefficients very large - possible overfitting")
            
        # Check model predictions to understand the 50% issue
        print(f"\n🔍 DIAGNOSING FLAT 50% PREDICTIONS")
        print("-" * 40)
        
        # Load test data if available
        test_pred_path = settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
        if test_pred_path.exists():
            import json
            with open(test_pred_path, 'r') as f:
                test_predictions = json.load(f)
            
            y_prob = np.array(test_predictions['y_prob'])
            print(f"Test predictions stats:")
            print(f"  Mean probability: {np.mean(y_prob):.4f}")
            print(f"  Std probability:  {np.std(y_prob):.4f}")
            print(f"  Min probability:  {np.min(y_prob):.4f}")
            print(f"  Max probability:  {np.max(y_prob):.4f}")
            
            # Check how many predictions are exactly 0.5
            exactly_50 = np.sum(np.abs(y_prob - 0.5) < 1e-10)
            print(f"  Exactly 0.5:     {exactly_50}/{len(y_prob)} ({exactly_50/len(y_prob)*100:.1f}%)")
            
            if np.std(y_prob) < 0.01:
                print("🚨 Predictions have very low variance - model is essentially random!")
        
    except Exception as e:
        print(f"❌ Error analyzing coefficients: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    analyze_feature_coefficients()