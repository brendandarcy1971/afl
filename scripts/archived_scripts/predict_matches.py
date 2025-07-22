#!/usr/bin/env python3
"""
Predict AFL match probabilities using the trained model.
"""

import sys
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY

def predict_matches():
    """Load prediction features and generate match probabilities."""
    
    settings = Settings()
    
    # Load prediction features
    prediction_csv = settings.PROCESSED_VERSION_DIR / "xdf_prediction.csv"
    if not prediction_csv.exists():
        print(f"❌ Prediction CSV not found: {prediction_csv}")
        print("Run 'python scripts/generate_prediction_xdf.py' first")
        return
    
    print("Loading prediction features...")
    prediction_df = pd.read_csv(prediction_csv)
    print(f"Loaded {len(prediction_df)} matches to predict")
    
    # Load trained model and preprocessors
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    ohe_path = settings.PROCESSED_VERSION_DIR / "ohe.pkl" 
    
    if not model_path.exists():
        print(f"❌ Trained model not found: {model_path}")
        print("Run the training pipeline first")
        return
    
    if not ohe_path.exists():
        print(f"❌ One-hot encoder not found: {ohe_path}")
        print("Run the training pipeline first")
        return
    
    print("Loading trained model and preprocessors...")
    model = joblib.load(model_path)
    ohe = joblib.load(ohe_path)
    
    # Prepare features for prediction (same as training pipeline)
    print("Preprocessing features...")
    
    # Extract continuous and binary features
    x_cont = prediction_df[FEATURE_CONTINUOUS]
    x_bin = prediction_df[FEATURE_BINARY].fillna(0).astype(bool)  # Match training data type
    
    # Apply binning to continuous features (same as training)
    custom_bins = settings.CUSTOM_BINS
    bin_labels = settings.BIN_LABELS
    
    x_cont_with_bins = x_cont.copy()
    for col in FEATURE_CONTINUOUS:
        x_cont_with_bins[f'{col}_binned'] = pd.cut(
            x_cont_with_bins[col], 
            bins=custom_bins, 
            labels=bin_labels
        )
    
    # One-hot encode binned features
    binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
    x_binned_encoded = ohe.transform(x_cont_with_bins[binned_cols])
    
    # Get feature names
    binned_feature_names = ohe.get_feature_names_out(binned_cols)
    X_binned_df = pd.DataFrame(
        x_binned_encoded, 
        columns=binned_feature_names, 
        index=x_cont_with_bins.index
    )
    
    # Combine with binary features
    X_pred = pd.concat([X_binned_df, x_bin], axis=1)
    
    print(f"Preprocessed features shape: {X_pred.shape}")
    
    # Generate predictions
    print("Generating predictions...")
    
    # Get probabilities for home team win
    home_win_probs = model.predict_proba(X_pred.values)
    
    # Add predictions to dataframe
    results_df = prediction_df[['home_team', 'away_team', 'venue']].copy()
    results_df['home_win_prob'] = home_win_probs
    results_df['away_win_prob'] = 1 - home_win_probs
    results_df['predicted_winner'] = results_df.apply(
        lambda row: row['home_team'] if row['home_win_prob'] >= 0.5 else row['away_team'], 
        axis=1
    )
    results_df['confidence'] = abs(results_df['home_win_prob'] - 0.5) * 2
    
    # Save predictions
    output_path = settings.PROCESSED_VERSION_DIR / "match_predictions.csv"
    results_df.to_csv(output_path, index=False)
    
    # Display results
    print(f"\n🏈 AFL MATCH PREDICTIONS")
    print("=" * 80)
    
    for _, row in results_df.iterrows():
        home_team = row['home_team']
        away_team = row['away_team']
        venue = row['venue']
        home_prob = row['home_win_prob']
        away_prob = row['away_win_prob']
        winner = row['predicted_winner']
        confidence = row['confidence']
        
        print(f"\n📍 {venue}")
        print(f"   {home_team} vs {away_team}")
        print(f"   Home: {home_prob:>6.1%}  |  Away: {away_prob:>6.1%}")
        print(f"   Predicted: {winner} ({confidence:.1%} confidence)")
    
    # Summary statistics
    print(f"\n" + "=" * 80)
    print(f"SUMMARY")
    print(f"=" * 80)
    print(f"Total matches: {len(results_df)}")
    print(f"Home wins predicted: {sum(results_df['home_win_prob'] >= 0.5)}")
    print(f"Away wins predicted: {sum(results_df['home_win_prob'] < 0.5)}")
    print(f"Average confidence: {results_df['confidence'].mean():.1%}")
    print(f"Highest confidence: {results_df['confidence'].max():.1%}")
    print(f"Lowest confidence: {results_df['confidence'].min():.1%}")
    
    print(f"\n✅ Predictions saved to: {output_path}")
    
    return results_df

if __name__ == "__main__":
    predict_matches()