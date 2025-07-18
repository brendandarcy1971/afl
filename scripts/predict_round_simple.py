#!/usr/bin/env python3
"""Simple script to predict outcomes for a specific round using pre-processed features."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import joblib
import pandas as pd
import numpy as np
from config import Settings

def predict_round(round_num: int = None):
    """Predict outcomes for a specific round."""
    settings = Settings()
    
    # Load model
    model_path = settings.PROCESSED_VERSION_DIR / 'model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model found at {model_path}. Run 'python3 pipelines/training_pipeline.py' first.")
    
    print(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    # Load processed data
    x_path = settings.PROCESSED_VERSION_DIR / "xdf.parquet"
    if not x_path.exists():
        raise FileNotFoundError(f"No processed data found at {x_path}. Run 'python3 scripts/process_data.py' first.")
    
    x = pd.read_parquet(x_path)
    
    # If no round specified, use the latest round
    if round_num is None:
        round_num = x['rid'].max()
        print(f"No round specified, using latest round: {round_num}")
    
    # Filter for specific round
    round_data = x[x['rid'] == round_num].copy()
    
    if round_data.empty:
        print(f"No data found for round {round_num}")
        return
    
    print(f"\nPredicting outcomes for Round {round_num}")
    print(f"Found {len(round_data)} matches")
    
    # Use the same features as training (exclude rid, mid)
    feature_cols = [col for col in round_data.columns if col not in ['rid', 'mid']]
    x_features = round_data[feature_cols]
    
    # Make predictions
    predictions = model.predict(x_features)
    probabilities = model.predict_proba(x_features)
    
    # Print results
    print("\n" + "="*60)
    print(f"ROUND {round_num} PREDICTIONS")
    print("="*60)
    
    for i, (idx, row) in enumerate(round_data.iterrows()):
        home_win_prob = probabilities[i] if len(probabilities.shape) == 1 else probabilities[i, 1]
        away_win_prob = 1 - home_win_prob
        prediction = "HOME" if predictions[i] == 1 else "AWAY"
        confidence = max(home_win_prob, away_win_prob)
        
        print(f"\nMatch {row['mid']}:")
        print(f"  Home Win: {home_win_prob:.1%}")
        print(f"  Away Win: {away_win_prob:.1%}")
        print(f"  Prediction: {prediction} ({confidence:.1%} confidence)")
    
    print("\n" + "="*60)
    return predictions, probabilities

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict AFL round outcomes")
    parser.add_argument("--round", type=int, help="Round number to predict (default: latest)")
    
    args = parser.parse_args()
    
    try:
        predict_round(args.round)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()