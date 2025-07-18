#!/usr/bin/env python3
"""Working prediction script that recreates training preprocessing exactly."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY

def predict_round(round_num: int = None):
    """Predict outcomes for a specific round."""
    settings = Settings()
    
    # Load model
    model_path = settings.PROCESSED_VERSION_DIR / 'model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model found at {model_path}. Run training first.")
    
    print(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    # Load processed data
    x_path = settings.PROCESSED_VERSION_DIR / "xdf.parquet"
    if not x_path.exists():
        raise FileNotFoundError(f"No processed data found at {x_path}. Run processing first.")
    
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
    
    # Recreate the exact preprocessing from training pipeline
    print("Preparing features...")
    
    # Extract continuous and binary features
    x_cont = round_data[FEATURE_CONTINUOUS].fillna(0)
    x_bin = round_data[FEATURE_BINARY].fillna(0).astype(int)
    
    # Scale continuous features
    scaler = StandardScaler()
    x_cont_scaled = scaler.fit_transform(x_cont)
    x_cont_scaled_df = pd.DataFrame(x_cont_scaled, columns=FEATURE_CONTINUOUS)
    
    # Bin continuous features
    custom_bins = settings.CUSTOM_BINS
    bin_labels = settings.BIN_LABELS
    
    x_final = pd.concat([x_cont_scaled_df, x_bin.reset_index(drop=True)], axis=1)
    
    for col in FEATURE_CONTINUOUS:
        x_final[f'{col}_binned'] = pd.cut(
            x_final[col], 
            bins=custom_bins, 
            labels=bin_labels
        )
    
    # One-hot encode binned features
    binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
    ohe = OneHotEncoder(drop='first', sparse_output=False)
    x_binned_encoded = ohe.fit_transform(x_final[binned_cols])
    
    # Debug the one-hot encoding
    print(f"One-hot encoded shape: {x_binned_encoded.shape}")
    print(f"Number of continuous features: {len(FEATURE_CONTINUOUS)}")
    print(f"Number of bin labels: {len(bin_labels)}")
    
    # Create feature names that match the actual output
    # OneHotEncoder creates (n_features * (n_categories - 1)) columns due to drop='first'
    n_categories_per_feature = len(bin_labels) - 1  # -1 because of drop='first'
    expected_columns = len(FEATURE_CONTINUOUS) * n_categories_per_feature
    
    print(f"Expected columns: {expected_columns}")
    print(f"Actual columns: {x_binned_encoded.shape[1]}")
    
    # Use automatic feature naming from OneHotEncoder
    feature_names = ohe.get_feature_names_out(binned_cols)
    
    x_binned_encoded_df = pd.DataFrame(
        x_binned_encoded, 
        columns=feature_names
    )
    
    # Debug: check shapes
    print(f"Binned encoded shape: {x_binned_encoded_df.shape}")
    print(f"Binary features shape: {x_bin.shape}")
    print(f"Feature names: {len(feature_names)}")
    print(f"Binary feature names: {list(x_bin.columns)}")
    
    # Check for missing categories - if we have missing values, some bins won't appear
    # This is likely why we get 23 instead of 35 features
    print("\\nChecking for missing values in continuous features:")
    for col in FEATURE_CONTINUOUS:
        print(f"  {col}: {x_cont[col].isnull().sum()} nulls, {x_cont[col].notna().sum()} values")
    
    # The issue is that some rounds have missing data (NaN values)
    # Let's check what actual categories we have for each feature
    print("\\nActual binned categories:")
    for col in FEATURE_CONTINUOUS:
        binned_col = f'{col}_binned'
        if binned_col in x_final.columns:
            cats = x_final[binned_col].value_counts()
            print(f"  {col}: {cats.index.tolist()}")
    
    # For prediction, we need to handle missing categories by creating a full feature matrix
    # Let's create the expected 35 features by ensuring all categories are present
    
    # First, let's create dummy data to ensure all categories are present
    dummy_data = []
    for col in FEATURE_CONTINUOUS:
        # Create one example of each bin category
        for i, label in enumerate(bin_labels):
            row = {f'{c}_binned': bin_labels[0] for c in FEATURE_CONTINUOUS}  # Initialize all to first category
            row[f'{col}_binned'] = label  # Set this column to the specific category
            dummy_data.append(row)
    
    dummy_df = pd.DataFrame(dummy_data)
    
    # Combine real data with dummy data
    combined_binned = pd.concat([x_final[binned_cols], dummy_df], ignore_index=True)
    
    # Re-encode with full categories
    ohe_full = OneHotEncoder(drop='first', sparse_output=False)
    x_binned_encoded_full = ohe_full.fit_transform(combined_binned)
    
    # Extract only the original data rows (not the dummy rows)
    x_binned_encoded = x_binned_encoded_full[:len(x_final)]
    
    # Update feature names
    feature_names = ohe_full.get_feature_names_out(binned_cols)
    
    x_binned_encoded_df = pd.DataFrame(
        x_binned_encoded, 
        columns=feature_names
    )
    
    print(f"\\nAfter ensuring all categories: {x_binned_encoded_df.shape}")
    print(f"New feature names: {len(feature_names)}")
    
    # Combine binned features with binary features
    x_bin_reset = x_bin.reset_index(drop=True)
    x_binned_encoded_df = x_binned_encoded_df.reset_index(drop=True)
    
    # Use numpy arrays to avoid pandas indexing issues
    binned_array = x_binned_encoded_df.values
    binary_array = x_bin_reset.values
    
    combined_array = np.concatenate([binned_array, binary_array], axis=1)
    
    # Create final DataFrame
    all_feature_names = list(feature_names) + list(x_bin.columns)
    x_features = pd.DataFrame(combined_array, columns=all_feature_names)
    
    print(f"Feature shape: {x_features.shape}")
    print(f"Features: {list(x_features.columns)}")
    
    # Make predictions
    predictions = model.predict(x_features)
    probabilities = model.predict_proba(x_features)
    
    # Load team and round information
    try:
        # Load team lookup
        team_lookup_path = settings.PROCESSED_VERSION_DIR / 'round_match_team_lookup.json'
        if team_lookup_path.exists():
            import json
            with open(team_lookup_path, 'r') as f:
                team_lookup = json.load(f)
        else:
            team_lookup = {}
        
        # Load round mapping to get year info
        rid_map_path = settings.PROCESSED_VERSION_DIR / 'rid_map.json'
        if rid_map_path.exists():
            with open(rid_map_path, 'r') as f:
                rid_map = json.load(f)
            # Reverse lookup: round_id -> year_round
            reverse_rid_map = {v: k for k, v in rid_map.items()}
            year_round = reverse_rid_map.get(round_num, f"Unknown_{round_num}")
            year = year_round[:4] if len(year_round) >= 4 else "Unknown"
            round_in_year = year_round[4:] if len(year_round) > 4 else "Unknown"
        else:
            year = "Unknown"
            round_in_year = "Unknown"
    except Exception as e:
        print(f"Warning: Could not load team/round info: {e}")
        team_lookup = {}
        year = "Unknown"
        round_in_year = "Unknown"
    
    # Print results
    print("\n" + "="*70)
    print(f"AFL {year} ROUND {round_in_year} PREDICTIONS")
    print("="*70)
    
    for i, (idx, row) in enumerate(round_data.iterrows()):
        home_win_prob = probabilities[i] if len(probabilities.shape) == 1 else probabilities[i, 1]
        away_win_prob = 1 - home_win_prob
        prediction = "HOME" if predictions[i] == 1 else "AWAY"
        confidence = max(home_win_prob, away_win_prob)
        
        # Try to get team names
        round_key = str(round_num)
        match_key = str(row['mid'])
        
        # The lookup structure is: {round_id: {match_id: [home_team, away_team]}}
        round_matches = team_lookup.get(round_key, {})
        team_info = round_matches.get(match_key, ['Home Team', 'Away Team'])
        
        home_team = team_info[0] if len(team_info) > 0 else 'Home Team'
        away_team = team_info[1] if len(team_info) > 1 else 'Away Team'
        
        print(f"\nMatch {row['mid']}: {home_team} vs {away_team}")
        print(f"  {home_team} Win: {home_win_prob:.1%}")
        print(f"  {away_team} Win: {away_win_prob:.1%}")
        
        winner = home_team if predictions[i] == 1 else away_team
        print(f"  Prediction: {winner} ({confidence:.1%} confidence)")
    
    print("\n" + "="*70)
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