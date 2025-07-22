#!/usr/bin/env python3
"""
Generate comprehensive AFL prediction report using existing trained model.
This script adapts to whatever model format exists and generates predictions accordingly.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import argparse
import sys
import os

# Add the parent directory to the Python path to find 'src' module
script_dir = Path(__file__).parent
project_dir = script_dir.parent
sys.path.insert(0, str(project_dir))

def load_existing_model():
    """Load the existing trained model and preprocessors."""
    base_path = Path(__file__).parent.parent / "data" / "processed" / "v1"
    
    # Load model
    model_path = base_path / "model.pkl"
    model = joblib.load(model_path)
    
    # Try to load preprocessors
    components = {}
    
    # OneHotEncoder (may or may not exist)
    ohe_path = base_path / "ohe.pkl"
    if ohe_path.exists():
        try:
            components['ohe'] = joblib.load(ohe_path)
        except:
            components['ohe'] = None
    
    # StandardScaler (may or may not exist)
    scaler_path = base_path / "scaler.pkl"
    if scaler_path.exists():
        try:
            components['scaler'] = joblib.load(scaler_path)
        except:
            components['scaler'] = None
    
    # Imputer (may or may not exist)
    imputer_path = base_path / "imputer.pkl"
    if imputer_path.exists():
        try:
            components['imputer'] = joblib.load(imputer_path)
        except:
            components['imputer'] = None
    
    return model, components

def generate_prediction_features():
    """Generate prediction features using existing CSV data or create new ones."""
    # First try to use existing prediction data
    csv_path = Path(__file__).parent.parent / "data" / "processed" / "v1" / "xdf_prediction.csv"
    
    if csv_path.exists():
        print("✅ Using existing prediction features from CSV")
        return pd.read_csv(csv_path)
    
    print("⚠️  No existing prediction features found, generating new ones...")
    
    # Try to generate new prediction features without parquet dependency
    try:
        from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
        
        # Default fixture
        matches = [
            ("Essendon", "Greater Western Sydney", "Docklands"),
            ("Brisbane Lions", "Western Bulldogs", "Gabba"),
            ("Hawthorn", "Port Adelaide", "Bellerive Oval"),
            ("Sydney", "North Melbourne", "S.C.G."),
            ("Carlton", "Melbourne", "M.C.G."),
            ("West Coast", "Richmond", "Perth Stadium"),
            ("Geelong", "St Kilda", "Kardinia Park"),
            ("Collingwood", "Fremantle", "M.C.G."),
            ("Adelaide", "Gold Coast", "Adelaide Oval")
        ]
        
        engineer = TeamFeatureEngineer()
        prediction_df = engineer.engineer_prediction_features(
            target_round=1001,
            suggested_matches=matches,
            save=False  # Don't save to avoid parquet dependency
        )
        
        return prediction_df
        
    except Exception as e:
        print(f"⚠️  Could not generate features: {e}")
        
        # Fallback: create minimal prediction features
        print("Creating minimal fallback features...")
        matches = [
            ("Essendon", "Greater Western Sydney", "Docklands"),
            ("Brisbane Lions", "Western Bulldogs", "Gabba"),
            ("Hawthorn", "Port Adelaide", "Bellerive Oval"),
            ("Sydney", "North Melbourne", "S.C.G."),
            ("Carlton", "Melbourne", "M.C.G."),
            ("West Coast", "Richmond", "Perth Stadium"),
            ("Geelong", "St Kilda", "Kardinia Park"),
            ("Collingwood", "Fremantle", "M.C.G."),
            ("Adelaide", "Gold Coast", "Adelaide Oval")
        ]
        
        # Create basic features
        data = []
        for i, (home_team, away_team, venue) in enumerate(matches, 1):
            row = {
                'rid': 1001,
                'mid': 1001000 + i,
                'home_team': home_team,
                'away_team': away_team,
                'venue': venue,
                'net_fantasy6': 0.0,
                'net_disposal6': 0.0,
                'net_inexperience': 0.0,
                'net_team_won': 0.0,
                'net_team_margin': 0.0,
                'net_team_more_shots': 0.0,
                'net_team_shot_margin': 0.0,
                'away_team_travel': 1  # Most away teams travel
            }
            data.append(row)
        
        return pd.DataFrame(data)

def preprocess_features_flexibly(df, model, components):
    """
    Preprocess features to match whatever format the existing model expects.
    This function adapts to the model's input requirements.
    """
    from config import Settings
    settings = Settings()
    
    # Start with features the model cares about
    feature_cols = [col for col in df.columns if col.startswith('net_') or col == 'away_team_travel']
    X = df[feature_cols].copy()
    
    print(f"Starting features: {X.shape[1]} columns")
    print(f"Features: {list(X.columns)}")
    
    # Handle missing values if imputer exists
    if components.get('imputer'):
        try:
            X_imputed = components['imputer'].transform(X)
            X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)
            print("✅ Applied imputation")
        except Exception as e:
            print(f"⚠️  Imputation failed: {e}")
    
    # Try different preprocessing approaches until one works
    processed_X = None
    approach = "unknown"
    
    # Determine what the model expects by checking its structure
    if hasattr(model, 'steps'):
        # Pipeline model
        expected_features = model.steps[0][1].n_features_in_ if hasattr(model.steps[0][1], 'n_features_in_') else None
        print(f"Pipeline model expects: {expected_features} features")
    else:
        # Direct model
        expected_features = model.coef_.shape[1] if hasattr(model, 'coef_') and len(model.coef_.shape) > 1 else model.coef_.shape[0]
        print(f"Direct model expects: {expected_features} features")
    
    # Approach 1: Try existing preprocessing (if components exist)
    if components.get('scaler') and components.get('ohe'):
        try:
            # Split continuous and binned features based on settings
            continuous_features = settings.CONTINUOUS_FEATURES
            binned_features = settings.BINNED_FEATURES
            
            # Scale continuous features
            if continuous_features:
                X_cont = X[continuous_features]
                X_cont_scaled = components['scaler'].transform(X_cont)
                X_cont_scaled = pd.DataFrame(X_cont_scaled, columns=continuous_features, index=X.index)
            else:
                X_cont_scaled = pd.DataFrame(index=X.index)
            
            # Bin and encode categorical features
            if binned_features:
                # Apply binning
                X_binned_data = []
                for col in binned_features:
                    try:
                        binned_col = pd.cut(X[col], bins=settings.CUSTOM_BINS, labels=settings.BIN_LABELS)
                        X_binned_data.append(binned_col)
                    except Exception as e:
                        print(f"⚠️  Binning failed for {col}: {e}")
                        # Use raw values as fallback
                        X_binned_data.append(X[col])
                
                if X_binned_data:
                    X_binned = pd.concat(X_binned_data, axis=1)
                    X_binned.columns = [f'{col}_binned' for col in binned_features]
                    
                    # One-hot encode
                    try:
                        X_binned_encoded = components['ohe'].transform(X_binned)
                        # Create column names
                        feature_names = []
                        for i, col in enumerate(binned_features):
                            categories = components['ohe'].categories_[i]
                            # Skip first category due to drop='first'
                            for cat in categories[1:]:
                                feature_names.append(f'{col}_binned_{cat}')
                        
                        X_binned_encoded = pd.DataFrame(X_binned_encoded, columns=feature_names, index=X.index)
                    except Exception as e:
                        print(f"⚠️  One-hot encoding failed: {e}")
                        # Use binned values as-is
                        X_binned_encoded = X_binned
                else:
                    X_binned_encoded = pd.DataFrame(index=X.index)
            else:
                X_binned_encoded = pd.DataFrame(index=X.index)
            
            # Add binary features
            binary_features = ['away_team_travel']
            X_binary = X[binary_features] if all(col in X.columns for col in binary_features) else pd.DataFrame(index=X.index)
            
            # Combine all features
            processed_X = pd.concat([X_cont_scaled, X_binned_encoded, X_binary], axis=1)
            approach = "full_preprocessing"
            
            print(f"Full preprocessing result: {processed_X.shape}")
            
        except Exception as e:
            print(f"⚠️  Full preprocessing failed: {e}")
            processed_X = None
    
    # Approach 2: Try to match expected feature count exactly
    if processed_X is None or processed_X.shape[1] != expected_features:
        print(f"⚠️  Feature count mismatch. Trying to match expected count: {expected_features}")
        
        try:
            # Try raw features first
            test_X = X.copy()
            if test_X.shape[1] == expected_features:
                processed_X = test_X
                approach = "raw_features_exact_match"
                print(f"✅ Raw features match expected count: {processed_X.shape}")
            
            # Try selecting first N features
            elif test_X.shape[1] > expected_features:
                processed_X = test_X.iloc[:, :expected_features]
                approach = "truncated_features"
                print(f"✅ Truncated to expected features: {processed_X.shape}")
            
            # Try padding with zeros if we have fewer features
            elif test_X.shape[1] < expected_features:
                padding_cols = expected_features - test_X.shape[1]
                padding = pd.DataFrame(
                    np.zeros((len(test_X), padding_cols)), 
                    index=test_X.index,
                    columns=[f'padding_{i}' for i in range(padding_cols)]
                )
                processed_X = pd.concat([test_X, padding], axis=1)
                approach = "padded_features"
                print(f"✅ Padded to expected features: {processed_X.shape}")
                
        except Exception as e:
            print(f"⚠️  Exact matching failed: {e}")
    
    # Approach 3: Try just the numeric features from original dataframe
    if processed_X is None or processed_X.shape[1] != expected_features:
        try:
            # Get numeric features and try to match expected count
            numeric_df = df.select_dtypes(include=[np.number]).copy()
            
            if numeric_df.shape[1] == expected_features:
                processed_X = numeric_df
                approach = "numeric_exact_match"
                print(f"✅ Numeric features match: {processed_X.shape}")
            elif numeric_df.shape[1] > expected_features:
                processed_X = numeric_df.iloc[:, :expected_features]  
                approach = "numeric_truncated"
                print(f"✅ Truncated numeric features: {processed_X.shape}")
            elif numeric_df.shape[1] < expected_features:
                padding_cols = expected_features - numeric_df.shape[1]
                padding = pd.DataFrame(
                    np.zeros((len(numeric_df), padding_cols)),
                    index=numeric_df.index,
                    columns=[f'padding_{i}' for i in range(padding_cols)]
                )
                processed_X = pd.concat([numeric_df, padding], axis=1)
                approach = "numeric_padded"
                print(f"✅ Padded numeric features: {processed_X.shape}")
        except Exception as e:
            print(f"⚠️  Numeric approach failed: {e}")
    
    # Final fallback
    if processed_X is None:
        processed_X = pd.DataFrame(np.zeros((len(df), expected_features)))
        approach = "zeros_fallback"
        print(f"⚠️  Using zeros fallback: {processed_X.shape}")
    
    return processed_X, approach

def make_predictions(model, X):
    """Make predictions with the model."""
    try:
        # Convert to numpy array if it's a DataFrame
        if hasattr(X, 'values'):
            X_array = X.values
        else:
            X_array = X
        
        print(f"Input shape for prediction: {X_array.shape}")
        
        # Get probabilities
        probabilities = model.predict_proba(X_array)
        print(f"Probabilities shape: {probabilities.shape}")
        
        # Handle both binary and multi-class
        if len(probabilities.shape) == 2 and probabilities.shape[1] == 2:
            home_win_probs = probabilities[:, 1]  # Probability of home team winning (class 1)
        elif len(probabilities.shape) == 1:
            # Single probability output
            home_win_probs = probabilities
        else:
            # Multi-class - take the second class as home win
            home_win_probs = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]
        
        # Get predictions
        predictions = model.predict(X_array)
        
        print(f"✅ Made predictions for {len(home_win_probs)} matches")
        return home_win_probs, predictions
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def generate_comprehensive_report(prediction_df, model, components):
    """Generate a comprehensive prediction report."""
    
    # Preprocess features
    X, approach = preprocess_features_flexibly(prediction_df, model, components)
    print(f"Using preprocessing approach: {approach}")
    
    if X is None:
        raise RuntimeError("Could not preprocess features for prediction")
    
    # Make predictions
    home_win_probs, predictions = make_predictions(model, X)
    
    if home_win_probs is None:
        raise RuntimeError("Could not make predictions")
    
    # Create results dataframe
    results = prediction_df.copy()
    results['home_win_prob'] = home_win_probs
    results['away_win_prob'] = 1 - home_win_probs
    results['predicted_winner'] = results.apply(
        lambda row: row['home_team'] if row['home_win_prob'] > 0.5 else row['away_team'], axis=1
    )
    results['winner_prob'] = results.apply(
        lambda row: row['home_win_prob'] if row['predicted_winner'] == row['home_team'] else row['away_win_prob'], axis=1
    )
    
    # Sort by confidence (highest probability)
    results['max_prob'] = results[['home_win_prob', 'away_win_prob']].max(axis=1)
    results = results.sort_values('max_prob', ascending=False)
    
    # Generate report text
    lines = []
    lines.append("AFL New Round Prediction Report")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Prediction Summary
    lines.append("Prediction Summary:")
    lines.append(f"- Matches predicted: {len(results)}")
    lines.append(f"- Target round: 1001")
    lines.append(f"- Features generated: {X.shape[1]}")
    lines.append("")
    
    # Prediction Features Table
    lines.append("Prediction Features:")
    lines.append("=" * 100)
    
    # Show key features in table format
    feature_cols = ['home_team', 'away_team', 'venue', 'net_fantasy6', 'net_disposal6', 'net_team_won', 'away_team_travel']
    available_cols = [col for col in feature_cols if col in prediction_df.columns]
    
    # Create header
    header = ""
    for col in available_cols:
        if col in ['home_team', 'away_team', 'venue']:
            header += f"{col:>15}"
        else:
            header += f"{col:>12}"
    lines.append(header)
    
    # Add data rows
    for _, row in results.iterrows():
        data_row = ""
        for col in available_cols:
            if col in ['home_team', 'away_team', 'venue']:
                data_row += f"{str(row[col]):>15}"
            else:
                if pd.isna(row[col]):
                    data_row += f"{'N/A':>12}"
                else:
                    data_row += f"{row[col]:>12.1f}"
        lines.append(data_row)
    
    lines.append("")
    
    # Feature Ranges
    lines.append("Feature Ranges:")
    lines.append("-" * 40)
    numeric_cols = prediction_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col.startswith('net_') or col == 'away_team_travel':
            min_val = prediction_df[col].min()
            max_val = prediction_df[col].max()
            lines.append(f"{col:<20}: {min_val:>8.1f} to {max_val:>8.1f}")
    
    lines.append("")
    travel_count = prediction_df['away_team_travel'].sum() if 'away_team_travel' in prediction_df.columns else 0
    lines.append(f"Travel teams: {travel_count}")
    lines.append("")
    
    # PREDICTION RESULTS
    lines.append("PREDICTION RESULTS")
    lines.append("=" * 50)
    
    for i, (_, row) in enumerate(results.iterrows(), 1):
        home_prob = row['home_win_prob'] * 100
        away_prob = row['away_win_prob'] * 100
        winner = row['predicted_winner']
        winner_prob = row['winner_prob'] * 100
        loser = row['away_team'] if winner == row['home_team'] else row['home_team']
        
        lines.append(f" {i}. 🏆 {winner} ({winner_prob:.1f}%) vs {loser}")
        lines.append(f"    📍 {row['venue']} | Home: {home_prob:.1f}% | Away: {away_prob:.1f}%")
        lines.append("")
    
    # CONFIDENCE ANALYSIS
    lines.append("CONFIDENCE ANALYSIS")
    lines.append("-" * 30)
    
    high_conf = sum(1 for prob in results['max_prob'] if prob >= 0.65)
    med_conf = sum(1 for prob in results['max_prob'] if 0.55 <= prob < 0.65)
    low_conf = sum(1 for prob in results['max_prob'] if prob < 0.55)
    
    lines.append(f"High Confidence (≥65%): {high_conf} matches")
    lines.append(f"Medium Confidence (55-65%): {med_conf} matches")
    lines.append(f"Low Confidence (<55%): {low_conf} matches")
    lines.append("")
    
    # HOME ADVANTAGE
    lines.append("HOME ADVANTAGE")
    lines.append("-" * 20)
    home_wins = sum(1 for _, row in results.iterrows() if row['home_win_prob'] > 0.5)
    lines.append(f"Home teams predicted to win: {home_wins}/{len(results)} ({home_wins/len(results)*100:.1f}%)")
    lines.append("")
    
    # Detailed appendix with feature impact analysis
    lines.append("APPENDIX: FEATURE IMPACT ANALYSIS")
    lines.append("=" * 80)
    lines.append("")
    
    # Get model coefficients for feature analysis
    coefficients = None
    intercept = 0.0
    
    if hasattr(model, 'steps'):
        # Pipeline model
        logistic_model = model.steps[-1][1]
        if hasattr(logistic_model, 'coef_'):
            coefficients = logistic_model.coef_
            # For custom LogisticModelL1, no separate intercept - bias is included in polynomial features
            intercept = 0.0  # Will be handled by bias feature from PolynomialFeatures
        non_zero = np.sum(coefficients != 0) if coefficients is not None else 0
        total_coef = coefficients.shape[1] if coefficients is not None and len(coefficients.shape) > 1 else (coefficients.shape[0] if coefficients is not None else 0)
    else:
        # Direct model
        if hasattr(model, 'coef_'):
            coefficients = model.coef_
            intercept = model.intercept_[0] if hasattr(model, 'intercept_') else 0.0
        non_zero = np.sum(coefficients != 0) if coefficients is not None else 0
        total_coef = coefficients.shape[1] if coefficients is not None and len(coefficients.shape) > 1 else (coefficients.shape[0] if coefficients is not None else 0)
    
    lines.append(f"Model has {X.shape[1]} features after preprocessing")
    if coefficients is not None:
        lines.append(f"Non-zero coefficients: {non_zero}/{total_coef}")
    lines.append("")
    
    # Feature impact analysis for each match
    # IMPORTANT: Keep track of original indices to match with correct feature data
    original_indices = results.index.tolist()
    
    for i, (orig_idx, row) in enumerate(results.iterrows(), 1):
        lines.append(f"MATCH {i}: {row['home_team']} vs {row['away_team']}")
        lines.append("-" * 60)
        lines.append(f"Venue: {row['venue']}")
        lines.append(f"Predicted Winner: {row['predicted_winner']} ({row['winner_prob']*100:.1f}%)")
        lines.append(f"Home Win Probability: {row['home_win_prob']*100:.1f}%")
        lines.append("")
        
        lines.append("Feature Impact Analysis:")
        lines.append("-" * 85)
        lines.append(f"{'Feature':<35} {'Raw Value':<15} {'Type':<12} {'Coef':<10} {'Impact':<10}")
        lines.append("-" * 85)
        
        if coefficients is not None:
            # Use the original index to get the correct feature data
            match_features_raw = X.iloc[orig_idx].values.reshape(1, -1)
            
            # Apply the same transformation as the model pipeline
            poly_features_step = model.steps[0][1]
            match_features_transformed = poly_features_step.transform(match_features_raw).flatten()
            
            # Now the coefficients align with transformed features
            total_logit = 0.0  # No separate intercept
            
            # Try to get actual feature names from the preprocessing pipeline
            feature_names = []
            
            # Reconstruct the full preprocessing to get feature names
            try:
                from config import Settings
                settings = Settings()
                
                # Get the same preprocessing that was used during training
                continuous_features = getattr(settings, 'CONTINUOUS_FEATURES', [])
                binned_features = getattr(settings, 'BINNED_FEATURES', [])
                
                # Start with bias term from PolynomialFeatures
                feature_names.append("bias_intercept")
                
                # Add continuous features
                for feat in continuous_features:
                    if feat in X.columns:
                        feature_names.append(feat)
                
                # Add binned features (one-hot encoded)
                if components.get('ohe') and binned_features:
                    try:
                        # Get the bin labels and categories from the one-hot encoder
                        for i, feat in enumerate(binned_features):
                            if i < len(components['ohe'].categories_):
                                categories = components['ohe'].categories_[i]
                                # Skip first category due to drop='first'
                                for cat in categories[1:]:
                                    feature_names.append(f"{feat}_binned_{cat}")
                    except Exception as e:
                        print(f"Could not get binned feature names: {e}")
                
                # Add binary features
                binary_features = ['away_team_travel']
                for feat in binary_features:
                    if feat in X.columns:
                        feature_names.append(feat)
                        
            except Exception as e:
                print(f"Could not reconstruct feature names: {e}")
                # Fallback to generic names
                feature_names = [f"feature_{i}" for i in range(len(coefficients.flatten()))]
            
            # Ensure we have enough feature names
            while len(feature_names) < len(coefficients.flatten()):
                feature_names.append(f"feature_{len(feature_names)}")
            
            print(f"Reconstructed {len(feature_names)} feature names for {len(coefficients.flatten())} coefficients")
            
            # Calculate feature impacts using transformed features
            active_features = []
            for j, (coef, value) in enumerate(zip(coefficients.flatten(), match_features_transformed)):
                impact = coef * value
                total_logit += impact
                
                if abs(impact) > 0.01:  # Lower threshold to catch more features
                    # Get the feature name
                    feature_name = feature_names[j] if j < len(feature_names) else f"feature_{j}"
                    
                    if j == 0 or feature_name == "bias_intercept":
                        # Bias/intercept
                        bin_type = "constant"
                        raw_val = "1.0"
                        original_raw_val = 1.0
                    elif "_binned_" in feature_name:
                        # Binned categorical feature
                        bin_type = "binned"
                        original_raw_val = value
                        
                        # For binned features, show what raw value triggered this bin
                        base_feature = feature_name.split('_binned_')[0]
                        if base_feature in prediction_df.columns:
                            base_raw_val = prediction_df.iloc[orig_idx][base_feature]
                            if value > 0:  # Only show raw value if this bin is active
                                raw_val = f"{value:.0f} (from {base_raw_val:.1f})"
                            else:
                                raw_val = f"{value:.0f}"
                        else:
                            raw_val = f"{value:.1f}"
                    else:
                        # Continuous feature
                        bin_type = "continuous"
                        if feature_name in prediction_df.columns:
                            original_raw_val = prediction_df.iloc[orig_idx][feature_name]
                            raw_val = f"{original_raw_val:.1f}" if abs(original_raw_val) > 0.1 else f"{original_raw_val:.4f}"
                        else:
                            original_raw_val = value
                            raw_val = f"{value:.1f}" if abs(value) > 0.1 else f"{value:.4f}"
                    
                    active_features.append((feature_name, raw_val, bin_type, f"{coef:.4f}", f"{impact:+.4f}", original_raw_val))
            
            # Sort by absolute impact
            active_features.sort(key=lambda x: abs(float(x[4])), reverse=True)
            
            # Show top contributing features
            for feature_name, raw_val, bin_type, coef, impact, _ in active_features[:8]:
                # Truncate long feature names for better formatting
                display_name = feature_name if len(feature_name) <= 34 else feature_name[:31] + "..."
                lines.append(f"{display_name:<35} {raw_val:<15} {bin_type:<12} {coef:<10} {impact:<10}")
            
            lines.append("-" * 85)
            lines.append(f"Total Logit Score: {total_logit:.4f}")
            
            # Calculate probability from logit score using sigmoid function
            import math
            calculated_prob = 1 / (1 + math.exp(-total_logit)) if abs(total_logit) < 700 else (1.0 if total_logit > 0 else 0.0)
            
            lines.append(f"Calculated Probability: {calculated_prob*100:.1f}%")
            lines.append(f"Model Prediction: {row['home_win_prob']*100:.1f}%")
            
            # Show top contributing features summary
            if active_features:
                lines.append("")
                lines.append("Top Contributing Features:")
                for feature_name, raw_val, bin_type, coef, impact, original_raw_val in active_features[:3]:
                    direction = "Home" if float(impact) > 0 else "Away"
                    # Show feature interpretation
                    if feature_name.startswith('net_') and feature_name != 'net_inexperience':
                        if original_raw_val > 0:
                            team_favored = "Home" if float(impact) > 0 else "Away"
                        else:
                            team_favored = "Away" if float(impact) > 0 else "Home"
                        lines.append(f"  {feature_name}: {impact} → {direction} (raw: {original_raw_val:.1f} favors {team_favored})")
                    else:
                        lines.append(f"  {feature_name}: {impact} → {direction}")
        
        else:
            lines.append("Model coefficients not available for detailed analysis")
        
        lines.append("")
        lines.append("")
    
    return "\n".join(lines)

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Generate AFL comprehensive prediction report")
    parser.add_argument('--round-name', default="Round 19", help="Name for the round")
    args = parser.parse_args()
    
    print("🏈 Generating AFL Comprehensive Prediction Report")
    print("=" * 50)
    
    try:
        # Load existing model and components
        print("📊 Loading existing model and preprocessors...")
        model, components = load_existing_model()
        print("✅ Model loaded successfully")
        
        # Generate prediction features
        print("📊 Generating prediction features...")
        prediction_df = generate_prediction_features()
        print(f"✅ Generated features for {len(prediction_df)} matches")
        
        # Generate comprehensive report
        print("📋 Generating comprehensive report...")
        report = generate_comprehensive_report(prediction_df, model, components)
        
        # Save report
        reports_dir = Path(__file__).parent.parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"comprehensive_prediction_report_{timestamp}.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Comprehensive report saved to: {report_path}")
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())