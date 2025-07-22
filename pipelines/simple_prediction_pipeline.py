#!/usr/bin/env python3
"""
Simple AFL Prediction Pipeline
Just loads model and makes predictions - no complex analysis.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Settings
from config import FEATURE_CONTINUOUS, FEATURE_BINARY
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer


class SimplePredictionPipeline:
    """Simple prediction pipeline that just loads model and predicts."""
    
    def __init__(self):
        self.settings = Settings()
        self.model = None
        self.ohe = None
        self.imputer = None
        self.scaler = None
        self.feature_engineer = TeamFeatureEngineer()
        
        # Validate feature configuration
        self.settings.validate_feature_config()
        
        self._load_model()
        self._load_preprocessors()
    
    def _load_model(self):
        """Load the trained model."""
        model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
        
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}")
        
        try:
            self.model = joblib.load(model_path)
            print(f"✅ Model loaded from {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    def _load_preprocessors(self):
        """Load the fitted preprocessors (OneHotEncoder, Imputer, and optionally Scaler)."""
        # Load OneHotEncoder (for binned features)
        if self.settings.BINNED_FEATURES:
            ohe_path = self.settings.PROCESSED_VERSION_DIR / 'ohe.pkl'
            if not ohe_path.exists():
                raise FileNotFoundError(f"OneHotEncoder not found at {ohe_path}")
            
            self.ohe = joblib.load(ohe_path)
            print(f"✅ OneHotEncoder loaded from {ohe_path}")
        
        # Load Imputer (always needed for continuous features)
        imputer_path = self.settings.PROCESSED_VERSION_DIR / 'imputer.pkl'
        if not imputer_path.exists():
            raise FileNotFoundError(f"Imputer not found at {imputer_path}")
        
        self.imputer = joblib.load(imputer_path)
        print(f"✅ Imputer loaded from {imputer_path}")
        
        # Load Scaler (if continuous features were scaled)
        if self.settings.CONTINUOUS_FEATURES and self.settings.SCALE_CONTINUOUS:
            scaler_path = self.settings.PROCESSED_VERSION_DIR / 'scaler.pkl'
            if not scaler_path.exists():
                raise FileNotFoundError(f"StandardScaler not found at {scaler_path}")
            
            self.scaler = joblib.load(scaler_path)
            print(f"✅ StandardScaler loaded from {scaler_path}")
    
    def _prepare_features(self, features_df):
        """Apply the same mixed feature preparation as training pipeline."""
        from config import FEATURE_CONTINUOUS, FEATURE_BINARY
        
        # Extract continuous and binary features  
        x_cont = features_df[FEATURE_CONTINUOUS]
        x_bin = features_df[FEATURE_BINARY].fillna(0).astype(int)
        
        # Apply mean imputation to continuous features (same as training)
        x_cont_imputed = pd.DataFrame(
            self.imputer.transform(x_cont),
            columns=FEATURE_CONTINUOUS,
            index=x_cont.index
        )
        
        # Split continuous features based on configuration
        continuous_features = self.settings.CONTINUOUS_FEATURES
        binned_features = self.settings.BINNED_FEATURES
        
        feature_components = []
        
        # Process continuous features (keep as-is, optionally scale)
        if continuous_features:
            x_continuous = x_cont_imputed[continuous_features]
            
            if self.settings.SCALE_CONTINUOUS and self.scaler:
                x_continuous_scaled = pd.DataFrame(
                    self.scaler.transform(x_continuous),
                    columns=continuous_features,
                    index=x_continuous.index
                )
                feature_components.append(x_continuous_scaled)
            else:
                feature_components.append(x_continuous)
        
        # Process binned features
        if binned_features and self.ohe:
            x_to_bin = x_cont_imputed[binned_features]
            custom_bins = self.settings.CUSTOM_BINS
            bin_labels = self.settings.BIN_LABELS
            
            # Apply binning to selected continuous features
            x_cont_with_bins = x_to_bin.copy()
            for col in binned_features:
                x_cont_with_bins[f'{col}_binned'] = pd.cut(
                    x_cont_with_bins[col], 
                    bins=custom_bins, 
                    labels=bin_labels
                )
            
            # One-hot encode binned features using fitted encoder
            binned_cols = [f'{col}_binned' for col in binned_features]
            x_binned_encoded = self.ohe.transform(x_cont_with_bins[binned_cols])
            
            # Get feature names from the fitted encoder
            binned_feature_names = self.ohe.get_feature_names_out(binned_cols)
            
            X_binned_df = pd.DataFrame(
                x_binned_encoded, 
                columns=binned_feature_names, 
                index=x_cont_with_bins.index
            )
            
            feature_components.append(X_binned_df)
        
        # Add binary features
        feature_components.append(x_bin)
        
        # Combine all feature types in the same order as training
        X = pd.concat(feature_components, axis=1)
        
        return X
    
    def predict_matches(self, matches, target_round=None, save_report=True):
        """
        Predict outcomes for a list of matches.
        
        Args:
            matches: List of (home_team, away_team, venue) tuples
            target_round: Round number to use for predictions (None = auto-detect latest + 1)
            save_report: Whether to generate and save detailed report
            
        Returns:
            dict with 'predictions' and 'features' DataFrames
        """
        if not self.model:
            raise RuntimeError("Model not loaded")
        
        # Auto-detect target round if not provided
        if target_round is None:
            import pandas as pd
            pldf_path = self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
            if not pldf_path.exists():
                raise FileNotFoundError(f"Player data not found at {pldf_path}")
            pldf = pd.read_parquet(pldf_path)
            latest_round = pldf['rid'].max()
            target_round = latest_round + 1
            print(f"🔍 Auto-detected latest round: {latest_round}, predicting round {target_round}")
        
        # Generate features for the matches
        print(f"📊 Generating features for {len(matches)} matches...")
        features_df = self.feature_engineer.engineer_prediction_features(
            target_round=target_round,
            suggested_matches=matches,
            save=False
        )
        
        if features_df.empty:
            raise RuntimeError("Failed to generate features")
        
        # Apply the same feature preparation as training pipeline
        print("🔧 Applying feature preprocessing...")
        X_processed = self._prepare_features(features_df)
        
        # Make predictions
        print("🔮 Making predictions...")
        y_proba = self.model.predict_proba(X_processed.values)
        
        # Handle both 1D and 2D probability arrays
        if y_proba.ndim == 1:
            home_win_probs = y_proba  # Already probability of home win
        else:
            home_win_probs = y_proba[:, 1]  # Probability of home win (class 1)
        
        away_win_probs = 1 - home_win_probs
        
        # Create results dataframe
        results = features_df[['home_team', 'away_team', 'venue']].copy()
        results['home_win_prob'] = home_win_probs
        results['away_win_prob'] = away_win_probs
        results['predicted_winner'] = np.where(home_win_probs > 0.5, 
                                              results['home_team'], 
                                              results['away_team'])
        results['confidence'] = np.maximum(home_win_probs, away_win_probs)
        
        return {
            'predictions': results,
            'features': features_df,
            'target_round': target_round
        }
    
    def format_predictions(self, predictions_df, round_name="Round"):
        """Format predictions into a readable summary."""
        if predictions_df.empty:
            return "No predictions available."
        
        # Sort by confidence (descending)
        sorted_preds = predictions_df.sort_values('confidence', ascending=False)
        
        lines = []
        lines.append(f"🏈 AFL {round_name} Predictions")
        lines.append("=" * 60)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Total Matches: {len(predictions_df)}")
        lines.append("")
        
        lines.append("📊 PREDICTIONS (by confidence)")
        lines.append("-" * 50)
        
        for i, (_, row) in enumerate(sorted_preds.iterrows(), 1):
            winner_emoji = "🏆" if row['predicted_winner'] == row['home_team'] else "🥈"
            loser = row['away_team'] if row['predicted_winner'] == row['home_team'] else row['home_team']
            
            lines.append(f"{i:2d}. {winner_emoji} {row['predicted_winner']} "
                        f"({row['confidence']:.1%}) vs {loser}")
            lines.append(f"    📍 {row['venue']} | "
                        f"Home: {row['home_win_prob']:.1%} | "
                        f"Away: {row['away_win_prob']:.1%}")
            lines.append("")
        
        return "\n".join(lines)
    
    def save_predictions(self, predictions_df, filename="predictions.csv"):
        """Save predictions to CSV file."""
        output_path = self.settings.PROCESSED_VERSION_DIR / filename
        predictions_df.to_csv(output_path, index=False)
        print(f"💾 Predictions saved to: {output_path}")
        return output_path
    
    def generate_prediction_report(self, predictions_df, features_df, round_name="Round", target_round=1001):
        """Generate comprehensive prediction report with features and results."""
        lines = []
        
        # Header
        lines.append(f"AFL {round_name} Prediction Report")
        lines.append("=" * 80)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        # Prediction Summary
        lines.append("Prediction Summary:")
        lines.append(f"- Matches predicted: {len(predictions_df)}")
        lines.append(f"- Target round: {target_round}")
        lines.append(f"- Features generated: {len(features_df.columns)}")
        lines.append("")
        
        # Prediction Features table
        lines.append("Prediction Features:")
        lines.append("=" * 100)
        
        # Show key columns from features
        display_cols = ['home_team', 'away_team', 'venue', 'net_fantasy6', 
                       'net_disposal6', 'net_team_won', 'away_team_travel']
        
        # Format the feature table
        feature_display = features_df[display_cols].copy()
        # Round numeric columns for cleaner display
        numeric_cols = ['net_fantasy6', 'net_disposal6', 'net_team_won']
        for col in numeric_cols:
            if col in feature_display.columns:
                feature_display[col] = feature_display[col].round(1)
        
        lines.append(feature_display.to_string(index=False))
        lines.append("")
        
        # Feature Ranges
        lines.append("Feature Ranges:")
        lines.append("-" * 40)
        
        diff_columns = ['net_fantasy6', 'net_disposal6', 'net_inexperience', 'net_team_won', 
                       'net_team_margin', 'net_team_more_shots', 'net_team_shot_margin']
        
        for col in diff_columns:
            if col in features_df.columns:
                min_val = features_df[col].min()
                max_val = features_df[col].max()
                lines.append(f"{col:<20}: {min_val:>8.1f} to {max_val:>8.1f}")
        
        lines.append("")
        lines.append(f"Travel teams: {features_df['away_team_travel'].sum()}")
        lines.append("")
        
        # Prediction Results
        lines.append("PREDICTION RESULTS")
        lines.append("=" * 50)
        
        # Sort by confidence
        sorted_preds = predictions_df.sort_values('confidence', ascending=False)
        
        for i, (_, row) in enumerate(sorted_preds.iterrows(), 1):
            winner_emoji = "🏆" if row['predicted_winner'] == row['home_team'] else "🥈"
            loser = row['away_team'] if row['predicted_winner'] == row['home_team'] else row['home_team']
            
            lines.append(f"{i:2d}. {winner_emoji} {row['predicted_winner']} "
                        f"({row['confidence']:.1%}) vs {loser}")
            lines.append(f"    📍 {row['venue']} | "
                        f"Home: {row['home_win_prob']:.1%} | "
                        f"Away: {row['away_win_prob']:.1%}")
            lines.append("")
        
        # Confidence Analysis
        lines.append("CONFIDENCE ANALYSIS")
        lines.append("-" * 30)
        high_conf = sorted_preds[sorted_preds['confidence'] >= 0.65]
        med_conf = sorted_preds[(sorted_preds['confidence'] >= 0.55) & (sorted_preds['confidence'] < 0.65)]
        low_conf = sorted_preds[sorted_preds['confidence'] < 0.55]
        
        lines.append(f"High Confidence (≥65%): {len(high_conf)} matches")
        lines.append(f"Medium Confidence (55-65%): {len(med_conf)} matches")  
        lines.append(f"Low Confidence (<55%): {len(low_conf)} matches")
        lines.append("")
        
        # Home Advantage
        home_wins = (sorted_preds['predicted_winner'] == sorted_preds['home_team']).sum()
        lines.append("HOME ADVANTAGE")
        lines.append("-" * 20)
        lines.append(f"Home teams predicted to win: {home_wins}/{len(sorted_preds)} ({home_wins/len(sorted_preds):.1%})")
        lines.append("")
        
        # Add appendix with feature impact analysis
        appendix_content = self._generate_feature_impact_appendix(predictions_df, features_df)
        lines.extend(appendix_content)
        
        return "\n".join(lines)
    
    def save_report_to_file(self, report_content, filename_prefix="prediction_report"):
        """Save report to reports directory."""
        reports_dir = Path(__file__).parent.parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = reports_dir / f"{filename_prefix}_{timestamp}.txt"
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"📄 Report saved to: {file_path}")
        return str(file_path)
    
    def _generate_feature_impact_appendix(self, predictions_df, features_df):
        """Generate appendix showing feature impact analysis for each match."""
        lines = []
        lines.append("APPENDIX: FEATURE IMPACT ANALYSIS")
        lines.append("=" * 80)
        lines.append("")
        
        # Get model coefficients from the logistic regression
        if hasattr(self.model, 'named_steps'):
            # Pipeline with PolynomialFeatures + LogisticModelL1
            logistic_model = self.model.named_steps.get('logisticmodell1')
            if logistic_model and hasattr(logistic_model, 'coef_'):
                coefficients = logistic_model.coef_
                lines.append(f"Model has {len(coefficients)} features after preprocessing")
                lines.append(f"Non-zero coefficients: {np.count_nonzero(coefficients)}/{len(coefficients)}")
                lines.append("")
            else:
                lines.append("⚠️  Could not extract model coefficients for feature impact analysis")
                lines.append("")
                return lines
        else:
            lines.append("⚠️  Model structure not supported for feature impact analysis")
            lines.append("")
            return lines
        
        # Process each match
        for idx, (_, pred_row) in enumerate(predictions_df.iterrows()):
            feat_row = features_df.iloc[idx]
            
            lines.append(f"MATCH {idx + 1}: {pred_row['home_team']} vs {pred_row['away_team']}")
            lines.append("-" * 60)
            lines.append(f"Venue: {pred_row['venue']}")
            lines.append(f"Predicted Winner: {pred_row['predicted_winner']} ({pred_row['confidence']:.1%})")
            lines.append(f"Home Win Probability: {pred_row['home_win_prob']:.1%}")
            lines.append("")
            
            # Prepare features for this match using the same preprocessing
            try:
                match_features = self._prepare_features(features_df.iloc[[idx]])
                feature_values = match_features.iloc[0]
                
                # Apply PolynomialFeatures transformation (same as model training)
                poly_features = self.model.named_steps['polynomialfeatures']
                X_poly = poly_features.transform(feature_values.values.reshape(1, -1))[0]
                
                lines.append("Feature Impact Analysis:")
                lines.append("-" * 70)
                lines.append(f"{'Feature':<25} {'Scaled Value':<12} {'Bin/Type':<15} {'Coef':<10} {'Impact':<10}")
                lines.append("-" * 70)
                
                # Track total impact
                total_impact = 0
                significant_features = []
                
                # Get feature names from our preprocessing
                feature_names = feature_values.index.tolist()
                
                # Analyze significant impacts (skip bias term at index 0)
                for i in range(1, min(len(X_poly), len(coefficients))):
                    coef = coefficients[i]
                    feature_val = X_poly[i]
                    impact = coef * feature_val
                    total_impact += impact
                    
                    # Only show features with meaningful impact
                    if abs(impact) > 0.001:
                        # Try to map back to original feature
                        if i-1 < len(feature_names):  # -1 because poly adds bias at index 0
                            feat_name = feature_names[i-1]
                            
                            # Parse binned feature names
                            original_feat = None
                            bin_label = "active"
                            scaled_value = f"{feature_val:.3f}"
                            
                            from config import FEATURE_CONTINUOUS, FEATURE_BINARY
                            
                            # Check if it's a binned continuous feature
                            for base_feat in FEATURE_CONTINUOUS:
                                if feat_name.startswith(f"{base_feat}_binned_"):
                                    original_feat = base_feat
                                    bin_label = feat_name.replace(f"{base_feat}_binned_", "")
                                    break
                            
                            # Check if it's a binary feature
                            if not original_feat and feat_name in FEATURE_BINARY:
                                original_feat = feat_name
                                bin_label = "binary"
                                scaled_value = f"{feature_val:.0f}"
                            
                            # Check if it's a continuous feature (not binned)
                            if not original_feat and feat_name in FEATURE_CONTINUOUS:
                                original_feat = feat_name
                                bin_label = "continuous"
                            
                            # Display the feature
                            display_name = (original_feat or feat_name)[:23]
                            impact_str = f"{impact:+.4f}"
                            coef_str = f"{coef:.4f}"
                            
                            lines.append(f"{display_name:<25} {scaled_value:<12} {bin_label:<15} {coef_str:<10} {impact_str:<10}")
                            significant_features.append((display_name, impact))
                
                # Add bias term
                if len(coefficients) > 0:
                    bias_impact = coefficients[0]  # Bias coefficient
                    coef_str = f"{coefficients[0]:.4f}"
                    impact_str = f"{bias_impact:+.4f}"
                    lines.append(f"{'(bias/intercept)':<25} {'1.0':<12} {'constant':<15} {coef_str:<10} {impact_str:<10}")
                    total_impact += bias_impact
                
                # Summary
                lines.append("-" * 70)
                lines.append(f"Total Logit Score: {total_impact:.4f}")
                
                # Calculate probability manually
                probability = 1 / (1 + np.exp(-total_impact))
                lines.append(f"Calculated Probability: {probability:.1%}")
                lines.append(f"Model Prediction: {pred_row['home_win_prob']:.1%}")
                
                # Top contributing features
                if significant_features:
                    significant_features.sort(key=lambda x: abs(x[1]), reverse=True)
                    lines.append("")
                    lines.append("Top Contributing Features:")
                    for feat_name, impact in significant_features[:5]:
                        direction = "→ Home" if impact > 0 else "→ Away"
                        lines.append(f"  {feat_name}: {impact:+.4f} {direction}")
                
            except Exception as e:
                lines.append(f"⚠️  Could not analyze feature impacts for this match: {e}")
                import traceback
                lines.append(f"Error details: {traceback.format_exc()}")
            
            lines.append("")
            lines.append("")
        
        return lines


def predict_default_fixture():
    """Predict the default AFL fixture."""
    # Default AFL fixture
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
    
    # Initialize pipeline and make predictions
    pipeline = SimplePredictionPipeline()
    result = pipeline.predict_matches(matches)
    
    predictions = result['predictions']
    features = result['features']
    target_round = result['target_round']
    
    # Format and display results
    round_name = f"Round {target_round}"
    summary = pipeline.format_predictions(predictions, round_name)
    print(summary)
    
    # Generate detailed report
    report = pipeline.generate_prediction_report(predictions, features, round_name, target_round)
    
    # Save results
    pipeline.save_predictions(predictions, f"round_{target_round}_predictions.csv")
    pipeline.save_report_to_file(report, f"round_{target_round}_report")
    
    return predictions


if __name__ == "__main__":
    predict_default_fixture()