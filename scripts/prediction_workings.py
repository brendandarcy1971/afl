#!/usr/bin/env python3
"""
Simple AFL Prediction Script - Shows Mathematical Workings
Demonstrates how weights and feature values combine to produce final prediction.
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
os.chdir(project_root)

from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY
from config.mappings import team_cities, venue_cities, needs_travel
from sklearn.impute import SimpleImputer

class PredictionWorkings:
    """Show mathematical workings for AFL predictions."""
    
    def __init__(self):
        self.settings = Settings()
        self.load_model_and_data()
        
    def load_model_and_data(self):
        """Load trained model and preprocessing components."""
        try:
            # Load model
            self.model = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'model.pkl')
            
            # Load one-hot encoder
            self.ohe = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'ohe.pkl')
            
            # Load imputer
            self.imputer = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'imputer.pkl')
            
            # Get logistic regression weights
            self.logistic_model = self.model.steps[-1][1]
            self.weights = self.logistic_model.coef_[0] if len(self.logistic_model.coef_.shape) > 1 else self.logistic_model.coef_
            
            # Get feature names
            binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
            encoded_feature_names = self.ohe.get_feature_names_out(binned_cols)
            self.feature_names = ['bias'] + list(encoded_feature_names) + ['away_team_travel']
            
            print("✅ Model and preprocessing components loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def get_team_stats(self, team_name: str):
        """Get recent team performance stats (placeholder - would need actual implementation)."""
        # This would normally fetch real team stats from the database
        # For demonstration, using sample values
        return {
            'net_fantasy6': np.random.normal(0, 15),
            'net_disposal6': np.random.normal(0, 5),
            'net_inexperience': np.random.normal(0, 3),
            'net_team_won': np.random.normal(0, 2),
            'net_team_margin': np.random.normal(0, 50),
            'net_team_more_shots': np.random.normal(0, 2),
            'net_team_shot_margin': np.random.normal(0, 10)
        }
    
    def prepare_features(self, home_team: str, away_team: str, venue: str):
        """Prepare features for prediction."""
        # Get team stats (in practice, this would query actual recent performance)
        home_stats = self.get_team_stats(home_team)
        away_stats = self.get_team_stats(away_team)
        
        # Calculate differentials
        features = {}
        for stat in FEATURE_CONTINUOUS:
            features[stat] = home_stats[stat] - away_stats[stat]
        
        # Travel feature
        features['away_team_travel'] = 1 if needs_travel.get(away_team, {}).get(venue, False) else 0
        
        return features, home_stats, away_stats
    
    def bin_and_encode_features(self, features):
        """Apply binning and one-hot encoding to features."""
        # Create dataframe
        df = pd.DataFrame([features])
        
        # Apply imputation (though not needed for single prediction)
        df[FEATURE_CONTINUOUS] = self.imputer.transform(df[FEATURE_CONTINUOUS])
        
        # Bin continuous features
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        
        binned_features = {}
        for col in FEATURE_CONTINUOUS:
            value = df[col].iloc[0]
            binned_cat = pd.cut([value], bins=custom_bins, labels=bin_labels)[0]
            binned_features[f'{col}_binned'] = binned_cat
            df[f'{col}_binned'] = binned_cat
        
        # One-hot encode
        binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
        encoded = self.ohe.transform(df[binned_cols])
        
        # Create final feature vector: [1, encoded_features, travel]
        feature_vector = np.concatenate([[1], encoded.flatten(), [features['away_team_travel']]])
        
        return feature_vector, binned_features
    
    def predict_with_workings(self, home_team: str, away_team: str, venue: str):
        """Make prediction and show mathematical workings."""
        print("="*80)
        print(f"🏈 AFL PREDICTION WORKINGS")
        print("="*80)
        print(f"Match: {home_team} vs {away_team} at {venue}")
        print()
        
        # Get features
        features, home_stats, away_stats = self.prepare_features(home_team, away_team, venue)
        
        # Show raw differentials
        print("📊 RAW FEATURE DIFFERENTIALS (Home - Away):")
        print("-"*50)
        for feature, value in features.items():
            if feature != 'away_team_travel':
                print(f"  {feature:<25}: {value:>8.2f}")
        print(f"  {'away_team_travel':<25}: {features['away_team_travel']:>8.0f}")
        print()
        
        # Bin and encode
        feature_vector, binned_features = self.bin_and_encode_features(features)
        
        # Show binned categories
        print("📦 BINNED CATEGORIES:")
        print("-"*30)
        for feature, category in binned_features.items():
            original_feature = feature.replace('_binned', '')
            value = features[original_feature]
            print(f"  {original_feature:<25}: {value:>8.2f} → {category}")
        print()
        
        # Calculate linear combination w^T * x
        print("⚖️  WEIGHT × FEATURE CALCULATIONS:")
        print("-"*70)
        print(f"{'Feature':<35} {'Value':<8} {'Weight':<10} {'Contribution':<12}")
        print("-"*70)
        
        linear_sum = 0
        for i, (name, value, weight) in enumerate(zip(self.feature_names, feature_vector, self.weights)):
            contribution = weight * value
            linear_sum += contribution
            
            # Only show non-zero contributions for clarity
            if abs(contribution) > 1e-6:
                print(f"{name:<35} {value:<8.0f} {weight:<10.4f} {contribution:<12.6f}")
        
        print("-"*70)
        print(f"{'LINEAR SUM (w^T * x)':<54}: {linear_sum:<12.6f}")
        print()
        
        # Apply sigmoid function
        probability = 1 / (1 + np.exp(-linear_sum))
        
        print("🧮 SIGMOID TRANSFORMATION:")
        print("-"*40)
        print(f"P(Home Win) = σ(w^T * x)")
        print(f"            = 1 / (1 + e^(-{linear_sum:.6f}))")
        print(f"            = 1 / (1 + {np.exp(-linear_sum):.6f})")
        print(f"            = {probability:.6f}")
        print()
        
        # Final prediction
        predicted_winner = home_team if probability >= 0.5 else away_team
        confidence = abs(probability - 0.5) * 2  # Convert to 0-1 scale
        
        print("🏆 FINAL PREDICTION:")
        print("-"*30)
        print(f"Home Win Probability: {probability:.1%}")
        print(f"Away Win Probability: {1-probability:.1%}")
        print(f"Predicted Winner:     {predicted_winner}")
        print(f"Confidence:           {confidence:.1%}")
        
        return {
            'home_team': home_team,
            'away_team': away_team,
            'venue': venue,
            'home_win_prob': probability,
            'away_win_prob': 1 - probability,
            'predicted_winner': predicted_winner,
            'confidence': confidence,
            'linear_sum': linear_sum,
            'feature_vector': feature_vector,
            'weights': self.weights,
            'features': features,
            'binned_features': binned_features
        }

def main():
    """Run prediction workings demo."""
    predictor = PredictionWorkings()
    
    # Example prediction
    result = predictor.predict_with_workings("Carlton", "Essendon", "M.C.G.")
    
if __name__ == "__main__":
    main()