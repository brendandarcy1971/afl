"""Model training pipeline."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

from src.models.logistic_model import LogisticModelL1
from src.models.model_utils import ModelEvaluator
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY


class TrainingPipeline:
    """Orchestrate model training pipeline."""
    
    def __init__(self):
        self.settings = Settings()
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(drop='first', sparse_output=False)
        self.model = None
        self.evaluator = ModelEvaluator()
    
    def load_data(self):
        """Load feature and target data."""
        print("Loading data...")
        x = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "xdf.parquet")
        y = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "ydf.parquet")
        
        # Filter for matches after a certain point (for model stability)
        x = x[x['mid'] > 300]
        y = y[y['mid'] > 300]
        
        return x, y
    
    def prepare_features(self, x: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for modeling."""
        print("Preparing features...")
        
        # Extract continuous and binary features
        x_cont = x[FEATURE_CONTINUOUS].fillna(0)
        x_bin = x[FEATURE_BINARY].fillna(0).astype(int)
        
        # Scale continuous features
        x_cont_scaled = self.scaler.fit_transform(x_cont)
        x_cont_scaled_df = pd.DataFrame(x_cont_scaled, columns=FEATURE_CONTINUOUS)
        
        # Bin continuous features
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        
        x_final = pd.concat([x_cont_scaled_df, x_bin.reset_index(drop=True)], axis=1)
        
        for col in FEATURE_CONTINUOUS:
            x_final[f'{col}_binned'] = pd.cut(
                x_final[col], 
                bins=custom_bins, 
                labels=bin_labels
            )
        
        # One-hot encode binned features
        binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
        x_binned_encoded = self.ohe.fit_transform(x_final[binned_cols])
        binned_feature_names = self.ohe.get_feature_names_out(binned_cols)
        
        X_binned_df = pd.DataFrame(
            x_binned_encoded, 
            columns=binned_feature_names, 
            index=x_final.index
        )
        
        # Combine with binary features
        X = pd.concat([X_binned_df, x_final['away_team_travel']], axis=1)
        
        return X
    
    def train_model(self, X: pd.DataFrame, y: np.ndarray):
        """Train the logistic regression model."""
        print("Training model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.settings.TEST_SIZE, 
            stratify=y, 
            random_state=self.settings.RANDOM_STATE
        )
        
        print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
        
        # Create pipeline with polynomial features
        self.model = make_pipeline(
            PolynomialFeatures(degree=1, include_bias=True),
            LogisticModelL1(
                eta=0.001, 
                batch_size=500, 
                tau_max=1000, 
                random_state=self.settings.RANDOM_STATE, 
                l1=0.0
            )
        )
        
        # Train model
        self.model.fit(X_train.values, y_train)
        
        # Evaluate on test set
        print("\nEvaluating model...")
        metrics = self.evaluator.evaluate(
            self.model, 
            X_test.values, 
            y_test,
            X_train.values,
            y_train
        )
        
        # Save test predictions for lift chart
        test_predictions = {
            'y_true': y_test.tolist(),
            'y_prob': self.model.predict_proba(X_test.values).tolist(),
            'y_pred': self.model.predict(X_test.values).tolist()
        }
        
        # Save test predictions to file
        import json
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / "test_predictions.json"
        with open(test_pred_path, 'w') as f:
            json.dump(test_predictions, f)
        print(f"Test predictions saved to: {test_pred_path}")
        
        return self.model, metrics
    
    def save_model(self, model, metrics):
        """Save trained model and metrics."""
        import joblib
        
        model_path = self.settings.PROCESSED_VERSION_DIR / "model.pkl"
        joblib.dump(model, model_path)
        
        # Save metrics
        metrics_path = self.settings.PROCESSED_VERSION_DIR / "model_metrics.json"
        import json
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\nModel saved to: {model_path}")
        print(f"Metrics saved to: {metrics_path}")
    
    def run(self):
        """Run the complete training pipeline."""
        print("\n=== Starting Model Training Pipeline ===\n")
        
        # Load data
        x, y = self.load_data()
        
        # Prepare features
        X = self.prepare_features(x)
        
        # Extract target
        y_array = y['home_team_won'].fillna(False).astype(int).values
        
        print(f"\nFeature shape: {X.shape}")
        print(f"Target shape: {y_array.shape}")
        
        # Train model
        model, metrics = self.train_model(X, y_array)
        
        # Save model
        self.save_model(model, metrics)
        
        print("\n=== Training Pipeline Complete ===")
        
        return model, metrics


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    model, metrics = pipeline.run()