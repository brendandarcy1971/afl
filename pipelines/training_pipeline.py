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
from pipelines.cross_validation_pipeline import CrossValidationPipeline
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY


class TrainingPipeline:
    """Orchestrate model training pipeline."""
    
    def __init__(self, use_cross_validation: bool = False, cv_type: str = "stratified"):
        self.settings = Settings()
        self.scaler = StandardScaler()  # For continuous features
        self.ohe = OneHotEncoder(drop='first', sparse_output=False)  # For binned features
        self.model = None
        self.evaluator = ModelEvaluator()
        self.use_cross_validation = use_cross_validation
        self.cv_type = cv_type
        self.cv_results = None
        
        # Validate feature configuration on initialization
        self.settings.validate_feature_config()
    
    def load_data(self):
        """Load feature and target data."""
        print("Loading data...")
        x = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "xdf.parquet")
        y = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "ydf.parquet")
        
        # Filter for matches after a certain point (for model stability)
        # Ensure both have same index by using merge on mid
        x_filtered = x[x['mid'] > 300].reset_index(drop=True)
        y_filtered = y[y['mid'] > 300].reset_index(drop=True)
        
        # Verify they have the same rows
        print(f"X shape after filtering: {x_filtered.shape}")
        print(f"Y shape after filtering: {y_filtered.shape}")
        
        return x_filtered, y_filtered
    
    def prepare_features(self, x: pd.DataFrame) -> pd.DataFrame:
        """Prepare features with flexible continuous/binned configuration."""
        print("Preparing features with mixed continuous/binned approach...")
        
        # Extract all continuous and binary features
        x_cont = x[FEATURE_CONTINUOUS]
        x_bin = x[FEATURE_BINARY].fillna(0).astype(int)
        
        # Split continuous features based on configuration
        continuous_features = self.settings.CONTINUOUS_FEATURES
        binned_features = self.settings.BINNED_FEATURES
        
        print(f"Keeping {len(continuous_features)} features continuous: {continuous_features}")
        print(f"Binning {len(binned_features)} features: {binned_features}")
        
        feature_components = []
        
        # Process continuous features (keep as-is, optionally scale)
        if continuous_features:
            x_continuous = x_cont[continuous_features]
            
            if self.settings.SCALE_CONTINUOUS:
                print("Scaling continuous features...")
                x_continuous_scaled = pd.DataFrame(
                    self.scaler.fit_transform(x_continuous),
                    columns=continuous_features,
                    index=x_continuous.index
                )
                feature_components.append(x_continuous_scaled)
                print(f"Continuous features scaled: {x_continuous_scaled.shape}")
            else:
                feature_components.append(x_continuous)
                print(f"Continuous features (unscaled): {x_continuous.shape}")
        
        # Process binned features
        if binned_features:
            x_to_bin = x_cont[binned_features]
            custom_bins = self.settings.CUSTOM_BINS
            bin_labels = self.settings.BIN_LABELS
            
            print(f"Binning features with bins: {custom_bins}")
            print(f"Sample raw values to bin: {x_to_bin.iloc[0].to_dict()}")
            
            # Apply binning to selected continuous features
            x_cont_with_bins = x_to_bin.copy()
            for col in binned_features:
                x_cont_with_bins[f'{col}_binned'] = pd.cut(
                    x_cont_with_bins[col], 
                    bins=custom_bins, 
                    labels=bin_labels
                )
            
            # One-hot encode binned features
            binned_cols = [f'{col}_binned' for col in binned_features]
            x_binned_encoded = self.ohe.fit_transform(x_cont_with_bins[binned_cols])
            
            # Get actual feature names from the one-hot encoder
            binned_feature_names = self.ohe.get_feature_names_out(binned_cols)
            
            X_binned_df = pd.DataFrame(
                x_binned_encoded, 
                columns=binned_feature_names, 
                index=x_cont_with_bins.index
            )
            
            feature_components.append(X_binned_df)
            print(f"Binned features one-hot encoded: {X_binned_df.shape}")
            print(f"Binned feature names: {binned_feature_names}")
        
        # Add binary features
        feature_components.append(x_bin)
        print(f"Binary features: {x_bin.shape}")
        
        # Combine all feature types
        X = pd.concat(feature_components, axis=1)
        
        print(f"Final feature matrix shape: {X.shape}")
        print(f"Feature breakdown: {len(continuous_features) if continuous_features else 0} continuous + "
              f"{len(binned_feature_names) if binned_features else 0} binned + "
              f"{len(x_bin.columns)} binary = {X.shape[1]} total")
        
        return X, None
    
    def train_model(self, X: pd.DataFrame, y: np.ndarray, x_original: pd.DataFrame):
        """Train the logistic regression model."""
        print("Training model...")
        
        # Split data - preserve indices to map back to match IDs
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, X.index,
            test_size=self.settings.TEST_SIZE, 
            stratify=y, 
            random_state=self.settings.RANDOM_STATE
        )
        
        print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
        
        # Create pipeline with polynomial features
        self.model = make_pipeline(
            PolynomialFeatures(degree=1, include_bias=True),
            LogisticModelL1(
                eta=self.settings.LEARNING_RATE, 
                batch_size=self.settings.BATCH_SIZE, 
                tau_max=self.settings.MAX_ITERATIONS, 
                random_state=self.settings.RANDOM_STATE, 
                l1=self.settings.L1_REGULARIZATION,
                confidence_percentile=self.settings.CONFIDENCE_PERCENTILE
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
        
        # Save test predictions for lift chart with match IDs
        y_proba = self.model.predict_proba(X_test.values)
        if y_proba.ndim == 1:
            y_proba_list = y_proba.tolist()
        else:
            y_proba_list = y_proba[:, 1].tolist()
        
        # Map test indices back to match IDs
        test_match_ids = x_original.loc[idx_test, 'mid'].tolist()
            
        test_predictions = {
            'mid': test_match_ids,
            'y_true': y_test.tolist(),
            'y_prob': y_proba_list,
            'y_pred': self.model.predict(X_test.values).tolist()
        }
        
        # Save test predictions to file
        import json
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / "test_predictions.json"
        with open(test_pred_path, 'w') as f:
            json.dump(test_predictions, f)
        print(f"Test predictions saved to: {test_pred_path}")
        
        # Save the fitted preprocessors for prediction consistency
        import joblib
        ohe_path = self.settings.PROCESSED_VERSION_DIR / "ohe.pkl"
        joblib.dump(self.ohe, ohe_path)
        print(f"OneHotEncoder saved to: {ohe_path}")
        
        # Save scaler if continuous features were scaled
        if self.settings.CONTINUOUS_FEATURES and self.settings.SCALE_CONTINUOUS:
            scaler_path = self.settings.PROCESSED_VERSION_DIR / "scaler.pkl"
            joblib.dump(self.scaler, scaler_path)
            print(f"StandardScaler saved to: {scaler_path}")
        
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
        
        # Apply mean imputation to handle missing data
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='mean')
        x_imputed = x.copy()
        x_imputed[FEATURE_CONTINUOUS] = imputer.fit_transform(x[FEATURE_CONTINUOUS])
        
        # Save the imputer for later use
        import joblib
        imputer_path = self.settings.PROCESSED_VERSION_DIR / "imputer.pkl"
        joblib.dump(imputer, imputer_path)
        print(f"Imputer saved to: {imputer_path}")
        
        x_filtered = x_imputed
        y_filtered = y
        
        # Prepare features
        X, _ = self.prepare_features(x_filtered)
        
        # Extract target
        y_array = y_filtered['home_team_won'].fillna(False).astype(int).values
        
        print(f"\nFeature shape: {X.shape}")
        print(f"Target shape: {y_array.shape}")
        
        # Run cross-validation if requested
        if self.use_cross_validation:
            cv_pipeline = CrossValidationPipeline(cv_type=self.cv_type)
            self.cv_results = cv_pipeline.run_cross_validation(X, y_array)
            cv_pipeline.save_cv_results()
        
        # Train model on full dataset (or regular train/test split)
        model, metrics = self.train_model(X, y_array, x_filtered)
        
        # Enhance metrics with CV results if available
        if self.cv_results:
            cv_analysis = self.evaluator.evaluate_cv_results(self.cv_results)
            metrics['cross_validation'] = {
                'cv_statistics': self.cv_results.get('cv_statistics', {}),
                'cv_analysis': cv_analysis,
                'feature_stability': self.cv_results.get('feature_stability', {}),
                'cv_type': self.cv_type,
                'n_folds': self.cv_results.get('n_folds', 0)
            }
            
            # Compare CV vs single split
            cv_comparison = self.evaluator.compare_cv_vs_single_split(self.cv_results, metrics)
            metrics['cv_vs_single_split'] = cv_comparison
        
        # Save model
        self.save_model(model, metrics)
        
        print("\n=== Training Pipeline Complete ===")
        
        return model, metrics


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    model, metrics = pipeline.run()