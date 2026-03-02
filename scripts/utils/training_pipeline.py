"""Model training pipeline."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

from src.models.logistic_model import LogisticModelL1
from src.models.model_utils import ModelEvaluator
from src.models.prediction_cache import PredictionCache
from scripts.utils.cross_validation_pipeline import CrossValidationPipeline
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from src.utils.file_io import FileIO, save_training_artifacts
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY, FEATURE_ZSCORE


class TrainingPipeline:
    """Orchestrate model training pipeline."""

    def __init__(self, use_cross_validation: bool = False, cv_type: str = "stratified"):
        self.settings = Settings()
        self.data_loader = DataLoader(settings=self.settings)
        self.feature_preparator = FeaturePreparator(settings=self.settings)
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
        data = self.data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=True)
        x = data['xdf']
        y = data['ydf']

        # Filter for matches after a certain point (for model stability)
        # Merge X and Y on 'mid' to ensure alignment
        x_filtered = x[x['mid'] > 300].copy()
        y_filtered = y[y['mid'] > 300].copy()

        # Merge to ensure both have same matches
        merged = x_filtered.merge(y_filtered[['mid', 'home_team_won']], on='mid', how='inner')

        # Split back into X and y
        x_filtered = merged.drop('home_team_won', axis=1).reset_index(drop=True)
        y_filtered = merged[['mid', 'home_team_won']].reset_index(drop=True)

        # Verify they have the same rows
        print(f"X shape after filtering and alignment: {x_filtered.shape}")
        print(f"Y shape after filtering and alignment: {y_filtered.shape}")

        return x_filtered, y_filtered
    
    def prepare_features(self, x: pd.DataFrame) -> pd.DataFrame:
        """Prepare features using unified FeaturePreparator."""
        X = self.feature_preparator.prepare_features(x, fit=True)
        return X, None
    
    def train_model(self, X: pd.DataFrame, y: np.ndarray, x_original: pd.DataFrame, y_original: pd.DataFrame):
        """Train the logistic regression model."""
        print("Training model...")

        # Split data - preserve indices to map back to match IDs
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, X.index,
            test_size=self.settings.TEST_SIZE,
            stratify=y,
            random_state=self.settings.RANDOM_STATE
        )

        # Store train/test data for calibration
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.idx_test = idx_test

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
                l2_intercept=self.settings.L2_INTERCEPT,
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

        # Generate and cache ALL predictions (train + test) using PredictionCache
        print("\nCaching predictions for all matches...")
        prediction_cache = PredictionCache(self.settings)
        prediction_cache.generate_and_cache_predictions(
            model=self.model,
            xdf=x_original,
            ydf=y_original,
            X_prepared=X,
            test_indices=idx_test
        )

        # Save test predictions for lift chart with match IDs (legacy format)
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

        # Save test predictions to file (legacy format)
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / "test_predictions.json"
        FileIO.save_json(test_predictions, test_pred_path, verbose=True)

        return self.model, metrics
    
    def save_model(self, model, metrics):
        """Save trained model and metrics."""
        model_path = self.settings.PROCESSED_VERSION_DIR / "model.pkl"
        FileIO.save_model(model, model_path, verbose=True)

        # Save metrics
        metrics_path = self.settings.PROCESSED_VERSION_DIR / "model_metrics.json"
        FileIO.save_json(metrics, metrics_path, verbose=True)
    
    def run(self, run_grid_search: bool = True, run_cv: bool = True):
        """Run the complete training pipeline.

        Args:
            run_grid_search: Run hyperparameter grid search before training and
                             apply best found params to the model.
            run_cv: Run cross-validation after training.
        """
        print("\n=== Starting Model Training Pipeline ===\n")

        # Load data
        x, y = self.load_data()

        # Prepare features (includes imputation, scaling, binning)
        X, _ = self.prepare_features(x)

        # Save training artifacts using convenience function
        transformers = self.feature_preparator.get_transformers()
        save_training_artifacts(
            model=None,  # Will be saved separately after training
            imputer=transformers['imputer'],
            feature_bins=transformers['feature_bins'],
            scaler=transformers['scaler'],
            save_dir=self.settings.PROCESSED_VERSION_DIR,
            verbose=True
        )

        # Extract target
        y_array = y['home_team_won'].fillna(False).astype(int).values

        # --- Grid search ---
        if run_grid_search:
            print("\n=== Hyperparameter Grid Search ===")
            from scripts.hyperparameter_tuning import HyperparameterTuner
            tuner = HyperparameterTuner()
            tuner.run_grid_search()
            tuner.print_results_matrix()
            tuner.save_results()
            best = tuner.results['best_combination']
            print(f"\n✅ Best params: L1={best['l1_regularization']}, Batch Size={best['batch_size']}")
            # Apply best params to this pipeline's settings
            self.settings.L1_REGULARIZATION = best['l1_regularization']
            self.settings.BATCH_SIZE = best['batch_size']

        print(f"\nFeature shape: {X.shape}")
        print(f"Target shape: {y_array.shape}")

        # Run cross-validation if requested
        if run_cv or self.use_cross_validation:
            print("\n=== Cross-Validation ===")
            cv_pipeline = CrossValidationPipeline(cv_type=self.cv_type)
            self.cv_results = cv_pipeline.run_cross_validation(X, y_array)
            cv_pipeline.save_cv_results()

        # Train model on full dataset (or regular train/test split)
        model, metrics = self.train_model(X, y_array, x, y)

        # Calibration step (if enabled)
        if self.settings.ENABLE_CALIBRATION:
            print("\n" + "="*60)
            print("CALIBRATION ENABLED - Training calibrators...")
            print("="*60)

            from scripts.utils.calibration_pipeline import CalibrationPipeline

            calib_pipeline = CalibrationPipeline(self.settings)
            calib_results = calib_pipeline.run(
                model=model,
                X_train=self.X_train.values,
                y_train=self.y_train
            )

            # Add calibration results to metrics
            metrics['calibration'] = calib_results

            print("\n✅ Calibration complete")
        else:
            print("\nℹ️  Calibration disabled (set ENABLE_CALIBRATION=True in settings to enable)")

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

        # Generate detailed report
        print("\n=== Generating Model Report ===")
        from scripts.utils.reporting_pipeline import ReportingPipeline
        reporting = ReportingPipeline()
        reporting.run(['detailed'])
        print(f"✅ Report saved to reports/")

        print("\n=== Training Pipeline Complete ===")

        return model, metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-grid-search', action='store_true', help='Skip hyperparameter grid search')
    parser.add_argument('--no-cv', action='store_true', help='Skip cross-validation')
    args = parser.parse_args()

    pipeline = TrainingPipeline()
    model, metrics = pipeline.run(
        run_grid_search=not args.no_grid_search,
        run_cv=not args.no_cv,
    )