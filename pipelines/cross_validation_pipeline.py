"""Cross-validation pipeline for robust model evaluation."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import accuracy_score, log_loss
from typing import Dict, List, Tuple, Optional, Any
import json
from datetime import datetime

from src.models.logistic_model import LogisticModelL1
from src.models.model_utils import ModelEvaluator
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY


class CrossValidationPipeline:
    """Cross-validation pipeline with time-series awareness."""
    
    def __init__(self, cv_type: str = "stratified", n_folds: Optional[int] = None):
        """
        Initialize cross-validation pipeline.
        
        Args:
            cv_type: Type of CV ('standard', 'stratified', 'timeseries')
            n_folds: Number of folds (uses config default if None)
        """
        self.settings = Settings()
        self.cv_type = cv_type
        self.n_folds = n_folds or self.settings.CV_FOLDS
        self.evaluator = ModelEvaluator()
        self.cv_results = {}
        
    def _create_cv_splitter(self, X: pd.DataFrame, y: np.ndarray):
        """Create appropriate CV splitter based on cv_type."""
        if self.cv_type == "standard":
            return KFold(
                n_splits=self.n_folds, 
                shuffle=True, 
                random_state=self.settings.RANDOM_STATE
            )
        elif self.cv_type == "stratified":
            return StratifiedKFold(
                n_splits=self.n_folds, 
                shuffle=True, 
                random_state=self.settings.RANDOM_STATE
            )
        elif self.cv_type == "timeseries":
            return TimeSeriesSplit(n_splits=self.n_folds)
        else:
            raise ValueError(f"Unsupported cv_type: {self.cv_type}")
    
    def _create_model_pipeline(self):
        """Create model pipeline for cross-validation."""
        return make_pipeline(
            PolynomialFeatures(degree=1, include_bias=True),
            LogisticModelL1(
                eta=0.001,
                batch_size=500,
                tau_max=1000,
                random_state=self.settings.RANDOM_STATE,
                l1=0.0
            )
        )
    
    def _calculate_cv_statistics(self, scores: List[float]) -> Dict[str, float]:
        """Calculate statistical metrics for CV scores."""
        scores_array = np.array(scores)
        return {
            'mean': float(np.mean(scores_array)),
            'std': float(np.std(scores_array)),
            'min': float(np.min(scores_array)),
            'max': float(np.max(scores_array)),
            'median': float(np.median(scores_array)),
            'confidence_interval_lower': float(np.percentile(scores_array, 2.5)),
            'confidence_interval_upper': float(np.percentile(scores_array, 97.5))
        }
    
    def _analyze_feature_stability(self, fold_coefficients: List[np.ndarray], 
                                 feature_names: List[str]) -> Dict[str, Any]:
        """Analyze feature importance stability across folds."""
        # Stack coefficients from all folds
        coef_matrix = np.vstack([np.abs(coef) for coef in fold_coefficients])
        
        # Calculate statistics for each feature
        feature_stats = {}
        for i, feature_name in enumerate(feature_names):
            feature_importances = coef_matrix[:, i]
            feature_stats[feature_name] = {
                'mean_importance': float(np.mean(feature_importances)),
                'std_importance': float(np.std(feature_importances)),
                'cv_coefficient': float(np.std(feature_importances) / (np.mean(feature_importances) + 1e-10)),
                'min_importance': float(np.min(feature_importances)),
                'max_importance': float(np.max(feature_importances))
            }
        
        # Overall stability metrics
        overall_cv = np.mean([stats['cv_coefficient'] for stats in feature_stats.values()])
        
        return {
            'feature_stats': feature_stats,
            'overall_stability': {
                'mean_cv_coefficient': float(overall_cv),
                'stable_features': len([s for s in feature_stats.values() if s['cv_coefficient'] < 0.5]),
                'unstable_features': len([s for s in feature_stats.values() if s['cv_coefficient'] >= 0.5])
            }
        }
    
    def run_cross_validation(self, X: pd.DataFrame, y: np.ndarray) -> Dict[str, Any]:
        """
        Run cross-validation with comprehensive analysis.
        
        Args:
            X: Features dataframe
            y: Target array
            
        Returns:
            Dictionary with CV results and analysis
        """
        print(f"\n=== Running {self.n_folds}-Fold Cross-Validation ===")
        print(f"CV Type: {self.cv_type}")
        print(f"Data shape: {X.shape}")
        
        # Create CV splitter
        cv_splitter = self._create_cv_splitter(X, y)
        
        # Store results for each fold
        fold_results = []
        fold_coefficients = []
        fold_predictions = []
        
        # Run cross-validation
        for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X, y)):
            print(f"\nFold {fold_idx + 1}/{self.n_folds}:")
            
            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            print(f"  Train size: {len(X_train)}, Validation size: {len(X_val)}")
            
            # Create and train model
            model = self._create_model_pipeline()
            model.fit(X_train.values, y_train)
            
            # Get predictions
            y_train_pred = model.predict(X_train.values)
            y_train_proba = model.predict_proba(X_train.values)
            y_val_pred = model.predict(X_val.values)
            y_val_proba = model.predict_proba(X_val.values)
            
            # Calculate metrics
            train_acc = accuracy_score(y_train, y_train_pred)
            train_loss = log_loss(y_train, y_train_proba)
            val_acc = accuracy_score(y_val, y_val_pred)
            val_loss = log_loss(y_val, y_val_proba)
            
            # Top percentile accuracies
            val_accuracies, _ = self.evaluator.calculate_cumulative_accuracy(y_val, y_val_proba)
            top_10_acc = val_accuracies[0] if len(val_accuracies) > 0 else 0
            top_30_acc = val_accuracies[2] if len(val_accuracies) > 2 else 0
            
            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'train_accuracy': float(train_acc),
                'train_log_loss': float(train_loss),
                'val_accuracy': float(val_acc),
                'val_log_loss': float(val_loss),
                'top_10_percent_accuracy': float(top_10_acc),
                'top_30_percent_accuracy': float(top_30_acc),
                'train_size': len(X_train),
                'val_size': len(X_val)
            }
            fold_results.append(fold_result)
            
            # Store coefficients for stability analysis
            logistic_model = model.steps[-1][1]  # Get LogisticModelL1
            fold_coefficients.append(logistic_model.coef_.copy())
            
            # Store predictions for ensemble analysis
            fold_predictions.append({
                'val_indices': val_idx,
                'y_true': y_val,
                'y_pred': y_val_pred,
                'y_proba': y_val_proba
            })
            
            print(f"  Val Accuracy: {val_acc:.4f}, Val Loss: {val_loss:.4f}")
        
        # Calculate CV statistics
        metrics = ['train_accuracy', 'train_log_loss', 'val_accuracy', 'val_log_loss', 
                  'top_10_percent_accuracy', 'top_30_percent_accuracy']
        
        cv_stats = {}
        for metric in metrics:
            scores = [fold[metric] for fold in fold_results]
            cv_stats[metric] = self._calculate_cv_statistics(scores)
        
        # Feature stability analysis
        feature_names = ['1'] + ['away_team_travel']  # bias + binary feature
        bin_labels = self.settings.BIN_LABELS[1:]  # Skip first label due to drop='first'
        for col in FEATURE_CONTINUOUS:
            for label in bin_labels:
                feature_names.append(f'{col}_binned_{label}')
        
        stability_analysis = self._analyze_feature_stability(fold_coefficients, feature_names)
        
        # Overall CV results
        self.cv_results = {
            'cv_type': self.cv_type,
            'n_folds': self.n_folds,
            'fold_results': fold_results,
            'cv_statistics': cv_stats,
            'feature_stability': stability_analysis,
            'fold_predictions': fold_predictions,
            'timestamp': datetime.now().isoformat()
        }
        
        # Print summary
        print(f"\n=== Cross-Validation Summary ===")
        print(f"Validation Accuracy: {cv_stats['val_accuracy']['mean']:.4f} ± {cv_stats['val_accuracy']['std']:.4f}")
        print(f"Validation Log Loss: {cv_stats['val_log_loss']['mean']:.4f} ± {cv_stats['val_log_loss']['std']:.4f}")
        print(f"Top 10% Accuracy: {cv_stats['top_10_percent_accuracy']['mean']:.2f}% ± {cv_stats['top_10_percent_accuracy']['std']:.2f}%")
        print(f"Feature Stability (CV): {stability_analysis['overall_stability']['mean_cv_coefficient']:.4f}")
        
        return self.cv_results
    
    def save_cv_results(self, save_path: Optional[str] = None):
        """Save cross-validation results to JSON file."""
        if not self.cv_results:
            raise ValueError("No CV results to save. Run cross-validation first.")
        
        if save_path is None:
            save_path = self.settings.PROCESSED_VERSION_DIR / "cv_results.json"
        
        # Convert numpy arrays to lists for JSON serialization
        cv_results_serializable = self.cv_results.copy()
        
        # Remove fold_predictions as they contain numpy arrays
        fold_predictions = cv_results_serializable.pop('fold_predictions', [])
        
        # Save simplified predictions for later use
        cv_results_serializable['prediction_summary'] = {
            'total_predictions': sum(len(fp['y_true']) for fp in fold_predictions),
            'overall_accuracy': float(np.mean([
                accuracy_score(fp['y_true'], fp['y_pred']) for fp in fold_predictions
            ]))
        }
        
        with open(save_path, 'w') as f:
            json.dump(cv_results_serializable, f, indent=2)
        
        print(f"CV results saved to: {save_path}")
        
    def load_cv_results(self, load_path: Optional[str] = None) -> Dict[str, Any]:
        """Load cross-validation results from JSON file."""
        if load_path is None:
            load_path = self.settings.PROCESSED_VERSION_DIR / "cv_results.json"
        
        with open(load_path, 'r') as f:
            self.cv_results = json.load(f)
        
        return self.cv_results