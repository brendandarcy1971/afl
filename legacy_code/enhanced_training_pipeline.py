#!/usr/bin/env python3
"""
Enhanced training pipeline with improved missing data handling.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer

from src.models.logistic_model import LogisticModelL1
from src.models.model_utils import ModelEvaluator
from pipelines.cross_validation_pipeline import CrossValidationPipeline
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY


class EnhancedTrainingPipeline:
    """Enhanced training pipeline with better missing data handling."""
    
    def __init__(self, imputation_strategy='hybrid', use_cross_validation=False, cv_type="stratified"):
        self.settings = Settings()
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(drop='first', sparse_output=False)
        self.imputer = None
        self.model = None
        self.evaluator = ModelEvaluator()
        self.use_cross_validation = use_cross_validation
        self.cv_type = cv_type
        self.cv_results = None
        self.imputation_strategy = imputation_strategy
        
        # Track data quality
        self.data_quality_stats = {}
    
    def load_data(self):
        """Load feature and target data."""
        print("Loading data...")
        x = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "xdf.parquet")
        y = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "ydf.parquet")
        
        # Filter for matches after a certain point (for model stability)
        x_filtered = x[x['mid'] > 300].reset_index(drop=True)
        y_filtered = y[y['mid'] > 300].reset_index(drop=True)
        
        print(f"X shape after filtering: {x_filtered.shape}")
        print(f"Y shape after filtering: {y_filtered.shape}")
        
        # Analyze data quality
        self.analyze_data_quality(x_filtered)
        
        return x_filtered, y_filtered
    
    def analyze_data_quality(self, x):
        """Analyze data quality and missing patterns."""
        print("\nAnalyzing data quality...")
        
        total_samples = len(x)
        missing_stats = {}
        
        for feature in FEATURE_CONTINUOUS:
            missing_count = x[feature].isna().sum()
            missing_pct = (missing_count / total_samples) * 100
            missing_stats[feature] = {
                'missing_count': missing_count,
                'missing_pct': missing_pct,
                'complete_count': total_samples - missing_count
            }
            print(f"  {feature}: {missing_count}/{total_samples} ({missing_pct:.1f}%) missing")
        
        # Check if missing data is correlated
        missing_mask = x[FEATURE_CONTINUOUS].isna()
        complete_rows = ~missing_mask.any(axis=1)
        
        self.data_quality_stats = {
            'total_samples': total_samples,
            'complete_samples': complete_rows.sum(),
            'missing_samples': (~complete_rows).sum(),
            'complete_pct': (complete_rows.sum() / total_samples) * 100,
            'feature_stats': missing_stats
        }
        
        print(f"\nData Quality Summary:")
        print(f"  Complete samples: {self.data_quality_stats['complete_samples']}/{total_samples} ({self.data_quality_stats['complete_pct']:.1f}%)")
        print(f"  Missing samples: {self.data_quality_stats['missing_samples']}/{total_samples} ({100 - self.data_quality_stats['complete_pct']:.1f}%)")
    
    def apply_imputation(self, x):
        """Apply imputation strategy to handle missing data."""
        print(f"\nApplying imputation strategy: {self.imputation_strategy}")
        
        if self.imputation_strategy == 'none':
            # Original approach: filter out missing data
            valid_rows = ~x[FEATURE_CONTINUOUS].isna().any(axis=1)
            x_imputed = x[valid_rows].reset_index(drop=True)
            print(f"  Filtered to {len(x_imputed)}/{len(x)} complete samples")
            
        elif self.imputation_strategy == 'zero':
            # Simple zero imputation
            x_imputed = x.copy()
            x_imputed[FEATURE_CONTINUOUS] = x_imputed[FEATURE_CONTINUOUS].fillna(0)
            print(f"  Applied zero imputation: {len(x_imputed)} samples")
            
        elif self.imputation_strategy == 'mean':
            # Mean imputation
            x_imputed = x.copy()
            self.imputer = SimpleImputer(strategy='mean')
            x_imputed[FEATURE_CONTINUOUS] = self.imputer.fit_transform(x[FEATURE_CONTINUOUS])
            print(f"  Applied mean imputation: {len(x_imputed)} samples")
            
        elif self.imputation_strategy == 'median':
            # Median imputation
            x_imputed = x.copy()
            self.imputer = SimpleImputer(strategy='median')
            x_imputed[FEATURE_CONTINUOUS] = self.imputer.fit_transform(x[FEATURE_CONTINUOUS])
            print(f"  Applied median imputation: {len(x_imputed)} samples")
            
        elif self.imputation_strategy == 'knn':
            # KNN imputation
            x_imputed = x.copy()
            # Use all available features for KNN
            available_features = [col for col in x.columns if col not in ['mid'] and x[col].isna().sum() == 0]
            
            if len(available_features) > 0:
                print(f"  Using {len(available_features)} complete features for KNN")
                knn_features = FEATURE_CONTINUOUS + available_features
                self.imputer = KNNImputer(n_neighbors=5)
                x_imputed[knn_features] = self.imputer.fit_transform(x[knn_features])
                print(f"  Applied KNN imputation: {len(x_imputed)} samples")
            else:
                print("  No complete features available for KNN, falling back to mean imputation")
                x_imputed[FEATURE_CONTINUOUS] = x_imputed[FEATURE_CONTINUOUS].fillna(x[FEATURE_CONTINUOUS].mean())
                
        elif self.imputation_strategy == 'hybrid':
            # Hybrid approach: different strategies for different time periods
            x_imputed = x.copy()
            
            # For recent complete data: keep as-is
            complete_mask = ~x[FEATURE_CONTINUOUS].isna().any(axis=1)
            
            # For missing data: use mean imputation
            missing_mask = x[FEATURE_CONTINUOUS].isna().any(axis=1)
            
            if missing_mask.sum() > 0:
                # Calculate means from complete data
                complete_means = x[complete_mask][FEATURE_CONTINUOUS].mean()
                
                # Apply mean imputation to missing data
                for feature in FEATURE_CONTINUOUS:
                    x_imputed.loc[missing_mask, feature] = x_imputed.loc[missing_mask, feature].fillna(complete_means[feature])
                
                print(f"  Hybrid approach: {complete_mask.sum()} complete + {missing_mask.sum()} imputed = {len(x_imputed)} total")
            else:
                print(f"  No missing data to impute: {len(x_imputed)} samples")
        
        else:
            raise ValueError(f"Unknown imputation strategy: {self.imputation_strategy}")
        
        return x_imputed
    
    def prepare_features(self, x):
        """Prepare features for modeling."""
        print("Preparing features...")
        
        # Extract continuous and binary features
        x_cont = x[FEATURE_CONTINUOUS]
        x_bin = x[FEATURE_BINARY].fillna(0).astype(int)
        
        # Bin continuous features
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        
        print(f"Binning continuous features...")
        x_cont_with_bins = x_cont.copy()
        for col in FEATURE_CONTINUOUS:
            x_cont_with_bins[f'{col}_binned'] = pd.cut(
                x_cont_with_bins[col], 
                bins=custom_bins, 
                labels=bin_labels
            )
        
        # One-hot encode binned features
        binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
        x_binned_encoded = self.ohe.fit_transform(x_cont_with_bins[binned_cols])
        
        # Get feature names
        binned_feature_names = self.ohe.get_feature_names_out(binned_cols)
        
        X_binned_df = pd.DataFrame(
            x_binned_encoded, 
            columns=binned_feature_names, 
            index=x_cont_with_bins.index
        )
        
        # Combine with binary features
        X = pd.concat([X_binned_df, x_bin], axis=1)
        
        print(f"Final feature matrix shape: {X.shape}")
        
        return X, None
    
    def train_model(self, X, y):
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
        
        # Create pipeline
        self.model = make_pipeline(
            PolynomialFeatures(degree=1, include_bias=True),
            LogisticModelL1(
                eta=0.001, 
                batch_size=500, 
                tau_max=1000, 
                random_state=self.settings.RANDOM_STATE, 
                l1=self.settings.L1_REGULARIZATION
            )
        )
        
        # Train model
        self.model.fit(X_train.values, y_train)
        
        # Evaluate model
        print("\nEvaluating model...")
        metrics = self.evaluator.evaluate(
            self.model, 
            X_test.values, 
            y_test,
            X_train.values,
            y_train
        )
        
        # Add data quality info to metrics
        metrics['data_quality'] = self.data_quality_stats
        metrics['imputation_strategy'] = self.imputation_strategy
        
        # Save test predictions
        test_predictions = {
            'y_true': y_test.tolist(),
            'y_prob': self.model.predict_proba(X_test.values).tolist(),
            'y_pred': self.model.predict(X_test.values).tolist()
        }
        
        # Save artifacts
        import json
        import joblib
        
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / "test_predictions.json"
        with open(test_pred_path, 'w') as f:
            json.dump(test_predictions, f)
        
        ohe_path = self.settings.PROCESSED_VERSION_DIR / "ohe.pkl"
        joblib.dump(self.ohe, ohe_path)
        
        if self.imputer is not None:
            imputer_path = self.settings.PROCESSED_VERSION_DIR / "imputer.pkl"
            joblib.dump(self.imputer, imputer_path)
            print(f"Imputer saved to: {imputer_path}")
        
        print(f"Test predictions saved to: {test_pred_path}")
        print(f"OneHotEncoder saved to: {ohe_path}")
        
        return self.model, metrics
    
    def save_model(self, model, metrics):
        """Save trained model and metrics."""
        import joblib
        import json
        
        model_path = self.settings.PROCESSED_VERSION_DIR / "model.pkl"
        joblib.dump(model, model_path)
        
        metrics_path = self.settings.PROCESSED_VERSION_DIR / "model_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\nModel saved to: {model_path}")
        print(f"Metrics saved to: {metrics_path}")
    
    def run(self):
        """Run the complete enhanced training pipeline."""
        print(f"\n=== Enhanced Training Pipeline ({self.imputation_strategy}) ===\n")
        
        # Load data
        x, y = self.load_data()
        
        # Apply imputation strategy
        x_imputed = self.apply_imputation(x)
        
        # Prepare features
        X, _ = self.prepare_features(x_imputed)
        
        # Extract target (align with imputed data)
        if len(x_imputed) != len(y):
            # If we filtered data, align y accordingly
            y_aligned = y.iloc[x_imputed.index] if hasattr(x_imputed, 'index') else y.iloc[:len(x_imputed)]
        else:
            y_aligned = y
        
        y_array = y_aligned['home_team_won'].fillna(False).astype(int).values
        
        print(f"\nFinal dataset:")
        print(f"  Feature shape: {X.shape}")
        print(f"  Target shape: {y_array.shape}")
        
        # Train model
        model, metrics = self.train_model(X, y_array)
        
        # Save model
        self.save_model(model, metrics)
        
        print(f"\n=== Enhanced Training Pipeline Complete ===")
        print(f"Strategy: {self.imputation_strategy}")
        print(f"Samples used: {len(X)}")
        print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
        
        return model, metrics


def compare_strategies():
    """Compare different imputation strategies."""
    strategies = ['none', 'zero', 'mean', 'median', 'hybrid']
    results = {}
    
    print("🔄 COMPARING IMPUTATION STRATEGIES")
    print("=" * 50)
    
    for strategy in strategies:
        print(f"\n--- Testing {strategy} strategy ---")
        try:
            pipeline = EnhancedTrainingPipeline(imputation_strategy=strategy)
            model, metrics = pipeline.run()
            
            results[strategy] = {
                'accuracy': metrics['test_accuracy'],
                'samples': metrics['data_quality']['total_samples'] if strategy != 'none' else metrics['data_quality']['complete_samples'],
                'log_loss': metrics['test_log_loss']
            }
            
        except Exception as e:
            print(f"❌ {strategy} strategy failed: {e}")
            results[strategy] = {'error': str(e)}
    
    # Display comparison
    print(f"\n📊 STRATEGY COMPARISON")
    print("=" * 50)
    print(f"{'Strategy':<10} {'Samples':<8} {'Accuracy':<10} {'Log Loss':<10}")
    print("-" * 50)
    
    for strategy, result in results.items():
        if 'error' not in result:
            print(f"{strategy:<10} {result['samples']:<8} {result['accuracy']:<10.3f} {result['log_loss']:<10.3f}")
        else:
            print(f"{strategy:<10} {'ERROR':<8} {'N/A':<10} {'N/A':<10}")
    
    return results


if __name__ == "__main__":
    # Run comparison of strategies
    results = compare_strategies()