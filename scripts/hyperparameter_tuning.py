#!/usr/bin/env python3
"""
Hyperparameter tuning script for AFL model.
Tests combinations of L1 regularization and batch size.
"""

import sys
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.impute import SimpleImputer

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
os.chdir(project_root)

from src.models.logistic_model import LogisticModelL1
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY

class HyperparameterTuner:
    """Tune hyperparameters for AFL prediction model."""
    
    def __init__(self):
        self.settings = Settings()
        self.results = {}
        
    def load_data(self):
        """Load and prepare data for hyperparameter tuning."""
        print("Loading data...")
        x = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "xdf.parquet")
        y = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "ydf.parquet")
        
        # Filter for matches after a certain point (for model stability)
        x_filtered = x[x['mid'] > 300].reset_index(drop=True)
        y_filtered = y[y['mid'] > 300].reset_index(drop=True)
        
        print(f"X shape after filtering: {x_filtered.shape}")
        print(f"Y shape after filtering: {y_filtered.shape}")
        
        return x_filtered, y_filtered
    
    def prepare_features(self, x: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for modeling."""
        print("Preparing features...")
        
        # Apply mean imputation
        imputer = SimpleImputer(strategy='mean')
        x_imputed = x.copy()
        x_imputed[FEATURE_CONTINUOUS] = imputer.fit_transform(x[FEATURE_CONTINUOUS])
        
        # Extract continuous and binary features
        x_cont = x_imputed[FEATURE_CONTINUOUS]
        x_bin = x_imputed[FEATURE_BINARY].fillna(0).astype(int)
        
        # Bin continuous features
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        
        x_cont_with_bins = x_cont.copy()
        for col in FEATURE_CONTINUOUS:
            x_cont_with_bins[f'{col}_binned'] = pd.cut(
                x_cont_with_bins[col], 
                bins=custom_bins, 
                labels=bin_labels
            )
        
        # One-hot encode binned features
        ohe = OneHotEncoder(drop='first', sparse_output=False)
        binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
        x_binned_encoded = ohe.fit_transform(x_cont_with_bins[binned_cols])
        
        binned_feature_names = ohe.get_feature_names_out(binned_cols)
        X_binned_df = pd.DataFrame(
            x_binned_encoded, 
            columns=binned_feature_names, 
            index=x_cont_with_bins.index
        )
        
        # Combine with binary features
        X = pd.concat([X_binned_df, x_bin], axis=1)
        
        print(f"Final feature matrix shape: {X.shape}")
        return X
    
    def evaluate_model(self, X_train, X_test, y_train, y_test, l1_reg, batch_size):
        """Train and evaluate model with given hyperparameters."""
        # Use a simpler evaluation approach to avoid batch sampling issues
        try:
            model = make_pipeline(
                PolynomialFeatures(degree=1, include_bias=True),
                LogisticModelL1(
                    eta=self.settings.LEARNING_RATE,
                    batch_size=min(batch_size, len(X_train)),  # Ensure batch size doesn't exceed training data
                    tau_max=self.settings.MAX_ITERATIONS,
                    random_state=self.settings.RANDOM_STATE,
                    l1=l1_reg,
                    confidence_percentile=self.settings.CONFIDENCE_PERCENTILE
                )
            )
            
            # Train model
            model.fit(X_train.values, y_train.values)
            
            # Get predictions on test set
            y_pred_proba = model.predict_proba(X_test.values)
            
            # Calculate top 30% accuracy
            confidence = np.abs(y_pred_proba - 0.5)
            top_30_count = max(1, int(len(y_test) * 0.3))
            top_indices = np.argsort(confidence)[-top_30_count:]
            
            y_pred_top = (y_pred_proba[top_indices] >= 0.5).astype(int)
            y_true_top = y_test.values[top_indices]
            top_30_accuracy = np.mean(y_pred_top == y_true_top)
            
            return top_30_accuracy
            
        except Exception as e:
            print(f"    Model training failed: {str(e)[:100]}...")
            return np.nan
    
    def run_grid_search(self):
        """Run hyperparameter grid search."""
        print("Starting hyperparameter grid search...")
        
        # Load and prepare data
        x, y = self.load_data()
        X = self.prepare_features(x)
        y_array = y['home_team_won'].fillna(False).astype(int)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_array, 
            test_size=self.settings.TEST_SIZE, 
            stratify=y_array, 
            random_state=self.settings.RANDOM_STATE
        )
        
        print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
        
        # Define hyperparameter grid
        l1_values = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
        batch_sizes = [16, 32, 64, 128, 256, 512]
        
        results_matrix = np.zeros((len(l1_values), len(batch_sizes)))
        
        total_combinations = len(l1_values) * len(batch_sizes)
        current_combination = 0
        
        for i, l1_reg in enumerate(l1_values):
            for j, batch_size in enumerate(batch_sizes):
                current_combination += 1
                print(f"Testing L1={l1_reg}, Batch Size={batch_size} "
                      f"({current_combination}/{total_combinations})")
                
                try:
                    top_30_acc = self.evaluate_model(
                        X_train, X_test, y_train, y_test, l1_reg, batch_size
                    )
                    results_matrix[i, j] = top_30_acc
                    print(f"  Top 30% Accuracy: {top_30_acc:.4f}")
                except Exception as e:
                    print(f"  Error: {e}")
                    results_matrix[i, j] = np.nan
        
        # Store results
        self.results = {
            'l1_values': l1_values,
            'batch_sizes': batch_sizes,
            'top_30_accuracy_matrix': results_matrix.tolist(),
            'best_combination': self.find_best_combination(results_matrix, l1_values, batch_sizes)
        }
        
        return self.results
    
    def find_best_combination(self, matrix, l1_values, batch_sizes):
        """Find the best hyperparameter combination."""
        best_idx = np.unravel_index(np.nanargmax(matrix), matrix.shape)
        best_l1 = l1_values[best_idx[0]]
        best_batch_size = batch_sizes[best_idx[1]]
        best_score = matrix[best_idx]
        
        return {
            'l1_regularization': best_l1,
            'batch_size': best_batch_size,
            'top_30_accuracy': best_score
        }
    
    def save_results(self):
        """Save results to file."""
        results_path = self.settings.PROCESSED_VERSION_DIR / 'hyperparameter_tuning_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to: {results_path}")
    
    def print_results_matrix(self):
        """Print formatted results matrix."""
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING RESULTS")
        print("="*80)
        print("Top 30% Accuracy Matrix")
        print("Rows: L1 Regularization, Columns: Batch Size")
        print("-"*80)
        
        # Header
        print("L1\\Batch", end="")
        for batch_size in self.results['batch_sizes']:
            print(f"{batch_size:>8}", end="")
        print()
        
        # Matrix rows
        matrix = np.array(self.results['top_30_accuracy_matrix'])
        for i, l1_val in enumerate(self.results['l1_values']):
            print(f"{l1_val:>7}", end="")
            for j in range(len(self.results['batch_sizes'])):
                if np.isnan(matrix[i, j]):
                    print(f"{'N/A':>8}", end="")
                else:
                    print(f"{matrix[i, j]:>8.3f}", end="")
            print()
        
        print("-"*80)
        best = self.results['best_combination']
        print(f"Best combination: L1={best['l1_regularization']}, "
              f"Batch Size={best['batch_size']}, "
              f"Top 30% Accuracy={best['top_30_accuracy']:.4f}")

def main():
    """Run hyperparameter tuning."""
    tuner = HyperparameterTuner()
    results = tuner.run_grid_search()
    tuner.print_results_matrix()
    tuner.save_results()

if __name__ == "__main__":
    main()