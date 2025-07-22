#!/usr/bin/env python3
"""
Train model with mean imputation strategy.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

from src.models.logistic_model import LogisticModelL1
from src.models.model_utils import ModelEvaluator
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY


def train_with_mean_imputation():
    """Train model with mean imputation."""
    settings = Settings()
    
    print("=== Training with Mean Imputation ===")
    
    # Load data
    print("Loading data...")
    x = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    y = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    
    # Filter for matches after a certain point
    x_filtered = x[x['mid'] > 300].reset_index(drop=True)
    y_filtered = y[y['mid'] > 300].reset_index(drop=True)
    
    print(f"Dataset shape: {x_filtered.shape}")
    
    # Apply mean imputation
    print("Applying mean imputation...")
    imputer = SimpleImputer(strategy='mean')
    x_filtered[FEATURE_CONTINUOUS] = imputer.fit_transform(x_filtered[FEATURE_CONTINUOUS])
    
    # Prepare features
    print("Preparing features...")
    x_cont = x_filtered[FEATURE_CONTINUOUS]
    x_bin = x_filtered[FEATURE_BINARY].fillna(0).astype(int)
    
    # Bin continuous features
    custom_bins = settings.CUSTOM_BINS
    bin_labels = settings.BIN_LABELS
    
    x_cont_with_bins = x_cont.copy()
    for col in FEATURE_CONTINUOUS:
        x_cont_with_bins[f'{col}_binned'] = pd.cut(
            x_cont_with_bins[col], 
            bins=custom_bins, 
            labels=bin_labels
        )
    
    # One-hot encode
    ohe = OneHotEncoder(drop='first', sparse_output=False)
    binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
    x_binned_encoded = ohe.fit_transform(x_cont_with_bins[binned_cols])
    
    binned_feature_names = ohe.get_feature_names_out(binned_cols)
    X_binned_df = pd.DataFrame(
        x_binned_encoded, 
        columns=binned_feature_names, 
        index=x_cont_with_bins.index
    )
    
    # Combine features
    X = pd.concat([X_binned_df, x_bin], axis=1)
    y_array = y_filtered['home_team_won'].fillna(False).astype(int).values
    
    print(f"Final feature matrix shape: {X.shape}")
    print(f"Target shape: {y_array.shape}")
    
    # Train model
    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_array, 
        test_size=settings.TEST_SIZE, 
        stratify=y_array, 
        random_state=settings.RANDOM_STATE
    )
    
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    # Create pipeline
    model = make_pipeline(
        PolynomialFeatures(degree=1, include_bias=True),
        LogisticModelL1(
            eta=0.001, 
            batch_size=500, 
            tau_max=1000, 
            random_state=settings.RANDOM_STATE, 
            l1=settings.L1_REGULARIZATION
        )
    )
    
    # Train
    model.fit(X_train.values, y_train)
    
    # Evaluate
    print("\nEvaluating model...")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(
        model, 
        X_test.values, 
        y_test,
        X_train.values,
        y_train
    )
    
    # Save artifacts
    print("Saving model artifacts...")
    import joblib
    import json
    
    # Save model
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    joblib.dump(model, model_path)
    
    # Save imputer
    imputer_path = settings.PROCESSED_VERSION_DIR / "imputer.pkl"
    joblib.dump(imputer, imputer_path)
    
    # Save OneHotEncoder
    ohe_path = settings.PROCESSED_VERSION_DIR / "ohe.pkl"
    joblib.dump(ohe, ohe_path)
    
    # Save metrics
    metrics_path = settings.PROCESSED_VERSION_DIR / "model_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save test predictions
    test_predictions = {
        'y_true': y_test.tolist(),
        'y_prob': model.predict_proba(X_test.values)[:, 1].tolist(),
        'y_pred': model.predict(X_test.values).tolist()
    }
    
    test_pred_path = settings.PROCESSED_VERSION_DIR / "test_predictions.json"
    with open(test_pred_path, 'w') as f:
        json.dump(test_predictions, f)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Imputer saved to: {imputer_path}")
    print(f"OneHotEncoder saved to: {ohe_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Test predictions saved to: {test_pred_path}")
    
    print(f"\n=== Training Complete ===")
    print(f"Samples used: {len(X)}")
    print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
    print(f"Test log loss: {metrics['test_log_loss']:.3f}")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_with_mean_imputation()