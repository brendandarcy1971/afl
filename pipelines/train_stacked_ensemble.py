"""
Training pipeline for Stacked Ensemble Model.

This script trains a stacked ensemble combining:
1. Current model (differential features + logistic regression)
2. Feature-Derived BT (paired-comparison structure)

The ensemble uses a meta-learner to optimally combine both models.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer

from config import Settings
from src.models.stacked_ensemble import StackedEnsemble


def load_models():
    """Load pre-trained base models."""
    settings = Settings()

    print("Loading base models...")

    # Load current model (saved by training pipeline)
    current_model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    if not current_model_path.exists():
        raise FileNotFoundError(
            f"Current model not found at {current_model_path}. "
            f"Run 'make train' first."
        )

    current_artifacts = joblib.load(current_model_path)
    print(f"  ✅ Loaded current model")

    # Load Feature-Derived BT model
    models_dir = settings.BASE_DIR / "models"
    bt_model_path = models_dir / "feature_derived_bt_latest.pkl"
    if not bt_model_path.exists():
        raise FileNotFoundError(
            f"Feature-Derived BT model not found at {bt_model_path}. "
            f"Run 'python pipelines/train_feature_derived_bt.py' first."
        )

    bt_artifacts = joblib.load(bt_model_path)
    print(f"  ✅ Loaded Feature-Derived BT model")

    return {
        'current': current_artifacts,
        'feature_bt': bt_artifacts
    }


def load_data():
    """Load processed data."""
    settings = Settings()

    print("\nLoading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")

    # Reset indexes
    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)

    # Extract outcome
    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches")

    return xdf, y


def prepare_current_model_data(xdf, y, current_model):
    """
    Prepare data for current model.

    Current model is a Pipeline, so just pass raw features.
    """
    # Filter
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)
    y_filtered = y[valid_indices.values].reset_index(drop=True).to_numpy().flatten()

    # Get feature columns (differential features + travel)
    feature_cols = [col for col in xdf_filtered.columns
                   if col.startswith('net_') or col.startswith('z_') or 'travel' in col]

    X = xdf_filtered[feature_cols]

    return X, y_filtered


def prepare_bt_model_data(xdf, y, bt_artifacts):
    """
    Prepare data for Feature-Derived BT model.

    BT model uses:
    - Home/away features (fantasy6_home, fantasy6_away, etc.)
    - Standardized
    """
    # Filter
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)
    y_filtered = y[valid_indices.values].reset_index(drop=True).to_numpy().flatten()

    # Extract preprocessors
    feature_names = bt_artifacts['feature_names']
    imputer = bt_artifacts['imputer']
    scaler = bt_artifacts.get('scaler')

    home_cols = [f'{feat}_home' for feat in feature_names]
    away_cols = [f'{feat}_away' for feat in feature_names]

    X_home = xdf_filtered[home_cols].values
    X_away = xdf_filtered[away_cols].values

    # Convert NA to nan
    X_home = np.where(pd.isna(X_home), np.nan, X_home).astype(float)
    X_away = np.where(pd.isna(X_away), np.nan, X_away).astype(float)

    # Impute
    X_home = imputer.transform(X_home)
    X_away = imputer.transform(X_away)

    # Scale
    if scaler is not None:
        X_home = scaler.transform(X_home)
        X_away = scaler.transform(X_away)

    return {'X_home': X_home, 'X_away': X_away}, y_filtered


def train_test_split_temporal(data_dict, y, test_size=0.2):
    """Temporal train/test split for all models."""
    split_idx = int((1 - test_size) * len(y))

    train_data = {}
    test_data = {}

    for name, data in data_dict.items():
        if isinstance(data, dict):
            # BT model data
            train_data[name] = {key: val[:split_idx] for key, val in data.items()}
            test_data[name] = {key: val[split_idx:] for key, val in data.items()}
        else:
            # Current model data
            train_data[name] = data[:split_idx]
            test_data[name] = data[split_idx:]

    y_train = y[:split_idx]
    y_test = y[split_idx:]

    print(f"\n{'='*60}")
    print(f"TRAIN/TEST SPLIT (Temporal)")
    print(f"{'='*60}")
    print(f"  Train: {len(y_train):,} matches ({len(y_train)/len(y):.1%})")
    print(f"  Test:  {len(y_test):,} matches ({len(y_test)/len(y):.1%})")
    print(f"  Train home win rate: {y_train.mean():.1%}")
    print(f"  Test home win rate:  {y_test.mean():.1%}")

    return train_data, test_data, y_train, y_test


def train_ensemble(base_models, X_train, y_train):
    """Train stacked ensemble."""
    ensemble = StackedEnsemble(
        base_models=base_models,
        meta_learner_C=1.0,  # Regularization for meta-learner
        cv_folds=5
    )

    ensemble.fit(X_train, y_train, verbose=True)

    return ensemble


def save_ensemble(ensemble, models_artifacts, metrics, settings):
    """Save ensemble model."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_dir = settings.BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / f"stacked_ensemble_{timestamp}.pkl"

    artifacts = {
        'ensemble': ensemble,
        'base_models_info': {
            name: {
                'type': artifacts.get('model_type', 'unknown'),
                'timestamp': artifacts.get('timestamp')
            }
            for name, artifacts in models_artifacts.items()
        },
        'metrics': metrics,
        'timestamp': timestamp,
        'model_type': 'stacked_ensemble'
    }

    joblib.dump(artifacts, model_path)

    # Also save as "latest"
    latest_path = model_dir / "stacked_ensemble_latest.pkl"
    joblib.dump(artifacts, latest_path)

    print(f"\n{'='*60}")
    print(f"MODEL SAVED")
    print(f"{'='*60}")
    print(f"  Timestamped: {model_path}")
    print(f"  Latest: {latest_path}")

    return model_path


def main():
    """Main training pipeline."""
    settings = Settings()

    print(f"\n{'#'*60}")
    print(f"# STACKED ENSEMBLE TRAINING")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}\n")

    # Load pre-trained models
    models_artifacts = load_models()

    # Load data
    xdf, y = load_data()

    # Prepare data for each model
    print("\nPreparing data for each model...")
    X_current, y_current = prepare_current_model_data(xdf, y, models_artifacts['current'])
    X_bt, y_bt = prepare_bt_model_data(xdf, y, models_artifacts['feature_bt'])

    # Verify alignment
    assert len(y_current) == len(y_bt), "Data alignment mismatch!"
    y_final = y_current

    print(f"  ✅ Current model: {X_current.shape}")
    print(f"  ✅ BT model: {X_bt['X_home'].shape} (home) + {X_bt['X_away'].shape} (away)")
    print(f"  ✅ Final samples: {len(y_final):,}")

    # Combine data for ensemble
    X_all = {
        'current': X_current,
        'feature_bt': X_bt
    }

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split_temporal(
        X_all, y_final, test_size=0.2
    )

    # Create base model dict
    # Current model is a Pipeline (not a dict), BT model is in artifacts['model']
    base_models = {
        'current': models_artifacts['current'],
        'feature_bt': models_artifacts['feature_bt']['model']
    }

    # Train ensemble
    ensemble = train_ensemble(base_models, X_train, y_train)

    # Evaluate
    metrics = ensemble.evaluate(X_test, y_test, verbose=True)

    # Save ensemble
    model_path = save_ensemble(ensemble, models_artifacts, metrics, settings)

    print(f"\n{'='*60}")
    print(f"TRAINING PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Ensemble trained and saved successfully")
    print(f"✅ Test Accuracy: {metrics['ensemble_accuracy']:.1%}")

    # Show improvement over best individual
    best_individual = max(
        metrics['individual_results'].items(),
        key=lambda x: x[1]['accuracy']
    )
    improvement = metrics['ensemble_accuracy'] - best_individual[1]['accuracy']

    print(f"✅ Best Individual: {best_individual[0]} ({best_individual[1]['accuracy']:.1%})")
    print(f"✅ Improvement: {improvement*100:+.2f} percentage points")
    print(f"✅ Ready for predictions")

    return ensemble, metrics


if __name__ == "__main__":
    ensemble, metrics = main()
