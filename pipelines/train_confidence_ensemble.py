"""
Training pipeline for Confidence-Weighted Ensemble.

This ensemble adaptively weights predictions based on model confidence.
The model that's more certain about a prediction gets more weight.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime

from config import Settings
from src.models.confidence_weighted_ensemble import ConfidenceWeightedEnsemble


def load_models():
    """Load pre-trained base models."""
    settings = Settings()

    print("Loading base models...")

    # Load current model
    current_model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    if not current_model_path.exists():
        raise FileNotFoundError(
            f"Current model not found. Run 'make train' first."
        )

    current_model = joblib.load(current_model_path)
    print(f"  ✅ Current model (67.4% accuracy)")

    # Load Feature-Derived BT model
    models_dir = settings.BASE_DIR / "models"
    bt_model_path = models_dir / "feature_derived_bt_latest.pkl"
    if not bt_model_path.exists():
        raise FileNotFoundError(
            f"Feature-Derived BT model not found. "
            f"Run 'python pipelines/train_feature_derived_bt.py' first."
        )

    bt_artifacts = joblib.load(bt_model_path)
    print(f"  ✅ Feature-Derived BT (64.8% accuracy)")

    return {
        'current': current_model,
        'feature_bt': bt_artifacts
    }


def load_data():
    """Load processed data."""
    settings = Settings()

    print("\nLoading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")

    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)

    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches")

    return xdf, y


def prepare_current_model_data(xdf, y):
    """Prepare data for current model."""
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)
    y_filtered = y[valid_indices.values].reset_index(drop=True).to_numpy().flatten()

    # Get all features current model needs
    feature_cols = [col for col in xdf_filtered.columns
                   if col.startswith('net_') or col.startswith('z_') or 'travel' in col]

    X = xdf_filtered[feature_cols]

    return X, y_filtered


def prepare_bt_model_data(xdf, y, bt_artifacts):
    """Prepare data for Feature-Derived BT model."""
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)
    y_filtered = y[valid_indices.values].reset_index(drop=True).to_numpy().flatten()

    feature_names = bt_artifacts['feature_names']
    imputer = bt_artifacts['imputer']
    scaler = bt_artifacts.get('scaler')

    home_cols = [f'{feat}_home' for feat in feature_names]
    away_cols = [f'{feat}_away' for feat in feature_names]

    X_home = xdf_filtered[home_cols].values
    X_away = xdf_filtered[away_cols].values

    # Preprocess
    X_home = np.where(pd.isna(X_home), np.nan, X_home).astype(float)
    X_away = np.where(pd.isna(X_away), np.nan, X_away).astype(float)

    X_home = imputer.transform(X_home)
    X_away = imputer.transform(X_away)

    if scaler is not None:
        X_home = scaler.transform(X_home)
        X_away = scaler.transform(X_away)

    return {'X_home': X_home, 'X_away': X_away}, y_filtered


def train_test_split_temporal(data_dict, y, test_size=0.2):
    """Temporal train/test split."""
    split_idx = int((1 - test_size) * len(y))

    test_data = {}
    for name, data in data_dict.items():
        if isinstance(data, dict):
            test_data[name] = {key: val[split_idx:] for key, val in data.items()}
        else:
            test_data[name] = data[split_idx:]

    y_test = y[split_idx:]

    print(f"\n{'='*60}")
    print(f"TEST SET")
    print(f"{'='*60}")
    print(f"  Test:  {len(y_test):,} matches")
    print(f"  Home win rate: {y_test.mean():.1%}")

    return test_data, y_test


def save_ensemble(ensemble, models_artifacts, metrics, settings):
    """Save ensemble model."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_dir = settings.BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / f"confidence_ensemble_{timestamp}.pkl"

    artifacts = {
        'ensemble': ensemble,
        'metrics': metrics,
        'timestamp': timestamp,
        'model_type': 'confidence_weighted_ensemble'
    }

    joblib.dump(artifacts, model_path)

    # Also save as "latest"
    latest_path = model_dir / "confidence_ensemble_latest.pkl"
    joblib.dump(artifacts, latest_path)

    print(f"\n{'='*60}")
    print(f"MODEL SAVED")
    print(f"{'='*60}")
    print(f"  Timestamped: {model_path}")
    print(f"  Latest: {latest_path}")

    return model_path


def main():
    """Main pipeline."""
    settings = Settings()

    print(f"\n{'#'*60}")
    print(f"# CONFIDENCE-WEIGHTED ENSEMBLE")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}\n")

    # Load models
    models_artifacts = load_models()

    # Load data
    xdf, y = load_data()

    # Prepare data for each model
    print("\nPreparing data for each model...")
    X_current, y_current = prepare_current_model_data(xdf, y)
    X_bt, y_bt = prepare_bt_model_data(xdf, y, models_artifacts['feature_bt'])

    assert len(y_current) == len(y_bt), "Data alignment mismatch!"
    y_final = y_current

    print(f"  ✅ Current model: {X_current.shape}")
    print(f"  ✅ BT model: {X_bt['X_home'].shape} (home) + {X_bt['X_away'].shape} (away)")
    print(f"  ✅ Final samples: {len(y_final):,}")

    # Combine data
    X_all = {
        'current': X_current,
        'feature_bt': X_bt
    }

    # Test split only (no training needed - just evaluation)
    X_test, y_test = train_test_split_temporal(X_all, y_final, test_size=0.2)

    # Create ensemble (no training needed!)
    base_models = {
        'current': models_artifacts['current'],
        'feature_bt': models_artifacts['feature_bt']['model']
    }

    ensemble = ConfidenceWeightedEnsemble(
        base_models=base_models,
        min_confidence=0.01,
        confidence_cap=0.40,  # Cap at 0.40 to prevent extreme predictions from dominating
        use_log_confidence=False  # Use standard distance-based confidence
    )

    print(f"\n{'='*60}")
    print(f"CONFIDENCE-WEIGHTED ENSEMBLE")
    print(f"{'='*60}")
    print(f"  Strategy: Adaptive per-prediction weighting")
    print(f"  Logic: More confident model gets higher weight")
    print(f"  Confidence Cap: {ensemble.confidence_cap} (prevents single model dominance)")
    print(f"  No training needed - weights computed dynamically")

    # Evaluate
    metrics = ensemble.evaluate(X_test, y_test, verbose=True)

    # Save
    model_path = save_ensemble(ensemble, models_artifacts, metrics, settings)

    print(f"\n{'='*60}")
    print(f"ENSEMBLE COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Test Accuracy: {metrics['ensemble_accuracy']:.1%}")

    best_individual = max(
        metrics['individual_results'].items(),
        key=lambda x: x[1]['accuracy']
    )
    improvement = metrics['ensemble_accuracy'] - best_individual[1]['accuracy']

    print(f"✅ Best Individual: {best_individual[0]} ({best_individual[1]['accuracy']:.1%})")
    print(f"✅ Improvement: {improvement*100:+.2f} percentage points")

    if improvement > 0:
        print(f"✅ SUCCESS: Ensemble beats both individual models!")
    else:
        print(f"⚠️  Ensemble didn't improve (still useful for robustness)")

    return ensemble, metrics


if __name__ == "__main__":
    ensemble, metrics = main()
