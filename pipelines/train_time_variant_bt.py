"""
Training pipeline for Time-Variant Bradley-Terry model.

This script trains a Bradley-Terry model where:
1. Team strengths are derived from features (like feature_derived_bt)
2. Time-variant adjustments capture recent form via exponential decay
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
from sklearn.preprocessing import StandardScaler

from config import Settings
from src.models.time_variant_bt import TimeVariantBT


def load_data():
    """Load processed features, outcomes, and team names."""
    settings = Settings()

    print("Loading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")

    # Reset indexes to ensure alignment
    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)

    # Extract just the outcome column we need
    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    # Merge team names from match data
    # mdf has team_1_team_name and team_2_team_name
    # team_1 is home team (based on home_team_won in ydf)
    team_names = mdf[['mid', 'team_1_team_name', 'team_2_team_name']].copy()
    team_names = team_names.rename(columns={
        'team_1_team_name': 'home_team',
        'team_2_team_name': 'away_team'
    })

    xdf = xdf.merge(team_names, on='mid', how='left')

    print(f"✅ Loaded {len(xdf):,} matches (after removing NA outcomes)")
    return xdf, y


def prepare_features(xdf, ydf):
    """
    Extract home/away feature matrices and temporal information.

    Returns:
        Tuple of (X_home, X_away, y, match_dates, team_ids_home, team_ids_away, feature_names)
    """
    # Feature names (same as feature_derived_bt)
    team_strength_features = [
        'fantasy6',
        'disposal6',
        'inexperience',
        'team_won',
        'team_margin',
        'team_more_shots',
        'team_shot_margin'
    ]

    # Extract home and away feature matrices
    home_cols = [f'{feat}_home' for feat in team_strength_features]
    away_cols = [f'{feat}_away' for feat in team_strength_features]

    # Verify columns exist
    missing_home = [col for col in home_cols if col not in xdf.columns]
    missing_away = [col for col in away_cols if col not in xdf.columns]

    if missing_home or missing_away:
        print(f"\n❌ ERROR: Missing columns!")
        print(f"  Missing home: {missing_home}")
        print(f"  Missing away: {missing_away}")
        raise ValueError("Required columns not found in xdf")

    # Filter matches for stability
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)
    y_filtered = ydf[valid_indices.values].reset_index(drop=True)

    X_home = xdf_filtered[home_cols].values
    X_away = xdf_filtered[away_cols].values
    y = y_filtered.to_numpy().flatten()

    # Extract temporal information
    match_dates = xdf_filtered['mid'].values  # Use match ID as temporal ordering
    team_ids_home = xdf_filtered['home_team'].values
    team_ids_away = xdf_filtered['away_team'].values

    print(f"\n{'='*60}")
    print(f"FEATURE PREPARATION")
    print(f"{'='*60}")
    print(f"  Total matches: {len(xdf):,}")
    print(f"  After filtering (mid > 300): {len(xdf_filtered):,}")
    print(f"  Features per team: {len(team_strength_features)}")
    print(f"  Feature list: {', '.join(team_strength_features)}")
    print(f"  Unique teams: {len(set(team_ids_home) | set(team_ids_away))}")

    return X_home, X_away, y, match_dates, team_ids_home, team_ids_away, team_strength_features


def train_test_split_temporal(X_home, X_away, y, match_dates, team_ids_home, team_ids_away, test_size=0.2):
    """
    Temporal train/test split.

    Returns:
        Tuple of train and test data
    """
    split_idx = int((1 - test_size) * len(y))

    X_home_train = X_home[:split_idx]
    X_away_train = X_away[:split_idx]
    y_train = y[:split_idx]
    dates_train = match_dates[:split_idx]
    home_ids_train = team_ids_home[:split_idx]
    away_ids_train = team_ids_away[:split_idx]

    X_home_test = X_home[split_idx:]
    X_away_test = X_away[split_idx:]
    y_test = y[split_idx:]
    dates_test = match_dates[split_idx:]
    home_ids_test = team_ids_home[split_idx:]
    away_ids_test = team_ids_away[split_idx:]

    print(f"\n{'='*60}")
    print(f"TRAIN/TEST SPLIT (Temporal)")
    print(f"{'='*60}")
    print(f"  Train: {len(y_train):,} matches ({len(y_train)/len(y):.1%})")
    print(f"  Test:  {len(y_test):,} matches ({len(y_test)/len(y):.1%})")
    print(f"  Train home win rate: {y_train.mean():.1%}")
    print(f"  Test home win rate:  {y_test.mean():.1%}")

    return (X_home_train, X_away_train, y_train, dates_train, home_ids_train, away_ids_train,
            X_home_test, X_away_test, y_test, dates_test, home_ids_test, away_ids_test)


def impute_and_scale(X_home_train, X_away_train, X_home_test, X_away_test):
    """Handle missing values and scale features."""
    # Convert pandas NA to numpy nan
    X_home_train = np.where(pd.isna(X_home_train), np.nan, X_home_train).astype(float)
    X_away_train = np.where(pd.isna(X_away_train), np.nan, X_away_train).astype(float)
    X_home_test = np.where(pd.isna(X_home_test), np.nan, X_home_test).astype(float)
    X_away_test = np.where(pd.isna(X_away_test), np.nan, X_away_test).astype(float)

    # Impute
    imputer = SimpleImputer(strategy='mean')
    imputer.fit(np.vstack([X_home_train, X_away_train]))

    X_home_train = imputer.transform(X_home_train)
    X_away_train = imputer.transform(X_away_train)
    X_home_test = imputer.transform(X_home_test)
    X_away_test = imputer.transform(X_away_test)

    print(f"\n✅ Imputed missing values using mean strategy")

    # Scale
    scaler = StandardScaler()
    scaler.fit(np.vstack([X_home_train, X_away_train]))

    X_home_train = scaler.transform(X_home_train)
    X_away_train = scaler.transform(X_away_train)
    X_home_test = scaler.transform(X_home_test)
    X_away_test = scaler.transform(X_away_test)

    print(f"✅ Standardized features (mean=0, std=1)")

    return X_home_train, X_away_train, X_home_test, X_away_test, imputer, scaler


def train_model(X_home_train, X_away_train, y_train, dates_train, home_ids_train, away_ids_train, feature_names):
    """Train Time-Variant Bradley-Terry model."""
    model = TimeVariantBT(
        feature_names=feature_names,
        learning_rate=0.01,
        l2_regularization=0.01,
        max_iterations=1000,
        batch_size=128,
        convergence_threshold=1e-5,
        patience=10,
        decay_factor=0.9,  # Gentle decay (0.9 = recent matches weighted ~10% more)
        lookback_window=10  # Consider last 10 matches
    )

    model.fit_with_time_variance(
        X_home_train, X_away_train, y_train,
        dates_train, home_ids_train, away_ids_train,
        verbose=True
    )

    return model


def evaluate_model(model, X_home_test, X_away_test, y_test, home_ids_test, away_ids_test):
    """Evaluate model on test set."""
    print(f"\n{'='*60}")
    print(f"TEST SET EVALUATION")
    print(f"{'='*60}")

    # Predictions with time-variant adjustments
    y_pred_proba = model.predict_proba_batch_with_adjustment(
        X_home_test, X_away_test, home_ids_test, away_ids_test
    )
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Also get base predictions (without time-variance) for comparison
    y_pred_proba_base = model.predict_proba_batch(X_home_test, X_away_test)
    y_pred_base = (y_pred_proba_base > 0.5).astype(int)

    # Metrics
    accuracy = np.mean(y_pred == y_test)
    accuracy_base = np.mean(y_pred_base == y_test)

    log_loss = -np.mean(
        y_test * np.log(y_pred_proba + 1e-10) +
        (1 - y_test) * np.log(1 - y_pred_proba + 1e-10)
    )

    log_loss_base = -np.mean(
        y_test * np.log(y_pred_proba_base + 1e-10) +
        (1 - y_test) * np.log(1 - y_pred_proba_base + 1e-10)
    )

    print(f"With Time-Variance:")
    print(f"  Accuracy: {accuracy:.1%}")
    print(f"  Log Loss: {log_loss:.4f}")

    print(f"\nWithout Time-Variance (base model):")
    print(f"  Accuracy: {accuracy_base:.1%}")
    print(f"  Log Loss: {log_loss_base:.4f}")

    print(f"\nImprovement from Time-Variance:")
    print(f"  Accuracy: {(accuracy - accuracy_base)*100:+.2f} percentage points")
    print(f"  Log Loss: {(log_loss_base - log_loss):+.4f} (lower is better)")

    # High confidence predictions
    top_10_pct_idx = np.argsort(np.abs(y_pred_proba - 0.5))[-int(0.1*len(y_test)):]
    top_30_pct_idx = np.argsort(np.abs(y_pred_proba - 0.5))[-int(0.3*len(y_test)):]

    top_10_accuracy = np.mean(y_pred[top_10_pct_idx] == y_test[top_10_pct_idx])
    top_30_accuracy = np.mean(y_pred[top_30_pct_idx] == y_test[top_30_pct_idx])

    print(f"\nHigh Confidence Predictions:")
    print(f"  Top 10% Accuracy: {top_10_accuracy:.1%}")
    print(f"  Top 30% Accuracy: {top_30_accuracy:.1%}")

    return {
        'accuracy': accuracy,
        'accuracy_base': accuracy_base,
        'log_loss': log_loss,
        'log_loss_base': log_loss_base,
        'top_10_accuracy': top_10_accuracy,
        'top_30_accuracy': top_30_accuracy,
        'predictions': y_pred_proba,
        'predictions_base': y_pred_proba_base
    }


def print_feature_importance(model):
    """Print feature importance table."""
    print(f"\n{'='*60}")
    print(f"TEAM STRENGTH DRIVERS (Feature Importance)")
    print(f"{'='*60}")

    importance = model.get_feature_importance()

    # Sort by absolute value
    sorted_features = sorted(
        importance.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )

    print(f"{'Feature':<30} {'Weight':>12} {'Abs Weight':>12}")
    print(f"{'-'*60}")

    for feature, weight in sorted_features:
        abs_weight = abs(weight)
        sign = "+" if weight >= 0 else "-"
        print(f"{feature:<30} {sign}{abs(weight):>11.6f} {abs_weight:>12.6f}")


def save_model(model, imputer, scaler, feature_names, metrics, settings):
    """Save model artifacts."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_dir = settings.BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / f"time_variant_bt_{timestamp}.pkl"

    artifacts = {
        'model': model,
        'feature_names': feature_names,
        'imputer': imputer,
        'scaler': scaler,
        'metrics': metrics,
        'timestamp': timestamp,
        'model_type': 'time_variant_bradley_terry'
    }

    joblib.dump(artifacts, model_path)

    # Also save as "latest"
    latest_path = model_dir / "time_variant_bt_latest.pkl"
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
    print(f"# TIME-VARIANT BRADLEY-TERRY MODEL TRAINING")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}\n")

    # Load data
    xdf, ydf = load_data()

    # Prepare features
    X_home, X_away, y, match_dates, team_ids_home, team_ids_away, feature_names = prepare_features(xdf, ydf)

    # Train/test split
    (X_home_train, X_away_train, y_train, dates_train, home_ids_train, away_ids_train,
     X_home_test, X_away_test, y_test, dates_test, home_ids_test, away_ids_test) = train_test_split_temporal(
        X_home, X_away, y, match_dates, team_ids_home, team_ids_away, test_size=0.2
    )

    # Impute and scale
    X_home_train, X_away_train, X_home_test, X_away_test, imputer, scaler = impute_and_scale(
        X_home_train, X_away_train, X_home_test, X_away_test
    )

    # Train model
    model = train_model(X_home_train, X_away_train, y_train, dates_train, home_ids_train, away_ids_train, feature_names)

    # Evaluate
    metrics = evaluate_model(model, X_home_test, X_away_test, y_test, home_ids_test, away_ids_test)

    # Feature importance
    print_feature_importance(model)

    # Save model
    model_path = save_model(model, imputer, scaler, feature_names, metrics, settings)

    print(f"\n{'='*60}")
    print(f"TRAINING PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Model trained and saved successfully")
    print(f"✅ Test Accuracy (with time-variance): {metrics['accuracy']:.1%}")
    print(f"✅ Test Accuracy (base model): {metrics['accuracy_base']:.1%}")
    print(f"✅ Improvement: {(metrics['accuracy'] - metrics['accuracy_base'])*100:+.2f} pp")
    print(f"✅ Ready for predictions")

    return model, metrics


if __name__ == "__main__":
    model, metrics = main()
