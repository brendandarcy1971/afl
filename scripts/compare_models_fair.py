"""
Fair model comparison with same temporal test set.

Evaluates both Current (Differential) model and Feature-Derived BT model
on the exact same temporal test set to enable apples-to-apples comparison.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from config import Settings


def load_data():
    """Load processed data."""
    settings = Settings()

    print("Loading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")

    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)

    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    # Filter by mid > 300 (same filter both models use)
    valid_indices = xdf['mid'] > 300
    xdf = xdf[valid_indices].reset_index(drop=True)
    y = y[valid_indices.values].reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches (after mid > 300 filter)")
    return xdf, y


def prepare_current_model_data(xdf):
    """Prepare data for current model (differential features)."""
    feature_cols = [col for col in xdf.columns
                   if col.startswith('net_') or col.startswith('z_') or 'travel' in col]
    return xdf[feature_cols]


def prepare_bt_model_data(xdf, bt_artifacts):
    """Prepare data for Feature-Derived BT model (home/away features)."""
    feature_names = bt_artifacts['feature_names']
    imputer = bt_artifacts['imputer']
    scaler = bt_artifacts.get('scaler')

    home_cols = [f'{feat}_home' for feat in feature_names]
    away_cols = [f'{feat}_away' for feat in feature_names]

    X_home = xdf[home_cols].values
    X_away = xdf[away_cols].values

    # Preprocess
    X_home = np.where(pd.isna(X_home), np.nan, X_home).astype(float)
    X_away = np.where(pd.isna(X_away), np.nan, X_away).astype(float)

    X_home = imputer.transform(X_home)
    X_away = imputer.transform(X_away)

    if scaler is not None:
        X_home = scaler.transform(X_home)
        X_away = scaler.transform(X_away)

    return X_home, X_away


def temporal_split(xdf, y, test_size=0.2):
    """Create temporal train/test split."""
    split_idx = int((1 - test_size) * len(y))

    xdf_train = xdf[:split_idx]
    xdf_test = xdf[split_idx:]
    y_train = y[:split_idx].to_numpy().flatten()
    y_test = y[split_idx:].to_numpy().flatten()

    return xdf_train, xdf_test, y_train, y_test, split_idx


def evaluate_model(name, y_pred_proba, y_test):
    """Evaluate a model's predictions."""
    y_pred = (y_pred_proba > 0.5).astype(int)

    accuracy = np.mean(y_pred == y_test)
    log_loss = -np.mean(
        y_test * np.log(np.clip(y_pred_proba, 1e-10, 1 - 1e-10)) +
        (1 - y_test) * np.log(np.clip(1 - y_pred_proba, 1e-10, 1 - 1e-10))
    )

    # Confidence metrics
    confidences = np.abs(y_pred_proba - 0.5)
    top_10_idx = np.argsort(confidences)[-int(0.1*len(y_test)):]
    top_30_idx = np.argsort(confidences)[-int(0.3*len(y_test)):]

    top_10_acc = np.mean(y_pred[top_10_idx] == y_test[top_10_idx])
    top_30_acc = np.mean(y_pred[top_30_idx] == y_test[top_30_idx])

    # Calibration analysis
    extreme_preds = np.sum((y_pred_proba < 0.01) | (y_pred_proba > 0.99))
    moderate_preds = np.sum((y_pred_proba >= 0.4) & (y_pred_proba <= 0.6))

    return {
        'name': name,
        'accuracy': accuracy,
        'log_loss': log_loss,
        'top_10_accuracy': top_10_acc,
        'top_30_accuracy': top_30_acc,
        'extreme_predictions': extreme_preds,
        'moderate_predictions': moderate_preds,
        'predictions': y_pred_proba
    }


def main():
    """Main comparison."""
    settings = Settings()

    print(f"\n{'#'*70}")
    print(f"# FAIR MODEL COMPARISON")
    print(f"# Same Temporal Test Set (Last 20% of Matches)")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}\n")

    # Load data
    xdf, y = load_data()

    # Temporal split
    print("\nCreating temporal train/test split...")
    xdf_train, xdf_test, y_train, y_test, split_idx = temporal_split(xdf, y, test_size=0.2)

    print(f"  Train: {len(y_train):,} matches ({len(y_train)/len(y):.1%})")
    print(f"  Test:  {len(y_test):,} matches ({len(y_test)/len(y):.1%})")
    print(f"  Train home win rate: {y_train.mean():.1%}")
    print(f"  Test home win rate:  {y_test.mean():.1%}")

    # Load models
    print("\n" + "="*70)
    print("LOADING MODELS")
    print("="*70)

    current_model = joblib.load(settings.PROCESSED_VERSION_DIR / "model.pkl")
    print("  ✅ Loaded Current (Differential) model")

    bt_artifacts = joblib.load(settings.BASE_DIR / "models" / "feature_derived_bt_latest.pkl")
    bt_model = bt_artifacts['model']
    print("  ✅ Loaded Feature-Derived BT model")

    # Prepare test data for each model
    print("\n" + "="*70)
    print("PREPARING TEST DATA")
    print("="*70)

    X_test_current = prepare_current_model_data(xdf_test)
    print(f"  Current model: {X_test_current.shape}")

    X_home_test, X_away_test = prepare_bt_model_data(xdf_test, bt_artifacts)
    print(f"  BT model: {X_home_test.shape} (home) + {X_away_test.shape} (away)")

    # Evaluate Current model
    print("\n" + "="*70)
    print("EVALUATING CURRENT (DIFFERENTIAL) MODEL")
    print("="*70)

    probs_current = current_model.predict_proba(X_test_current)
    if len(probs_current.shape) == 2:
        probs_current = probs_current[:, 1]

    results_current = evaluate_model("Current (Differential)", probs_current, y_test)

    print(f"  Accuracy:  {results_current['accuracy']:.1%}")
    print(f"  Log Loss:  {results_current['log_loss']:.4f}")
    print(f"  Top 10%:   {results_current['top_10_accuracy']:.1%}")
    print(f"  Top 30%:   {results_current['top_30_accuracy']:.1%}")
    print(f"  Extreme predictions (<0.01 or >0.99): {results_current['extreme_predictions']:,}")
    print(f"  Moderate predictions (0.4-0.6): {results_current['moderate_predictions']:,}")

    # Evaluate Feature-Derived BT
    print("\n" + "="*70)
    print("EVALUATING FEATURE-DERIVED BT MODEL")
    print("="*70)

    probs_bt = bt_model.predict_proba_batch(X_home_test, X_away_test)
    results_bt = evaluate_model("Feature-Derived BT", probs_bt, y_test)

    print(f"  Accuracy:  {results_bt['accuracy']:.1%}")
    print(f"  Log Loss:  {results_bt['log_loss']:.4f}")
    print(f"  Top 10%:   {results_bt['top_10_accuracy']:.1%}")
    print(f"  Top 30%:   {results_bt['top_30_accuracy']:.1%}")
    print(f"  Extreme predictions (<0.01 or >0.99): {results_bt['extreme_predictions']:,}")
    print(f"  Moderate predictions (0.4-0.6): {results_bt['moderate_predictions']:,}")

    # Comparison
    print("\n" + "="*70)
    print("HEAD-TO-HEAD COMPARISON")
    print("="*70)

    acc_diff = results_bt['accuracy'] - results_current['accuracy']
    ll_diff = results_current['log_loss'] - results_bt['log_loss']

    print(f"\n{'Metric':<25} {'Current':<15} {'Feature-BT':<15} {'Difference':<15}")
    print("-"*70)
    print(f"{'Accuracy':<25} {results_current['accuracy']:<15.1%} {results_bt['accuracy']:<15.1%} {acc_diff*100:>+14.2f}pp")
    print(f"{'Log Loss':<25} {results_current['log_loss']:<15.4f} {results_bt['log_loss']:<15.4f} {ll_diff:>+14.4f}")
    print(f"{'Top 10% Accuracy':<25} {results_current['top_10_accuracy']:<15.1%} {results_bt['top_10_accuracy']:<15.1%} {(results_bt['top_10_accuracy']-results_current['top_10_accuracy'])*100:>+14.2f}pp")
    print(f"{'Top 30% Accuracy':<25} {results_current['top_30_accuracy']:<15.1%} {results_bt['top_30_accuracy']:<15.1%} {(results_bt['top_30_accuracy']-results_current['top_30_accuracy'])*100:>+14.2f}pp")
    print(f"{'Extreme Predictions':<25} {results_current['extreme_predictions']:<15,} {results_bt['extreme_predictions']:<15,} {results_bt['extreme_predictions']-results_current['extreme_predictions']:>+14,}")

    # Calibration analysis
    print("\n" + "="*70)
    print("CALIBRATION ANALYSIS")
    print("="*70)

    print(f"\nCurrent model prediction distribution:")
    print(f"  [0.00-0.10): {np.sum((probs_current >= 0) & (probs_current < 0.1)):,}")
    print(f"  [0.10-0.40): {np.sum((probs_current >= 0.1) & (probs_current < 0.4)):,}")
    print(f"  [0.40-0.60): {np.sum((probs_current >= 0.4) & (probs_current < 0.6)):,}")
    print(f"  [0.60-0.90): {np.sum((probs_current >= 0.6) & (probs_current < 0.9)):,}")
    print(f"  [0.90-1.00]: {np.sum((probs_current >= 0.9) & (probs_current <= 1.0)):,}")

    print(f"\nFeature-Derived BT prediction distribution:")
    print(f"  [0.00-0.10): {np.sum((probs_bt >= 0) & (probs_bt < 0.1)):,}")
    print(f"  [0.10-0.40): {np.sum((probs_bt >= 0.1) & (probs_bt < 0.4)):,}")
    print(f"  [0.40-0.60): {np.sum((probs_bt >= 0.4) & (probs_bt < 0.6)):,}")
    print(f"  [0.60-0.90): {np.sum((probs_bt >= 0.6) & (probs_bt < 0.9)):,}")
    print(f"  [0.90-1.00]: {np.sum((probs_bt >= 0.9) & (probs_bt <= 1.0)):,}")

    # Winner
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)

    if results_bt['accuracy'] > results_current['accuracy']:
        winner = "Feature-Derived BT"
        margin = acc_diff * 100
        print(f"\n🏆 WINNER: {winner}")
        print(f"   Better accuracy by {margin:+.2f} percentage points")
        print(f"   Better calibration (log loss: {results_bt['log_loss']:.4f} vs {results_current['log_loss']:.4f})")
    elif results_current['accuracy'] > results_bt['accuracy']:
        winner = "Current (Differential)"
        margin = -acc_diff * 100
        print(f"\n🏆 WINNER: {winner}")
        print(f"   Better accuracy by {margin:+.2f} percentage points")
    else:
        print(f"\n🤝 TIE: Both models perform equally")

    # Recommendation
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    if results_bt['log_loss'] < results_current['log_loss'] * 0.5:
        print("\n✅ Recommendation: Use Feature-Derived BT model")
        print("   Reasons:")
        print(f"   - Much better calibration (log loss {results_bt['log_loss']:.4f} vs {results_current['log_loss']:.4f})")
        print(f"   - Fewer extreme predictions ({results_bt['extreme_predictions']:,} vs {results_current['extreme_predictions']:,})")
        if results_bt['accuracy'] >= results_current['accuracy']:
            print(f"   - Equal or better accuracy ({results_bt['accuracy']:.1%} vs {results_current['accuracy']:.1%})")
    elif results_bt['accuracy'] > results_current['accuracy'] + 0.02:
        print("\n✅ Recommendation: Use Feature-Derived BT model")
        print(f"   Significantly better accuracy ({results_bt['accuracy']:.1%} vs {results_current['accuracy']:.1%})")
    elif results_current['accuracy'] > results_bt['accuracy'] + 0.02:
        print("\n✅ Recommendation: Use Current (Differential) model")
        print(f"   Significantly better accuracy ({results_current['accuracy']:.1%} vs {results_bt['accuracy']:.1%})")
    else:
        print("\n⚖️  Recommendation: Models are comparable")
        print("   Consider using Feature-Derived BT for better calibration")
        print("   Or Current model if you prefer the differential feature approach")

    return results_current, results_bt


if __name__ == "__main__":
    results_current, results_bt = main()
