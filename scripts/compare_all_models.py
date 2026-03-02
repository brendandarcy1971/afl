"""
Compare all three models using stratified random split (non-temporal).

Models:
1. Current (Differential + Z-scores): 23 features
2. Feature-Derived BT: 7 home/away features
3. Ranking-Based: 15 ranking features

This tests generalization on a mixed time distribution rather than pure future prediction.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from config import Settings
from sklearn.model_selection import train_test_split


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

    # Filter by mid > 300 (same filter all models use)
    valid_indices = xdf['mid'] > 300
    xdf = xdf[valid_indices].reset_index(drop=True)
    y = y[valid_indices.values].reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches (after mid > 300 filter)")
    return xdf, y


def prepare_current_model_data(xdf):
    """Prepare data for current model (differential + z-score features)."""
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


def prepare_ranking_model_data(xdf, ranking_artifacts):
    """Prepare data for Ranking-Based model."""
    feature_names = ranking_artifacts['feature_names']
    imputer = ranking_artifacts['imputer']
    scaler = ranking_artifacts['scaler']

    # Convert z-scores to rankings (same logic as training)
    z_cols = [col for col in xdf.columns if col.startswith('z_')]
    xdf_ranked = xdf.copy()

    for z_col in z_cols:
        parts = z_col.split('_')
        team = parts[1]  # 'home' or 'away'
        feature = '_'.join(parts[2:])
        rank_col = f'rank_{team}_{feature}'
        xdf_ranked[rank_col] = xdf[z_col].rank(method='average', ascending=False)

    # Get ranking features + travel
    rank_cols = [col for col in xdf_ranked.columns if col.startswith('rank_')]
    travel_cols = [col for col in xdf.columns if 'travel' in col]
    feature_cols = rank_cols + travel_cols

    X = xdf_ranked[feature_cols]

    # Apply preprocessing
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    return X_scaled


def stratified_split(X, y, test_size=0.2, random_state=42):
    """Stratified random train/test split."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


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
    print(f"# COMPARE ALL MODELS - STRATIFIED RANDOM SPLIT")
    print(f"# Current vs Feature-Derived BT vs Ranking-Based")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}\n")

    # Load data
    xdf, y = load_data()

    # Stratified split (20% test, preserves class distribution)
    print(f"\n{'='*70}")
    print(f"STRATIFIED RANDOM SPLIT")
    print(f"{'='*70}")

    # We'll use indices to split, then apply to each model's data
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=42
    )

    y_train = y.iloc[train_idx].values
    y_test = y.iloc[test_idx].values

    print(f"  Train: {len(y_train):,} matches ({len(y_train)/len(y):.1%})")
    print(f"  Test:  {len(y_test):,} matches ({len(y_test)/len(y):.1%})")
    print(f"  Train home win rate: {y_train.mean():.1%}")
    print(f"  Test home win rate:  {y_test.mean():.1%}")
    print(f"  Random state: 42 (reproducible)")

    # Load models
    print(f"\n{'='*70}")
    print(f"LOADING MODELS")
    print(f"{'='*70}")

    current_model = joblib.load(settings.PROCESSED_VERSION_DIR / "model.pkl")
    print(f"  ✅ Current (Differential + Z-scores): 23 features")

    bt_artifacts = joblib.load(settings.BASE_DIR / "models" / "feature_derived_bt_latest.pkl")
    bt_model = bt_artifacts['model']
    print(f"  ✅ Feature-Derived BT: 7 home/away features")

    ranking_artifacts = joblib.load(settings.BASE_DIR / "models" / "ranking_based_latest.pkl")
    ranking_model = ranking_artifacts['model']
    print(f"  ✅ Ranking-Based: 15 ranking features")

    # Prepare test data for each model
    print(f"\n{'='*70}")
    print(f"PREPARING TEST DATA")
    print(f"{'='*70}")

    # Current model
    X_current = prepare_current_model_data(xdf)
    X_current_test = X_current.iloc[test_idx]
    print(f"  Current model: {X_current_test.shape}")

    # BT model
    X_home, X_away = prepare_bt_model_data(xdf, bt_artifacts)
    X_home_test = X_home[test_idx]
    X_away_test = X_away[test_idx]
    print(f"  BT model: {X_home_test.shape} (home) + {X_away_test.shape} (away)")

    # Ranking model
    X_ranking = prepare_ranking_model_data(xdf, ranking_artifacts)
    X_ranking_test = X_ranking[test_idx]
    print(f"  Ranking model: {X_ranking_test.shape}")

    # Evaluate all models
    results = {}

    # 1. Current Model
    print(f"\n{'='*70}")
    print(f"EVALUATING CURRENT MODEL")
    print(f"{'='*70}")

    probs_current = current_model.predict_proba(X_current_test)
    if len(probs_current.shape) == 2:
        probs_current = probs_current[:, 1]

    results['current'] = evaluate_model("Current (Differential + Z-scores)", probs_current, y_test)

    print(f"  Accuracy:  {results['current']['accuracy']:.1%}")
    print(f"  Log Loss:  {results['current']['log_loss']:.4f}")
    print(f"  Top 10%:   {results['current']['top_10_accuracy']:.1%}")
    print(f"  Top 30%:   {results['current']['top_30_accuracy']:.1%}")
    print(f"  Extreme predictions: {results['current']['extreme_predictions']:,}")

    # 2. Feature-Derived BT
    print(f"\n{'='*70}")
    print(f"EVALUATING FEATURE-DERIVED BT MODEL")
    print(f"{'='*70}")

    probs_bt = bt_model.predict_proba_batch(X_home_test, X_away_test)
    results['bt'] = evaluate_model("Feature-Derived BT", probs_bt, y_test)

    print(f"  Accuracy:  {results['bt']['accuracy']:.1%}")
    print(f"  Log Loss:  {results['bt']['log_loss']:.4f}")
    print(f"  Top 10%:   {results['bt']['top_10_accuracy']:.1%}")
    print(f"  Top 30%:   {results['bt']['top_30_accuracy']:.1%}")
    print(f"  Extreme predictions: {results['bt']['extreme_predictions']:,}")

    # 3. Ranking-Based
    print(f"\n{'='*70}")
    print(f"EVALUATING RANKING-BASED MODEL")
    print(f"{'='*70}")

    probs_ranking = ranking_model.predict_proba(X_ranking_test)
    if len(probs_ranking.shape) == 2:
        probs_ranking = probs_ranking[:, 1]

    results['ranking'] = evaluate_model("Ranking-Based", probs_ranking, y_test)

    print(f"  Accuracy:  {results['ranking']['accuracy']:.1%}")
    print(f"  Log Loss:  {results['ranking']['log_loss']:.4f}")
    print(f"  Top 10%:   {results['ranking']['top_10_accuracy']:.1%}")
    print(f"  Top 30%:   {results['ranking']['top_30_accuracy']:.1%}")
    print(f"  Extreme predictions: {results['ranking']['extreme_predictions']:,}")

    # Comparison table
    print(f"\n{'='*70}")
    print(f"HEAD-TO-HEAD COMPARISON")
    print(f"{'='*70}")

    print(f"\n{'Metric':<30} {'Current':<15} {'Feature-BT':<15} {'Ranking':<15}")
    print("-"*75)
    print(f"{'Features':<30} {23:<15} {7:<15} {15:<15}")
    print(f"{'Accuracy':<30} {results['current']['accuracy']:<15.1%} {results['bt']['accuracy']:<15.1%} {results['ranking']['accuracy']:<15.1%}")
    print(f"{'Log Loss':<30} {results['current']['log_loss']:<15.4f} {results['bt']['log_loss']:<15.4f} {results['ranking']['log_loss']:<15.4f}")
    print(f"{'Top 10% Accuracy':<30} {results['current']['top_10_accuracy']:<15.1%} {results['bt']['top_10_accuracy']:<15.1%} {results['ranking']['top_10_accuracy']:<15.1%}")
    print(f"{'Top 30% Accuracy':<30} {results['current']['top_30_accuracy']:<15.1%} {results['bt']['top_30_accuracy']:<15.1%} {results['ranking']['top_30_accuracy']:<15.1%}")
    print(f"{'Extreme Predictions':<30} {results['current']['extreme_predictions']:<15,} {results['bt']['extreme_predictions']:<15,} {results['ranking']['extreme_predictions']:<15,}")

    # Find winner
    print(f"\n{'='*70}")
    print(f"RANKING BY ACCURACY")
    print(f"{'='*70}")

    sorted_by_acc = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    for rank, (model_name, model_results) in enumerate(sorted_by_acc, 1):
        emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
        print(f"  {emoji} #{rank}: {model_results['name']:<35} {model_results['accuracy']:.1%}")

    print(f"\n{'='*70}")
    print(f"RANKING BY LOG LOSS (lower is better)")
    print(f"{'='*70}")

    sorted_by_ll = sorted(results.items(), key=lambda x: x[1]['log_loss'])
    for rank, (model_name, model_results) in enumerate(sorted_by_ll, 1):
        emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"
        print(f"  {emoji} #{rank}: {model_results['name']:<35} {model_results['log_loss']:.4f}")

    # Calibration comparison
    print(f"\n{'='*70}")
    print(f"CALIBRATION ANALYSIS")
    print(f"{'='*70}")

    for model_name, model_results in results.items():
        probs = model_results['predictions']
        print(f"\n{model_results['name']} prediction distribution:")
        print(f"  [0.00-0.10): {np.sum((probs >= 0) & (probs < 0.1)):,}")
        print(f"  [0.10-0.40): {np.sum((probs >= 0.1) & (probs < 0.4)):,}")
        print(f"  [0.40-0.60): {np.sum((probs >= 0.4) & (probs < 0.6)):,}")
        print(f"  [0.60-0.90): {np.sum((probs >= 0.6) & (probs < 0.9)):,}")
        print(f"  [0.90-1.00]: {np.sum((probs >= 0.9) & (probs <= 1.0)):,}")

    # Conclusion
    print(f"\n{'='*70}")
    print(f"CONCLUSION")
    print(f"{'='*70}")

    winner = sorted_by_acc[0]
    winner_name = winner[1]['name']
    winner_acc = winner[1]['accuracy']

    print(f"\n🏆 WINNER: {winner_name}")
    print(f"   Accuracy: {winner_acc:.1%}")
    print(f"   Log Loss: {winner[1]['log_loss']:.4f}")

    # Performance comparison with temporal split
    print(f"\n{'='*70}")
    print(f"STRATIFIED vs TEMPORAL SPLIT COMPARISON")
    print(f"{'='*70}")
    print(f"\nThis shows how models perform on:")
    print(f"  - Stratified: Mixed time periods (random 80/20 split)")
    print(f"  - Temporal: Future prediction (last 20% of matches)")
    print(f"\nStratified split typically shows HIGHER accuracy because:")
    print(f"  - Test data includes matches from all time periods")
    print(f"  - No distribution shift from early to late matches")
    print(f"  - More similar to training distribution")
    print(f"\nTemporal split is HARDER because:")
    print(f"  - Tests pure future prediction ability")
    print(f"  - Must handle any changes in game patterns over time")
    print(f"  - More realistic for real-world deployment")

    return results


if __name__ == "__main__":
    results = main()
