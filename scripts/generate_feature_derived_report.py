"""
Generate comprehensive report for Feature-Derived Bradley-Terry model.

This script creates a detailed report similar to detailed_model_report_*.txt
but specifically for the feature-derived model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from typing import Dict, Tuple

from config import Settings


def load_model_and_data():
    """Load model and test data."""
    settings = Settings()

    # Load model
    model_path = settings.BASE_DIR / "models" / "feature_derived_bt_latest.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run 'python pipelines/train_feature_derived_bt.py' first."
        )

    artifacts = joblib.load(model_path)
    model = artifacts['model']
    imputer = artifacts['imputer']
    scaler = artifacts.get('scaler')
    feature_names = artifacts['feature_names']
    metrics = artifacts.get('metrics', {})

    # Load data
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")

    # Reset indexes and extract outcome
    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)
    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    return model, imputer, scaler, feature_names, metrics, xdf, y


def prepare_data(xdf, y, feature_names, imputer, scaler):
    """Prepare train/test splits."""
    # Extract features
    home_cols = [f'{feat}_home' for feat in feature_names]
    away_cols = [f'{feat}_away' for feat in feature_names]

    # Filter first
    valid_indices = xdf['mid'] > 300
    xdf_filtered = xdf[valid_indices].reset_index(drop=True)

    # y is already a Series from load_model_and_data, filter using boolean indexing
    y_filtered = y[valid_indices.values].reset_index(drop=True)

    X_home = xdf_filtered[home_cols].values
    X_away = xdf_filtered[away_cols].values

    # Ensure y is 1D numpy array
    y_array = y_filtered.to_numpy().flatten()

    # Convert pandas NA to numpy nan
    X_home = np.where(pd.isna(X_home), np.nan, X_home).astype(float)
    X_away = np.where(pd.isna(X_away), np.nan, X_away).astype(float)

    # Impute
    X_home = imputer.transform(X_home)
    X_away = imputer.transform(X_away)

    # Scale
    if scaler is not None:
        X_home = scaler.transform(X_home)
        X_away = scaler.transform(X_away)

    # Split based on FILTERED length
    split_idx = int(0.8 * len(y_array))

    return {
        'X_home_train': X_home[:split_idx],
        'X_away_train': X_away[:split_idx],
        'y_train': y_array[:split_idx],
        'X_home_test': X_home[split_idx:],
        'X_away_test': X_away[split_idx:],
        'y_test': y_array[split_idx:],
        'split_idx': split_idx,
        'total_samples': len(y_array)
    }


def generate_report_header(settings):
    """Generate report header."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = []
    lines.append("="*70)
    lines.append("FEATURE-DERIVED BRADLEY-TERRY MODEL - DETAILED REPORT")
    lines.append("="*70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Model Type: Feature-Derived Bradley-Terry")
    lines.append(f"Data Version: {settings.CURRENT_VERSION}")
    lines.append("")
    return "\n".join(lines)


def generate_dataset_overview(xdf, ydf, data_splits):
    """Generate dataset overview section."""
    lines = []
    lines.append("📊 DATASET OVERVIEW & COVERAGE")
    lines.append("="*70)
    lines.append(f"Full Dataset:")
    lines.append(f"  Total Matches:          {len(xdf):,}")
    lines.append(f"  Year Range:             1995-2025")
    lines.append(f"  After Filtering:        {data_splits['total_samples']:,}")
    lines.append("")
    lines.append(f"Train/Test Split:")
    lines.append(f"  Training set:           {len(data_splits['y_train']):,} matches "
                 f"({len(data_splits['y_train'])/data_splits['total_samples']:.1%})")
    lines.append(f"  Test set:               {len(data_splits['y_test']):,} matches "
                 f"({len(data_splits['y_test'])/data_splits['total_samples']:.1%})")
    lines.append(f"  Test home wins:         {int(data_splits['y_test'].sum())} "
                 f"({data_splits['y_test'].mean():.1%})")
    lines.append(f"  Test away wins:         {int((1-data_splits['y_test']).sum())} "
                 f"({(1-data_splits['y_test'].mean()):.1%})")
    lines.append("")
    return "\n".join(lines)


def generate_model_architecture(model, feature_names):
    """Generate model architecture section."""
    lines = []
    lines.append("🏗️ MODEL ARCHITECTURE")
    lines.append("="*70)
    lines.append(f"Model Type:             Feature-Derived Bradley-Terry")
    lines.append(f"Structure:              s_i = w·x_i + b (team strength from features)")
    lines.append(f"                        P(home wins) = sigmoid(s_home - s_away + H)")
    lines.append(f"Number of Features:     {model.n_features}")
    lines.append(f"L2 Regularization:      {model.l2_regularization}")
    lines.append(f"Learning Rate:          {model.learning_rate}")
    lines.append(f"Batch Size:             {model.batch_size}")
    lines.append(f"Max Iterations:         {model.max_iterations:,}")
    lines.append(f"Home Advantage (H):     {model.home_advantage:+.4f}")
    lines.append("")
    lines.append(f"Features Used to Derive Team Strength:")
    for i, feat in enumerate(feature_names, 1):
        lines.append(f"  {i}. {feat}")
    lines.append("")
    return "\n".join(lines)


def generate_training_convergence(model):
    """Generate training convergence section."""
    lines = []
    lines.append("📈 TRAINING CONVERGENCE")
    lines.append("="*70)

    if len(model.loss_history) == 0:
        lines.append("No training history available")
        lines.append("")
        return "\n".join(lines)

    lines.append(f"{'Iteration':<12} | {'Loss':<10} | {'Accuracy':<10} | {'Status':<10}")
    lines.append("-"*70)

    # Show every 100 iterations
    for i, (loss, acc) in enumerate(zip(model.loss_history, model.accuracy_history)):
        iter_num = i * 100
        status = "🟢" if loss == min(model.loss_history[:i+1]) else "🟡"
        lines.append(f"{iter_num:>10,d} | {loss:>10.6f} | {acc:>9.1%} | {status}")

    lines.append("")
    lines.append(f"Summary:")
    lines.append(f"  Best Loss:       {model.best_loss:.6f}")
    lines.append(f"  Best Iteration:  {model.best_iteration:,}")
    lines.append(f"  Final Loss:      {model.loss_history[-1]:.6f}")
    lines.append(f"  Final Accuracy:  {model.accuracy_history[-1]:.1%}")
    lines.append("")
    return "\n".join(lines)


def generate_performance_metrics(model, data_splits):
    """Generate performance metrics section."""
    lines = []
    lines.append("🎯 PERFORMANCE METRICS")
    lines.append("="*70)

    # Training set
    train_probs = model.predict_proba_batch(
        data_splits['X_home_train'],
        data_splits['X_away_train']
    )
    train_acc = np.mean((train_probs > 0.5) == data_splits['y_train'])
    train_loss = -np.mean(
        data_splits['y_train'] * np.log(train_probs + 1e-10) +
        (1 - data_splits['y_train']) * np.log(1 - train_probs + 1e-10)
    )

    lines.append(f"Training Set Performance:")
    lines.append(f"  Accuracy:    {train_acc:.4f}")
    lines.append(f"  Log Loss:    {train_loss:.4f}")
    lines.append("")

    # Test set
    test_probs = model.predict_proba_batch(
        data_splits['X_home_test'],
        data_splits['X_away_test']
    )
    test_acc = np.mean((test_probs > 0.5) == data_splits['y_test'])
    test_loss = -np.mean(
        data_splits['y_test'] * np.log(test_probs + 1e-10) +
        (1 - data_splits['y_test']) * np.log(1 - test_probs + 1e-10)
    )

    lines.append(f"Test Set Performance:")
    lines.append(f"  Accuracy:    {test_acc:.4f}")
    lines.append(f"  Log Loss:    {test_loss:.4f}")
    lines.append("")

    # High confidence
    confidence = np.abs(test_probs - 0.5)
    top_10_idx = np.argsort(confidence)[-int(0.1*len(test_probs)):]
    top_30_idx = np.argsort(confidence)[-int(0.3*len(test_probs)):]

    top_10_acc = np.mean((test_probs[top_10_idx] > 0.5) == data_splits['y_test'][top_10_idx])
    top_30_acc = np.mean((test_probs[top_30_idx] > 0.5) == data_splits['y_test'][top_30_idx])

    lines.append(f"High Confidence Predictions:")
    lines.append(f"  Top 10% Accuracy: {top_10_acc:.2%}")
    lines.append(f"  Top 30% Accuracy: {top_30_acc:.2%}")
    lines.append("")

    # Generalization
    train_test_gap = train_acc - test_acc
    status = "✅ Excellent" if abs(train_test_gap) < 0.02 else "⚠️ Some overfitting"
    lines.append(f"Model Generalization:")
    lines.append(f"  Train-Test Accuracy Gap: {train_test_gap:+.4f} {status}")
    lines.append("")

    return "\n".join(lines)


def generate_naive_baselines(data_splits):
    """Generate naive baseline estimators section."""
    lines = []
    lines.append("🎯 NAIVE BASELINE ESTIMATORS (Test Set)")
    lines.append("="*70)

    home_win_rate = data_splits['y_test'].mean()

    lines.append(f"👑 Always Home Wins    : {home_win_rate:.1%}")
    lines.append(f"   Majority Class      : {home_win_rate:.1%}")
    lines.append(f"   Random Prediction   : 50.0%")
    lines.append(f"   Always Away Wins    : {1-home_win_rate:.1%}")
    lines.append("")
    return "\n".join(lines)


def generate_feature_importance(model, feature_names):
    """Generate feature importance section."""
    lines = []
    lines.append("🏆 FEATURE IMPORTANCE (Team Strength Drivers)")
    lines.append("="*70)

    importance = model.get_feature_importance()

    # Sort by absolute value
    sorted_features = sorted(
        [(k, v) for k, v in importance.items() if k not in ['bias', 'home_advantage']],
        key=lambda x: abs(x[1]),
        reverse=True
    )

    lines.append(f"{'Feature':<30} {'Weight':>15} {'Importance':>15}")
    lines.append("-"*70)

    for feature, weight in sorted_features:
        lines.append(f"{feature:<30} {weight:>15.6f} {abs(weight):>15.6f}")

    lines.append("")
    lines.append(f"Model Parameters:")
    lines.append(f"  Bias (intercept):    {importance['bias']:>15.6f}")
    lines.append(f"  Home Advantage (H):  {importance['home_advantage']:>15.6f}")
    lines.append("")

    lines.append(f"INTERPRETATION:")
    lines.append(f"-"*70)
    lines.append(f"Each feature weight shows contribution to team strength:")
    lines.append(f"  Positive weight: Higher value → Stronger team")
    lines.append(f"  Negative weight: Higher value → Weaker team")
    lines.append(f"")
    lines.append(f"Example (top feature):")
    top_feat, top_weight = sorted_features[0]
    lines.append(f"  {top_feat}: weight = {top_weight:+.6f}")
    lines.append(f"  If team has {top_feat}=1000:")
    lines.append(f"    Contributes {top_weight*1000:+.3f} to team strength")
    lines.append("")

    return "\n".join(lines)


def generate_team_strength_example(model, feature_names, xdf, imputer, scaler):
    """Generate example team strength calculations."""
    lines = []
    lines.append("💪 TEAM STRENGTH EXAMPLES")
    lines.append("="*70)

    # Get recent match data
    recent = xdf[xdf['mid'] > 300].tail(1)

    if len(recent) == 0:
        lines.append("No recent match data available")
        lines.append("")
        return "\n".join(lines)

    # Extract features
    home_cols = [f'{feat}_home' for feat in feature_names]
    away_cols = [f'{feat}_away' for feat in feature_names]

    home_features = imputer.transform(recent[home_cols].values)[0]
    away_features = imputer.transform(recent[away_cols].values)[0]

    # Apply scaler if available
    if scaler is not None:
        home_features = scaler.transform([home_features])[0]
        away_features = scaler.transform([away_features])[0]

    # Compute strengths
    s_home = model.compute_team_strength(home_features)
    s_away = model.compute_team_strength(away_features)

    home_contrib = model.compute_strength_contribution(home_features)
    away_contrib = model.compute_strength_contribution(away_features)

    lines.append(f"Example Match (most recent in dataset):")
    lines.append(f"  Home Team Strength: {s_home:+.4f}")
    lines.append(f"  Away Team Strength: {s_away:+.4f}")
    lines.append(f"  Advantage: {s_home - s_away:+.4f}")
    lines.append("")

    lines.append(f"Home Team Strength Breakdown:")
    for feat, contrib in sorted(home_contrib.items(), key=lambda x: abs(x[1]), reverse=True):
        lines.append(f"  {feat:<30} {contrib:>10.4f}")
    lines.append("")

    lines.append(f"Away Team Strength Breakdown:")
    for feat, contrib in sorted(away_contrib.items(), key=lambda x: abs(x[1]), reverse=True):
        lines.append(f"  {feat:<30} {contrib:>10.4f}")
    lines.append("")

    return "\n".join(lines)


def generate_comparison_to_baseline(model, data_splits):
    """Generate comparison to current model section."""
    lines = []
    lines.append("📊 MODEL COMPARISON")
    lines.append("="*70)

    # Feature-derived model performance
    test_probs = model.predict_proba_batch(
        data_splits['X_home_test'],
        data_splits['X_away_test']
    )
    fd_accuracy = np.mean((test_probs > 0.5) == data_splits['y_test'])

    # Baseline (always home)
    baseline_accuracy = data_splits['y_test'].mean()

    lines.append(f"Model Performance:")
    lines.append(f"  Feature-Derived BT:     {fd_accuracy:.1%}")
    lines.append(f"  Baseline (home wins):   {baseline_accuracy:.1%}")
    lines.append(f"  Improvement:            {fd_accuracy - baseline_accuracy:+.1%}")
    lines.append("")

    lines.append(f"Comparison to Current Model:")
    lines.append(f"  Current (from report):  67.4%")
    lines.append(f"  Feature-Derived BT:     {fd_accuracy:.1%}")
    lines.append(f"  Difference:             {fd_accuracy - 0.674:+.1%}")
    lines.append("")

    return "\n".join(lines)


def save_report(report_text, settings):
    """Save report to file."""
    reports_dir = settings.BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / f"feature_derived_bt_report_{timestamp}.txt"

    with open(report_path, 'w') as f:
        f.write(report_text)

    print(f"\n✅ Report saved to: {report_path}")
    return report_path


def main():
    """Generate comprehensive report."""
    settings = Settings()

    print("Loading model and data...")
    model, imputer, scaler, feature_names, metrics, xdf, y = load_model_and_data()

    print("Preparing data splits...")
    data_splits = prepare_data(xdf, y, feature_names, imputer, scaler)

    print("Generating report sections...")

    # Build report
    report = []
    report.append(generate_report_header(settings))
    report.append(generate_dataset_overview(xdf, y, data_splits))
    report.append(generate_model_architecture(model, feature_names))
    report.append(generate_training_convergence(model))
    report.append(generate_performance_metrics(model, data_splits))
    report.append(generate_naive_baselines(data_splits))
    report.append(generate_feature_importance(model, feature_names))
    report.append(generate_team_strength_example(model, feature_names, xdf, imputer, scaler))
    report.append(generate_comparison_to_baseline(model, data_splits))

    report_text = "\n".join(report)

    # Save report
    report_path = save_report(report_text, settings)

    # Also print to console
    print("\n" + "="*70)
    print("REPORT PREVIEW")
    print("="*70 + "\n")
    print(report_text)

    return report_path


if __name__ == "__main__":
    main()
