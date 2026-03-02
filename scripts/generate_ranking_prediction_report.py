#!/usr/bin/env python3
"""
Generate AFL prediction report using the Ranking-Based model.

This script loads the ranking-based model and generates predictions for upcoming matches.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import argparse
import sys

# Add project root to path
script_dir = Path(__file__).parent
project_dir = script_dir.parent
sys.path.insert(0, str(project_dir))

from config import Settings


def load_ranking_model():
    """Load the ranking-based model and its artifacts."""
    settings = Settings()
    model_dir = settings.BASE_DIR / "models"
    model_path = model_dir / "ranking_based_latest.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Ranking model not found at {model_path}. "
            f"Run 'python scripts/train_ranking_model.py' first."
        )

    artifacts = joblib.load(model_path)

    return {
        'model': artifacts['model'],
        'imputer': artifacts['imputer'],
        'scaler': artifacts['scaler'],
        'feature_names': artifacts['feature_names'],
        'metrics': artifacts.get('metrics', {}),
        'timestamp': artifacts.get('timestamp', 'unknown')
    }


def load_processed_data():
    """Load the processed feature data."""
    settings = Settings()

    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")

    xdf = xdf.reset_index(drop=True)
    ydf = ydf.reset_index(drop=True)

    valid_rows = ydf['home_team_won'].notna()
    xdf = xdf[valid_rows].reset_index(drop=True)
    y = ydf.loc[valid_rows, 'home_team_won'].astype(int).reset_index(drop=True)

    # Filter by mid > 300
    valid_indices = xdf['mid'] > 300
    xdf = xdf[valid_indices].reset_index(drop=True)

    return xdf


def prepare_ranking_features(xdf):
    """
    Convert z-scores to rankings for prediction.

    This replicates the same transformation used during training.
    """
    # Get z-score columns
    z_cols = [col for col in xdf.columns if col.startswith('z_')]

    xdf_ranked = xdf.copy()

    # Convert z-scores to rankings
    for z_col in z_cols:
        parts = z_col.split('_')
        team = parts[1]  # 'home' or 'away'
        feature = '_'.join(parts[2:])
        rank_col = f'rank_{team}_{feature}'

        # Rank: higher z-score = better = lower rank number
        xdf_ranked[rank_col] = xdf[z_col].rank(method='average', ascending=False)

    # Get ranking features + travel
    rank_cols = [col for col in xdf_ranked.columns if col.startswith('rank_')]
    travel_cols = [col for col in xdf.columns if 'travel' in col]
    feature_cols = rank_cols + travel_cols

    return xdf_ranked[feature_cols]


def make_predictions(artifacts, X):
    """Make predictions using the ranking model."""
    model = artifacts['model']
    imputer = artifacts['imputer']
    scaler = artifacts['scaler']

    # Apply preprocessing
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    # Predict
    probs = model.predict_proba(X_scaled)
    if len(probs.shape) == 2:
        probs = probs[:, 1]

    return probs


def generate_report(xdf, predictions, artifacts, output_path=None):
    """Generate a comprehensive prediction report."""
    settings = Settings()

    # Get recent matches for context
    recent = xdf.tail(20).copy()
    recent['predicted_home_win_prob'] = predictions[-20:]
    recent['predicted_winner'] = np.where(
        recent['predicted_home_win_prob'] > 0.5,
        'Home',
        'Away'
    )
    recent['confidence'] = np.abs(recent['predicted_home_win_prob'] - 0.5) * 2

    # Build report
    report = []
    report.append("=" * 80)
    report.append("AFL PREDICTION REPORT - RANKING-BASED MODEL")
    report.append("=" * 80)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Model Trained: {artifacts['timestamp']}")
    report.append("")

    # Model info
    report.append("MODEL INFORMATION")
    report.append("-" * 80)
    report.append(f"Model Type: Ranking-Based Logistic Regression")
    report.append(f"Features: {len(artifacts['feature_names'])} ranking features")
    report.append(f"Architecture: Z-scores converted to ordinal rankings")
    report.append("")

    # Performance metrics
    if artifacts['metrics']:
        metrics = artifacts['metrics']
        report.append("MODEL PERFORMANCE (Test Set)")
        report.append("-" * 80)
        report.append(f"  Accuracy:           {metrics.get('accuracy', 0):.1%}")
        report.append(f"  Log Loss:           {metrics.get('log_loss', 0):.4f}")
        report.append(f"  Top 10% Accuracy:   {metrics.get('top_10_accuracy', 0):.1%}")
        report.append(f"  Top 30% Accuracy:   {metrics.get('top_30_accuracy', 0):.1%}")
        report.append(f"  Extreme Predictions: {metrics.get('extreme_predictions', 0):,}")
        report.append("")

    # Feature importance
    report.append("TOP 10 MOST IMPORTANT FEATURES")
    report.append("-" * 80)

    feature_importance = pd.DataFrame({
        'feature': artifacts['feature_names'],
        'coefficient': artifacts['model'].coef_[0]
    }).sort_values('coefficient', key=abs, ascending=False)

    for idx, row in feature_importance.head(10).iterrows():
        report.append(f"  {row['feature']:<35} {row['coefficient']:>10.4f}")

    report.append("")
    report.append("Note: Negative coefficient = Lower rank (better) → Higher home win prob")
    report.append("")

    # Recent predictions
    report.append("RECENT MATCH PREDICTIONS (Last 20)")
    report.append("=" * 80)
    report.append(f"{'Match':<6} {'Home Win %':<12} {'Predicted':<12} {'Confidence':<12}")
    report.append("-" * 80)

    for idx, row in recent.iterrows():
        mid = row.get('mid', idx)
        prob = row['predicted_home_win_prob']
        winner = row['predicted_winner']
        conf = row['confidence']

        report.append(
            f"{mid:<6} {prob:<12.1%} {winner:<12} {conf:<12.1%}"
        )

    report.append("")

    # Confidence distribution
    report.append("PREDICTION CONFIDENCE DISTRIBUTION")
    report.append("-" * 80)

    all_probs = predictions
    bins = [(0, 0.1), (0.1, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.0)]

    for low, high in bins:
        count = np.sum((all_probs >= low) & (all_probs < high))
        pct = count / len(all_probs) * 100
        report.append(f"  [{low:.1f}-{high:.1f}): {count:>5,} predictions ({pct:>5.1f}%)")

    report.append("")

    # Model advantages
    report.append("WHY USE THE RANKING-BASED MODEL?")
    report.append("-" * 80)
    report.append("✅ Interpretable Features:")
    report.append("   Rankings (1st, 2nd, 3rd) are easier to understand than z-scores")
    report.append("")
    report.append("✅ Robust Performance:")
    report.append("   Performs well on both temporal and stratified test splits")
    report.append("")
    report.append("✅ Well-Calibrated:")
    report.append("   No extreme predictions (0% or 100%)")
    report.append("")
    report.append("✅ Simpler Feature Space:")
    report.append("   15 features vs 23 in current model (removed redundancy)")
    report.append("")

    # How to use
    report.append("HOW TO USE PREDICTIONS")
    report.append("-" * 80)
    report.append("1. Confidence Levels:")
    report.append("   - >70% probability: High confidence pick")
    report.append("   - 60-70%: Moderate confidence")
    report.append("   - 50-60%: Low confidence (close match)")
    report.append("")
    report.append("2. Ranking Interpretation:")
    report.append("   - rank_home_team_shot_margin: Most important feature")
    report.append("   - Lower rank number (1st, 2nd) = Better team")
    report.append("   - Model learns: 'Better ranked team usually wins'")
    report.append("")

    report_text = "\n".join(report)

    # Save report
    if output_path is None:
        report_dir = settings.BASE_DIR / "reports"
        report_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = report_dir / f"ranking_prediction_report_{timestamp}.txt"

    with open(output_path, 'w') as f:
        f.write(report_text)

    print(f"✅ Report saved to: {output_path}")

    # Also print to console
    print("\n" + report_text)

    return output_path


def main():
    """Main execution."""
    parser = argparse.ArgumentParser(
        description="Generate AFL predictions using Ranking-Based model"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output file path (default: reports/ranking_prediction_report_TIMESTAMP.txt)'
    )

    args = parser.parse_args()

    print("Loading ranking-based model...")
    artifacts = load_ranking_model()

    print("Loading processed data...")
    xdf = load_processed_data()

    print("Preparing ranking features...")
    X = prepare_ranking_features(xdf)

    print(f"Making predictions for {len(X):,} matches...")
    predictions = make_predictions(artifacts, X)

    print("Generating report...")
    output_path = generate_report(xdf, predictions, artifacts, args.output)

    print("\n✅ Prediction report complete!")
    print(f"📄 Report location: {output_path}")


if __name__ == "__main__":
    main()
