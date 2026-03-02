#!/usr/bin/env python3
"""
Test Ranking-Based Model robustness across different test splits.

This script evaluates the ranking model on:
1. Temporal split (last 20%)
2. Stratified random split (random 20%, preserving class distribution)
3. Multiple random seeds for stratified splits
4. Different test sizes

This demonstrates the model's consistency and robustness.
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

    # Filter by mid > 300
    valid_indices = xdf['mid'] > 300
    xdf = xdf[valid_indices].reset_index(drop=True)
    y = y[valid_indices.values].reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches (after mid > 300 filter)")
    return xdf, y


def prepare_ranking_features(xdf):
    """Convert z-scores to rankings."""
    z_cols = [col for col in xdf.columns if col.startswith('z_')]
    xdf_ranked = xdf.copy()

    for z_col in z_cols:
        parts = z_col.split('_')
        team = parts[1]
        feature = '_'.join(parts[2:])
        rank_col = f'rank_{team}_{feature}'
        xdf_ranked[rank_col] = xdf[z_col].rank(method='average', ascending=False)

    rank_cols = [col for col in xdf_ranked.columns if col.startswith('rank_')]
    travel_cols = [col for col in xdf.columns if 'travel' in col]
    feature_cols = rank_cols + travel_cols

    return xdf_ranked[feature_cols]


def load_ranking_model():
    """Load the ranking-based model."""
    settings = Settings()
    model_dir = settings.BASE_DIR / "models"
    model_path = model_dir / "ranking_based_latest.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Ranking model not found. Run 'python scripts/train_ranking_model.py' first.")

    artifacts = joblib.load(model_path)
    return artifacts


def evaluate_split(model, imputer, scaler, X_test, y_test, split_name):
    """Evaluate model on a specific split."""
    # Preprocess
    X_test_imputed = imputer.transform(X_test)
    X_test_scaled = scaler.transform(X_test_imputed)

    # Predict
    probs = model.predict_proba(X_test_scaled)
    if len(probs.shape) == 2:
        probs = probs[:, 1]

    preds = (probs > 0.5).astype(int)

    # Metrics
    accuracy = np.mean(preds == y_test)
    log_loss = -np.mean(
        y_test * np.log(np.clip(probs, 1e-10, 1 - 1e-10)) +
        (1 - y_test) * np.log(np.clip(1 - probs, 1e-10, 1 - 1e-10))
    )

    # Confidence metrics
    confidences = np.abs(probs - 0.5)
    top_10_idx = np.argsort(confidences)[-int(0.1*len(y_test)):]
    top_30_idx = np.argsort(confidences)[-int(0.3*len(y_test)):]

    top_10_acc = np.mean(preds[top_10_idx] == y_test[top_10_idx]) if len(top_10_idx) > 0 else 0
    top_30_acc = np.mean(preds[top_30_idx] == y_test[top_30_idx]) if len(top_30_idx) > 0 else 0

    # Extreme predictions
    extreme_preds = np.sum((probs < 0.01) | (probs > 0.99))

    # Calibration
    calib_ratio = y_test.mean() / probs.mean() if probs.mean() > 0 else 0

    return {
        'split_name': split_name,
        'accuracy': accuracy,
        'log_loss': log_loss,
        'top_10_accuracy': top_10_acc,
        'top_30_accuracy': top_30_acc,
        'extreme_predictions': extreme_preds,
        'calibration_ratio': calib_ratio,
        'test_size': len(y_test),
        'home_win_rate': y_test.mean()
    }


def main():
    """Main robustness testing."""
    settings = Settings()

    print(f"\n{'#'*70}")
    print(f"# RANKING MODEL ROBUSTNESS TEST")
    print(f"# Testing consistency across different test splits")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}\n")

    # Load data and model
    xdf, y = load_data()
    X = prepare_ranking_features(xdf)

    artifacts = load_ranking_model()
    model = artifacts['model']
    imputer = artifacts['imputer']
    scaler = artifacts['scaler']

    results = []

    # 1. Temporal Split (last 20%)
    print(f"\n{'='*70}")
    print(f"TEST 1: TEMPORAL SPLIT (last 20% of matches)")
    print(f"{'='*70}")
    split_idx = int(0.8 * len(y))
    X_train_temp = X[:split_idx]
    X_test_temp = X[split_idx:]
    y_train_temp = y[:split_idx]
    y_test_temp = y[split_idx:]

    print(f"  Train: {len(y_train_temp):,} matches")
    print(f"  Test:  {len(y_test_temp):,} matches")

    result = evaluate_split(model, imputer, scaler, X_test_temp, y_test_temp.values, "Temporal (last 20%)")
    results.append(result)

    print(f"  Accuracy:  {result['accuracy']:.1%}")
    print(f"  Log Loss:  {result['log_loss']:.4f}")
    print(f"  Extreme:   {result['extreme_predictions']:,}")

    # 2. Stratified Random Split (seed=42)
    print(f"\n{'='*70}")
    print(f"TEST 2: STRATIFIED RANDOM SPLIT (seed=42)")
    print(f"{'='*70}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"  Train: {len(y_train):,} matches")
    print(f"  Test:  {len(y_test):,} matches")

    result = evaluate_split(model, imputer, scaler, X_test, y_test.values, "Stratified (seed=42)")
    results.append(result)

    print(f"  Accuracy:  {result['accuracy']:.1%}")
    print(f"  Log Loss:  {result['log_loss']:.4f}")
    print(f"  Extreme:   {result['extreme_predictions']:,}")

    # 3. Multiple Random Seeds (10 different splits)
    print(f"\n{'='*70}")
    print(f"TEST 3: MULTIPLE RANDOM SEEDS (10 different stratified splits)")
    print(f"{'='*70}")

    seeds = [7, 21, 42, 99, 123, 456, 789, 1234, 5678, 9999]
    seed_results = []

    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed
        )

        result = evaluate_split(model, imputer, scaler, X_test, y_test.values, f"Stratified (seed={seed})")
        seed_results.append(result)
        results.append(result)

    # Statistics across seeds
    accuracies = [r['accuracy'] for r in seed_results]
    log_losses = [r['log_loss'] for r in seed_results]

    print(f"  Accuracy statistics:")
    print(f"    Mean:   {np.mean(accuracies):.1%}")
    print(f"    Std:    {np.std(accuracies):.3%}")
    print(f"    Min:    {np.min(accuracies):.1%}")
    print(f"    Max:    {np.max(accuracies):.1%}")
    print(f"    Range:  {np.max(accuracies) - np.min(accuracies):.3%}")

    print(f"\n  Log Loss statistics:")
    print(f"    Mean:   {np.mean(log_losses):.4f}")
    print(f"    Std:    {np.std(log_losses):.4f}")
    print(f"    Min:    {np.min(log_losses):.4f}")
    print(f"    Max:    {np.max(log_losses):.4f}")

    # 4. Different Test Sizes
    print(f"\n{'='*70}")
    print(f"TEST 4: DIFFERENT TEST SIZES")
    print(f"{'='*70}")

    test_sizes = [0.1, 0.15, 0.2, 0.25, 0.3]
    size_results = []

    for test_size in test_sizes:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )

        result = evaluate_split(model, imputer, scaler, X_test, y_test.values, f"Test Size {test_size:.0%}")
        size_results.append(result)
        results.append(result)

        print(f"  Test Size {test_size:.0%} ({len(y_test):,} matches): {result['accuracy']:.1%} accuracy, {result['log_loss']:.4f} log loss")

    # Summary Table
    print(f"\n{'='*70}")
    print(f"SUMMARY TABLE: ALL SPLITS")
    print(f"{'='*70}")

    print(f"\n{'Split Type':<30} {'Accuracy':<12} {'Log Loss':<12} {'Extreme':<10}")
    print("-"*64)

    # Group by type
    print("\n📅 TEMPORAL SPLITS:")
    for r in results:
        if 'Temporal' in r['split_name']:
            print(f"  {r['split_name']:<28} {r['accuracy']:<12.1%} {r['log_loss']:<12.4f} {r['extreme_predictions']:<10,}")

    print("\n🎲 STRATIFIED SPLITS (Different Seeds):")
    for r in results:
        if 'seed=' in r['split_name']:
            print(f"  {r['split_name']:<28} {r['accuracy']:<12.1%} {r['log_loss']:<12.4f} {r['extreme_predictions']:<10,}")

    print("\n📊 DIFFERENT TEST SIZES:")
    for r in results:
        if 'Test Size' in r['split_name']:
            print(f"  {r['split_name']:<28} {r['accuracy']:<12.1%} {r['log_loss']:<12.4f} {r['extreme_predictions']:<10,}")

    # Overall Statistics
    print(f"\n{'='*70}")
    print(f"OVERALL ROBUSTNESS ANALYSIS")
    print(f"{'='*70}")

    all_accuracies = [r['accuracy'] for r in results]
    all_log_losses = [r['log_loss'] for r in results]
    all_extremes = [r['extreme_predictions'] for r in results]

    print(f"\nAcross ALL {len(results)} test configurations:")
    print(f"  Accuracy Range:     {np.min(all_accuracies):.1%} - {np.max(all_accuracies):.1%}")
    print(f"  Accuracy Std Dev:   {np.std(all_accuracies):.3%}")
    print(f"  Log Loss Range:     {np.min(all_log_losses):.4f} - {np.max(all_log_losses):.4f}")
    print(f"  Log Loss Std Dev:   {np.std(all_log_losses):.4f}")
    print(f"  Extreme Predictions: {np.min(all_extremes):,} - {np.max(all_extremes):,}")

    # Robustness Score
    acc_range = np.max(all_accuracies) - np.min(all_accuracies)
    acc_std = np.std(all_accuracies)

    print(f"\n{'='*70}")
    print(f"ROBUSTNESS VERDICT")
    print(f"{'='*70}")

    if acc_range < 0.03 and acc_std < 0.01:
        verdict = "🟢 EXCELLENT - Very consistent across all splits"
    elif acc_range < 0.05 and acc_std < 0.015:
        verdict = "🟡 GOOD - Reasonably consistent with minor variation"
    else:
        verdict = "🔴 POOR - Significant variation across splits (overfitting risk)"

    print(f"\n{verdict}")
    print(f"  Accuracy Range:  {acc_range:.3%} ({'<3%: Excellent' if acc_range < 0.03 else '<5%: Good' if acc_range < 0.05 else '>5%: Poor'})")
    print(f"  Accuracy Std:    {acc_std:.3%} ({'<1%: Excellent' if acc_std < 0.01 else '<1.5%: Good' if acc_std < 0.015 else '>1.5%: Poor'})")

    # Save results
    print(f"\n{'='*70}")
    print(f"SAVING RESULTS")
    print(f"{'='*70}")

    results_df = pd.DataFrame(results)
    report_dir = settings.BASE_DIR / "reports"
    report_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = report_dir / f"ranking_robustness_test_{timestamp}.csv"

    results_df.to_csv(output_path, index=False)
    print(f"  ✅ Results saved to: {output_path}")

    return results


if __name__ == "__main__":
    results = main()
