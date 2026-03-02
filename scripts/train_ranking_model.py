"""
Train model using ordinal rankings instead of z-scores.

Converts z-scores to rankings (1st, 2nd, 3rd...) to give more intuitive
representation of team strength: "3rd best vs 15th best" is clearer than
"1.5 std devs above vs -0.8 std devs below".
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from config import Settings
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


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

    # Filter by mid > 300 (same as current model)
    valid_indices = xdf['mid'] > 300
    xdf = xdf[valid_indices].reset_index(drop=True)
    y = y[valid_indices.values].reset_index(drop=True)

    print(f"  ✅ Loaded {len(xdf):,} matches (after mid > 300 filter)")
    return xdf, y


def prepare_ranking_features(xdf):
    """
    Convert z-scores to ordinal rankings.

    For each z-score feature, rank teams from 1 (best) to N (worst).
    This gives intuitive relative positions like "3rd best" vs "15th best".

    Features created:
    - rank_home_* features (7 features) - home team's ranking
    - rank_away_* features (7 features) - away team's ranking
    - away_team_travel (1 feature)

    Total: 15 features (vs 23 in current model)
    """
    # Get z-score features
    z_cols = [col for col in xdf.columns if col.startswith('z_')]

    print(f"\n{'='*60}")
    print(f"CONVERTING Z-SCORES TO RANKINGS")
    print(f"{'='*60}")
    print(f"  Found {len(z_cols)} z-score features")
    print(f"  Converting each to ordinal ranking (1=best, higher=worse)")

    # Create ranking features
    xdf_ranked = xdf.copy()

    for z_col in z_cols:
        # Extract base feature name and team (home/away)
        # e.g., 'z_home_fantasy6' -> 'fantasy6', 'home'
        parts = z_col.split('_')
        team = parts[1]  # 'home' or 'away'
        feature = '_'.join(parts[2:])  # 'fantasy6', etc.

        rank_col = f'rank_{team}_{feature}'

        # Rank across all matches (higher z-score = better = lower rank number)
        # rank(ascending=False) means highest value gets rank 1
        xdf_ranked[rank_col] = xdf[z_col].rank(method='average', ascending=False)

    # Get ranking features
    rank_cols = [col for col in xdf_ranked.columns if col.startswith('rank_')]

    # Get travel feature
    travel_cols = [col for col in xdf.columns if 'travel' in col]

    feature_cols = rank_cols + travel_cols

    print(f"  ✅ Created {len(rank_cols)} ranking features")
    print(f"  Travel features: {len(travel_cols)}")
    print(f"  Total features: {len(feature_cols)} (vs 23 in current model)")

    # Show ranking statistics
    print(f"\n  Ranking statistics (across all matches):")
    rank_stats = xdf_ranked[rank_cols].describe()
    print(f"    Min rank: {rank_stats.loc['min'].min():.0f}")
    print(f"    Max rank: {rank_stats.loc['max'].max():.0f}")
    print(f"    Mean rank: {rank_stats.loc['mean'].mean():.1f}")

    # Show example rankings
    print(f"\n  Example rankings for match 500:")
    sample_idx = min(500, len(xdf_ranked)-1)
    sample_ranks = xdf_ranked[rank_cols].iloc[sample_idx]
    for col in sorted(rank_cols)[:6]:  # Show first 6
        print(f"    {col}: {sample_ranks[col]:.0f}")

    return xdf_ranked[feature_cols]


def train_test_split(X, y, test_size=0.2):
    """Temporal train/test split."""
    split_idx = int((1 - test_size) * len(y))

    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx].to_numpy().flatten()
    y_test = y[split_idx:].to_numpy().flatten()

    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test, name):
    """Evaluate model performance."""
    probs = model.predict_proba(X_test)
    if len(probs.shape) == 2:
        probs = probs[:, 1]

    preds = (probs > 0.5).astype(int)

    accuracy = np.mean(preds == y_test)
    log_loss = -np.mean(
        y_test * np.log(np.clip(probs, 1e-10, 1 - 1e-10)) +
        (1 - y_test) * np.log(np.clip(1 - probs, 1e-10, 1 - 1e-10))
    )

    # Confidence metrics
    confidences = np.abs(probs - 0.5)
    top_10_idx = np.argsort(confidences)[-int(0.1*len(y_test)):]
    top_30_idx = np.argsort(confidences)[-int(0.3*len(y_test)):]

    top_10_acc = np.mean(preds[top_10_idx] == y_test[top_10_idx])
    top_30_acc = np.mean(preds[top_30_idx] == y_test[top_30_idx])

    # Calibration
    extreme_preds = np.sum((probs < 0.01) | (probs > 0.99))
    moderate_preds = np.sum((probs >= 0.4) & (probs <= 0.6))

    print(f"\n{'='*60}")
    print(f"{name.upper()} EVALUATION")
    print(f"{'='*60}")
    print(f"  Accuracy:  {accuracy:.1%}")
    print(f"  Log Loss:  {log_loss:.4f}")
    print(f"  Top 10%:   {top_10_acc:.1%}")
    print(f"  Top 30%:   {top_30_acc:.1%}")
    print(f"  Extreme predictions (<0.01 or >0.99): {extreme_preds:,}")
    print(f"  Moderate predictions (0.4-0.6): {moderate_preds:,}")

    return {
        'accuracy': accuracy,
        'log_loss': log_loss,
        'top_10_accuracy': top_10_acc,
        'top_30_accuracy': top_30_acc,
        'extreme_predictions': extreme_preds,
        'moderate_predictions': moderate_preds
    }


def main():
    """Main training pipeline."""
    settings = Settings()

    print(f"\n{'#'*60}")
    print(f"# TRAIN RANKING-BASED MODEL")
    print(f"# Convert z-scores to ordinal rankings (1st, 2nd, 3rd...)")
    print(f"# {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}\n")

    # Load data
    xdf, y = load_data()

    # Prepare features (rankings)
    X = prepare_ranking_features(xdf)

    # Train/test split
    print(f"\n{'='*60}")
    print(f"TEMPORAL TRAIN/TEST SPLIT")
    print(f"{'='*60}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    print(f"  Train: {len(y_train):,} matches ({len(y_train)/len(y):.1%})")
    print(f"  Test:  {len(y_test):,} matches ({len(y_test)/len(y):.1%})")
    print(f"  Train home win rate: {y_train.mean():.1%}")
    print(f"  Test home win rate:  {y_test.mean():.1%}")

    # Preprocess
    print(f"\n{'='*60}")
    print(f"PREPROCESSING")
    print(f"{'='*60}")

    imputer = SimpleImputer(strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    print(f"  ✅ Imputation (mean strategy)")
    print(f"  ✅ Standardization (StandardScaler)")

    # Load current model for comparison
    print(f"\n{'='*60}")
    print(f"LOADING CURRENT MODEL FOR COMPARISON")
    print(f"{'='*60}")

    current_model = joblib.load(settings.PROCESSED_VERSION_DIR / "model.pkl")
    print(f"  ✅ Loaded current model")

    # Prepare current model features
    current_feature_cols = [col for col in xdf.columns
                           if col.startswith('net_') or col.startswith('z_') or 'travel' in col]
    X_current = xdf[current_feature_cols]
    _, X_current_test, _, _ = train_test_split(X_current, y, test_size=0.2)

    # Train ranking-based model using same architecture
    print(f"\n{'='*60}")
    print(f"TRAINING RANKING-BASED MODEL")
    print(f"{'='*60}")

    from sklearn.linear_model import LogisticRegression

    ranking_model = LogisticRegression(
        penalty='l1',
        C=10.0,  # 1/lambda, so C=10 means lambda=0.1
        solver='liblinear',
        max_iter=1000,
        random_state=42
    )

    ranking_model.fit(X_train_scaled, y_train)
    print(f"  ✅ Model trained (LogisticRegression with L1)")
    print(f"  ✅ Features: {len(X.columns)} (vs 23 in current model)")

    # Evaluate both models
    results_ranking = evaluate_model(ranking_model, X_test_scaled, y_test, "Ranking-Based Model")
    results_current = evaluate_model(current_model, X_current_test, y_test, "Current Model")

    # Comparison
    print(f"\n{'='*60}")
    print(f"HEAD-TO-HEAD COMPARISON")
    print(f"{'='*60}")

    acc_diff = results_ranking['accuracy'] - results_current['accuracy']
    ll_diff = results_current['log_loss'] - results_ranking['log_loss']

    print(f"\n{'Metric':<30} {'Current':<15} {'Ranking':<15} {'Difference':<15}")
    print("-"*75)
    print(f"{'Number of Features':<30} {23:<15} {len(X.columns):<15} {len(X.columns)-23:>+14}")
    print(f"{'Feature Type':<30} {'net_+z_+travel':<15} {'rank+travel':<15} {'':<15}")
    print(f"{'Accuracy':<30} {results_current['accuracy']:<15.1%} {results_ranking['accuracy']:<15.1%} {acc_diff*100:>+14.2f}pp")
    print(f"{'Log Loss':<30} {results_current['log_loss']:<15.4f} {results_ranking['log_loss']:<15.4f} {ll_diff:>+14.4f}")
    print(f"{'Top 10% Accuracy':<30} {results_current['top_10_accuracy']:<15.1%} {results_ranking['top_10_accuracy']:<15.1%} {(results_ranking['top_10_accuracy']-results_current['top_10_accuracy'])*100:>+14.2f}pp")
    print(f"{'Extreme Predictions':<30} {results_current['extreme_predictions']:<15,} {results_ranking['extreme_predictions']:<15,} {results_ranking['extreme_predictions']-results_current['extreme_predictions']:>+14,}")

    # Feature importance
    print(f"\n{'='*60}")
    print(f"FEATURE IMPORTANCE (RANKING MODEL)")
    print(f"{'='*60}")

    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'coefficient': ranking_model.coef_[0]
    }).sort_values('coefficient', key=abs, ascending=False)

    print(f"\nTop 10 most important features:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']:<30} {row['coefficient']:>10.4f}")

    print(f"\nInterpretation:")
    print(f"  Negative coefficient = Lower rank (better team) → Higher win prob")
    print(f"  Example: rank_home_fantasy6 = -0.05")
    print(f"    If home team rank improves by 1 (e.g., 5th → 4th)")
    print(f"    Win probability increases by ~0.05")

    # Save model
    print(f"\n{'='*60}")
    print(f"SAVING MODEL")
    print(f"{'='*60}")

    model_dir = settings.BASE_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = model_dir / f"ranking_based_{timestamp}.pkl"

    artifacts = {
        'model': ranking_model,
        'imputer': imputer,
        'scaler': scaler,
        'feature_names': list(X.columns),
        'metrics': results_ranking,
        'timestamp': timestamp,
        'model_type': 'ranking_based'
    }

    joblib.dump(artifacts, model_path)

    # Save as latest
    latest_path = model_dir / "ranking_based_latest.pkl"
    joblib.dump(artifacts, latest_path)

    print(f"  ✅ Timestamped: {model_path}")
    print(f"  ✅ Latest: {latest_path}")

    # Conclusion
    print(f"\n{'='*60}")
    print(f"CONCLUSION")
    print(f"{'='*60}")

    if acc_diff > 0.01:
        print(f"\n🎉 SUCCESS: Ranking-based model is BETTER!")
        print(f"   Accuracy improved by {acc_diff*100:+.2f}pp")
        print(f"   Rankings provide more intuitive features than z-scores")
        print(f"   Model learns: '3rd best vs 15th best' → home team likely wins")
    elif acc_diff < -0.01:
        print(f"\n⚠️  Current model remains better")
        print(f"   Accuracy decreased by {acc_diff*100:.2f}pp")
        print(f"   Z-scores may capture more granular information")
    else:
        print(f"\n🤝 Performance is comparable")
        print(f"   But ranking model is more interpretable")
        print(f"   Rankings are easier to understand than z-scores")

    print(f"\nKey Insight:")
    print(f"  Ranking-based features answer: 'Where does this team rank?'")
    print(f"  Z-score features answer: 'How far from average is this team?'")
    print(f"  Rankings may be more robust and interpretable")

    return ranking_model, results_ranking, results_current


if __name__ == "__main__":
    ranking_model, results_ranking, results_current = main()
