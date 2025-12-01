"""Analyze missing values and imputation for each feature in the dataset."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY, FEATURE_ZSCORE


def analyze_feature_missingness():
    """Analyze how many records have missing/imputed values for each feature."""

    settings = Settings()

    # Load processed data (before imputation)
    print("Loading processed data...")
    xdf_path = settings.PROCESSED_VERSION_DIR / 'xdf.parquet'
    ydf_path = settings.PROCESSED_VERSION_DIR / 'ydf.parquet'

    if not xdf_path.exists():
        print(f"Error: {xdf_path} not found. Run process_data.py first.")
        return

    xdf = pd.read_parquet(xdf_path)
    ydf = pd.read_parquet(ydf_path)

    # Merge to get match context
    df = pd.merge(xdf, ydf[['rid', 'mid']], on=['rid', 'mid'])

    print(f"\n{'='*80}")
    print(f"FEATURE MISSINGNESS ANALYSIS")
    print(f"{'='*80}")
    print(f"Total records: {len(df):,}")
    print(f"Features analyzed: {len(FEATURE_CONTINUOUS) + len(FEATURE_BINARY) + (len(FEATURE_ZSCORE) if settings.USE_ZSCORE_FEATURES else 0)}")

    # Collect all features
    all_features = FEATURE_CONTINUOUS.copy() + FEATURE_BINARY.copy()
    if settings.USE_ZSCORE_FEATURES:
        all_features += FEATURE_ZSCORE

    # Analyze each feature
    results = []

    for feature in all_features:
        if feature not in df.columns:
            print(f"⚠️  Feature '{feature}' not found in xdf")
            continue

        feature_data = df[feature]

        # Count different types of missing
        total_count = len(feature_data)
        na_count = feature_data.isna().sum()
        inf_count = np.isinf(feature_data.replace([np.inf, -np.inf], np.nan).fillna(0)).sum()
        zero_count = (feature_data == 0).sum()
        non_missing = total_count - na_count

        # Calculate percentages
        na_pct = (na_count / total_count) * 100
        non_missing_pct = (non_missing / total_count) * 100

        results.append({
            'feature': feature,
            'total': total_count,
            'na_count': na_count,
            'na_pct': na_pct,
            'non_missing': non_missing,
            'non_missing_pct': non_missing_pct,
            'zero_count': zero_count,
            'zero_pct': (zero_count / total_count) * 100,
            'min': feature_data.min() if non_missing > 0 else np.nan,
            'max': feature_data.max() if non_missing > 0 else np.nan,
            'mean': feature_data.mean() if non_missing > 0 else np.nan
        })

    # Convert to dataframe for better display
    results_df = pd.DataFrame(results)

    # Sort by missingness percentage (descending)
    results_df = results_df.sort_values('na_pct', ascending=False)

    # Print summary statistics
    print(f"\n{'='*80}")
    print(f"SUMMARY STATISTICS")
    print(f"{'='*80}")
    print(f"Features with NO missing values: {(results_df['na_count'] == 0).sum()}")
    print(f"Features with >0% missing:       {(results_df['na_pct'] > 0).sum()}")
    print(f"Features with >1% missing:       {(results_df['na_pct'] > 1).sum()}")
    print(f"Features with >10% missing:      {(results_df['na_pct'] > 10).sum()}")
    print(f"Features with >50% missing:      {(results_df['na_pct'] > 50).sum()}")

    # Print detailed table
    print(f"\n{'='*80}")
    print(f"DETAILED MISSINGNESS BY FEATURE")
    print(f"{'='*80}")
    print(f"{'Feature':<30} | {'Total':>8} | {'NA Count':>10} | {'NA %':>8} | {'Valid':>10} | {'Valid %':>8}")
    print(f"{'-'*30}-+-{'-'*8}-+-{'-'*10}-+-{'-'*8}-+-{'-'*10}-+-{'-'*8}")

    for _, row in results_df.iterrows():
        # Color code based on missingness
        if row['na_pct'] == 0:
            symbol = "✅"
        elif row['na_pct'] < 1:
            symbol = "🟢"
        elif row['na_pct'] < 10:
            symbol = "🟡"
        elif row['na_pct'] < 50:
            symbol = "🟠"
        else:
            symbol = "🔴"

        print(f"{symbol} {row['feature']:<27} | {row['total']:>8,} | "
              f"{row['na_count']:>10,} | {row['na_pct']:>7.2f}% | "
              f"{row['non_missing']:>10,} | {row['non_missing_pct']:>7.2f}%")

    # Print feature categories
    print(f"\n{'='*80}")
    print(f"MISSINGNESS BY FEATURE CATEGORY")
    print(f"{'='*80}")

    # Categorize features
    feature_categories = {
        'Player Stats': ['net_fantasy6', 'net_disposal6', 'net_inexperience',
                        'z_home_fantasy6', 'z_away_fantasy6', 'z_home_disposal6',
                        'z_away_disposal6', 'z_home_inexperience', 'z_away_inexperience'],
        'Team Form': ['net_team_won', 'net_team_margin', 'net_team_more_shots',
                     'net_team_shot_margin', 'net_advantage_count',
                     'z_home_team_won', 'z_away_team_won', 'z_home_team_margin',
                     'z_away_team_margin', 'z_home_team_more_shots', 'z_away_team_more_shots',
                     'z_home_team_shot_margin', 'z_away_team_shot_margin'],
        'Match Context': ['away_team_travel']
    }

    for category, features in feature_categories.items():
        category_features = [f for f in features if f in results_df['feature'].values]
        if not category_features:
            continue

        category_data = results_df[results_df['feature'].isin(category_features)]
        avg_missing = category_data['na_pct'].mean()
        max_missing = category_data['na_pct'].max()
        min_missing = category_data['na_pct'].min()

        print(f"\n{category}:")
        print(f"  Features: {len(category_features)}")
        print(f"  Avg missingness: {avg_missing:.2f}%")
        print(f"  Range: {min_missing:.2f}% - {max_missing:.2f}%")

    # Print features that would benefit most from imputation
    print(f"\n{'='*80}")
    print(f"TOP 10 FEATURES REQUIRING IMPUTATION")
    print(f"{'='*80}")

    top_missing = results_df.nlargest(10, 'na_count')
    for idx, row in top_missing.iterrows():
        if row['na_count'] > 0:
            print(f"{row['feature']:<30}: {row['na_count']:>8,} missing ({row['na_pct']:>6.2f}%)")

    # Calculate imputation impact
    print(f"\n{'='*80}")
    print(f"IMPUTATION IMPACT")
    print(f"{'='*80}")

    continuous_features = [f for f in FEATURE_CONTINUOUS if f in results_df['feature'].values]
    if settings.USE_ZSCORE_FEATURES:
        continuous_features += [f for f in FEATURE_ZSCORE if f in results_df['feature'].values]

    continuous_data = results_df[results_df['feature'].isin(continuous_features)]

    total_records = len(df) * len(continuous_features)
    total_missing = continuous_data['na_count'].sum()
    total_imputed_pct = (total_missing / total_records) * 100

    print(f"Total feature records: {total_records:,}")
    print(f"Total missing values: {total_missing:,}")
    print(f"Overall imputation rate: {total_imputed_pct:.2f}%")
    print(f"\nThis means {total_imputed_pct:.2f}% of all continuous feature values")
    print(f"will be replaced with mean values during imputation.")

    # Save detailed report
    output_path = settings.BASE_DIR / 'reports' / 'feature_missingness_analysis.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n✅ Detailed report saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    analyze_feature_missingness()
