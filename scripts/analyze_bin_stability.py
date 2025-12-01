#!/usr/bin/env python3
"""
Analyze feature distribution stability across years.

This script examines how feature quantiles change over time to determine
if fixed quantile bins are appropriate or if bins need to evolve.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from config import Settings, FEATURE_CONTINUOUS

def analyze_bin_stability():
    """Analyze how feature distributions change across years."""

    settings = Settings()

    # Load processed data
    print("Loading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'xdf.parquet')
    mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet')

    # Filter matches
    xdf = xdf[xdf['mid'] > 300].reset_index(drop=True)

    # Merge with mdf to get year information
    df = xdf.merge(mdf[['mid', 'year']], on='mid', how='left')

    print(f"Total matches: {len(df)}")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    print(f"\nAnalyzing {len(FEATURE_CONTINUOUS)} continuous features...")
    print("=" * 80)

    # Analyze each feature
    for feature in FEATURE_CONTINUOUS:
        if feature not in df.columns:
            print(f"\n⚠️  Feature '{feature}' not found in data")
            continue

        print(f"\n{'='*80}")
        print(f"FEATURE: {feature}")
        print('='*80)

        # Overall statistics
        overall_data = df[feature].dropna()
        print(f"\nOverall Statistics:")
        print(f"  N:      {len(overall_data):,}")
        print(f"  Mean:   {overall_data.mean():>10.2f}")
        print(f"  Std:    {overall_data.std():>10.2f}")
        print(f"  Min:    {overall_data.min():>10.2f}")
        print(f"  Max:    {overall_data.max():>10.2f}")

        # Calculate overall quantiles
        quantiles = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        overall_quantiles = overall_data.quantile(quantiles)

        print(f"\nOverall Quantiles (for 5 equal bins):")
        for q, val in overall_quantiles.items():
            print(f"  {q*100:>5.1f}%: {val:>10.2f}")

        # Analyze by year groups
        print(f"\nQuantile Stability by Year Groups:")
        print(f"{'Year Range':<15} {'N':>7} {'Q20%':>10} {'Q40%':>10} {'Q60%':>10} {'Q80%':>10}")
        print('-' * 70)

        # Group years into periods
        year_groups = [
            (2012, 2015, "2012-2015"),
            (2016, 2019, "2016-2019"),
            (2020, 2023, "2020-2023"),
            (2024, 2025, "2024-2025"),
        ]

        quantile_values = {}

        for start_year, end_year, label in year_groups:
            year_data = df[(df['year'] >= start_year) & (df['year'] <= end_year)][feature].dropna()

            if len(year_data) == 0:
                continue

            q20, q40, q60, q80 = year_data.quantile([0.2, 0.4, 0.6, 0.8])
            quantile_values[label] = {
                'n': len(year_data),
                'q20': q20,
                'q40': q40,
                'q60': q60,
                'q80': q80
            }

            print(f"{label:<15} {len(year_data):>7,} {q20:>10.2f} {q40:>10.2f} {q60:>10.2f} {q80:>10.2f}")

        # Calculate stability metrics
        if len(quantile_values) > 1:
            print(f"\nStability Analysis:")

            # Calculate coefficient of variation for each quantile
            for q_name in ['q20', 'q40', 'q60', 'q80']:
                values = [v[q_name] for v in quantile_values.values()]
                mean_val = np.mean(values)
                std_val = np.std(values)
                cv = (std_val / abs(mean_val) * 100) if mean_val != 0 else 0
                min_val = min(values)
                max_val = max(values)
                range_val = max_val - min_val

                stability = "✅ Stable" if cv < 10 else "⚠️  Variable" if cv < 20 else "❌ Unstable"

                print(f"  {q_name.upper()}:")
                print(f"    Range: {min_val:.2f} to {max_val:.2f} (spread: {range_val:.2f})")
                print(f"    CV: {cv:.1f}% {stability}")

        # Analyze current fixed bins vs actual distribution
        print(f"\nCurrent Fixed Bins Analysis:")
        current_bins = settings.CUSTOM_BINS
        print(f"  Bins: {current_bins}")

        # Count samples in each bin for different time periods
        print(f"\n  Bin Distribution Over Time:")
        print(f"  {'Year Range':<15} {'Extreme-':>10} {'Very-':>10} {'Neutral':>10} {'Very+':>10} {'Extreme+':>10}")
        print(f"  {'-'*70}")

        for start_year, end_year, label in year_groups:
            year_data = df[(df['year'] >= start_year) & (df['year'] <= end_year)][feature].dropna()

            if len(year_data) == 0:
                continue

            # Apply current fixed bins
            binned = pd.cut(year_data, bins=current_bins, labels=settings.BIN_LABELS)
            counts = binned.value_counts().sort_index()

            # Get counts for each bin (or 0 if not present)
            extreme_neg = counts.get('extreme_neg', 0)
            very_neg = counts.get('very_neg', 0)
            neg = counts.get('neg', 0)
            very_pos = counts.get('very_pos', 0)
            extreme_pos = counts.get('extreme_pos', 0)

            print(f"  {label:<15} {extreme_neg:>10,} {very_neg:>10,} {neg:>10,} {very_pos:>10,} {extreme_pos:>10,}")

        # Calculate ideal quantile-based bins for comparison
        print(f"\n  Recommended Quantile Bins (equal-sized):")
        try:
            _, quantile_bins = pd.qcut(overall_data, q=5, retbins=True, duplicates='drop')
            print(f"    {[f'{b:.2f}' for b in quantile_bins]}")

            # Show how this differs from current bins
            print(f"\n  Comparison to Current Fixed Bins:")
            print(f"    Current:   {[f'{b:.2f}' if b != float('inf') and b != float('-inf') else str(b) for b in current_bins]}")
            print(f"    Quantile:  {[f'{b:.2f}' for b in quantile_bins]}")
        except Exception as e:
            print(f"    ⚠️  Could not calculate quantile bins: {e}")


def main():
    """Run bin stability analysis."""
    print("="*80)
    print("FEATURE BIN STABILITY ANALYSIS")
    print("="*80)
    print("\nThis report analyzes how feature distributions change over time")
    print("to determine if fixed bins are appropriate.\n")

    analyze_bin_stability()

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nInterpretation:")
    print("  ✅ Stable (CV < 10%):     Fixed bins are appropriate")
    print("  ⚠️  Variable (CV 10-20%): Fixed bins acceptable, some drift")
    print("  ❌ Unstable (CV > 20%):   Consider time-varying bins or normalization")


if __name__ == '__main__':
    main()
