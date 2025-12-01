#!/usr/bin/env python3
"""
Generate accuracy breakdown appendix by year and round for train and test sets.
Creates a pivot table format with rounds as rows and years as columns.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import pandas as pd
import numpy as np
from config import Settings
from src.models.prediction_cache import PredictionCache

settings = Settings()

# Load cached predictions
print("Loading cached predictions...")
prediction_cache = PredictionCache(settings)
all_predictions = prediction_cache.load_cached_predictions()

# Load match metadata for year/round info
mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet')

# Merge predictions with metadata
df = all_predictions.merge(mdf[['mid', 'year', 'round_num']], on='mid', how='left')

# Add 'correct' column
df['correct'] = (df['y_true'] == df['y_pred'])

# Split into train and test
train_df = df[df['split'] == 'train'].copy()
test_df = df[df['split'] == 'test'].copy()

print("\n" + "=" * 80)
print("APPENDIX: ACCURACY ANALYSIS BY YEAR AND ROUND")
print("=" * 80)

# TRAINING SET
print("\n📊 TRAINING SET ACCURACY")
print("=" * 80)
print("\nAccuracy by Round and Year (%):")
print("-" * 80)

# Create pivot table for training set
train_pivot = train_df.pivot_table(
    values='correct',
    index='round_num',
    columns='year',
    aggfunc='mean'
) * 100

# Add totals
train_pivot['Total'] = train_df.groupby('round_num')['correct'].mean() * 100
year_totals = train_df.groupby('year')['correct'].mean() * 100
year_totals['Total'] = train_df['correct'].mean() * 100
train_pivot.loc['Total'] = year_totals

# Format and print
print(train_pivot.round(1).to_string())

# Print counts
print("\n\nMatch Counts by Round and Year:")
print("-" * 80)
train_counts = train_df.pivot_table(
    values='mid',
    index='round_num',
    columns='year',
    aggfunc='count',
    fill_value=0
)
train_counts['Total'] = train_df.groupby('round_num').size()
year_count_totals = train_df.groupby('year').size()
year_count_totals['Total'] = len(train_df)
train_counts.loc['Total'] = year_count_totals
print(train_counts.astype(int).to_string())

# TEST SET
print("\n\n📊 TEST SET ACCURACY")
print("=" * 80)
print("\nAccuracy by Round and Year (%):")
print("-" * 80)

# Create pivot table for test set
test_pivot = test_df.pivot_table(
    values='correct',
    index='round_num',
    columns='year',
    aggfunc='mean'
) * 100

# Add totals
test_pivot['Total'] = test_df.groupby('round_num')['correct'].mean() * 100
year_totals_test = test_df.groupby('year')['correct'].mean() * 100
year_totals_test['Total'] = test_df['correct'].mean() * 100
test_pivot.loc['Total'] = year_totals_test

# Format and print
print(test_pivot.round(1).to_string())

# Print counts
print("\n\nMatch Counts by Round and Year:")
print("-" * 80)
test_counts = test_df.pivot_table(
    values='mid',
    index='round_num',
    columns='year',
    aggfunc='count',
    fill_value=0
)
test_counts['Total'] = test_df.groupby('round_num').size()
year_count_totals_test = test_df.groupby('year').size()
year_count_totals_test['Total'] = len(test_df)
test_counts.loc['Total'] = year_count_totals_test
print(test_counts.astype(int).to_string())

print("\n" + "=" * 80)
print(f"\nOverall Training Accuracy: {train_df['correct'].mean() * 100:.2f}%")
print(f"Overall Test Accuracy: {test_df['correct'].mean() * 100:.2f}%")
print("=" * 80)
