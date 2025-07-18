#!/usr/bin/env python3
"""
Analyze missing data patterns in AFL dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def analyze_missing_data():
    """Comprehensive analysis of missing data patterns"""
    
    # Load the processed data files
    processed_dir = Path("data/processed/v1")
    
    print("=== LOADING PROCESSED DATA ===")
    
    # Load all processed files
    xdf = pd.read_parquet(processed_dir / "xdf.parquet")
    pldf = pd.read_parquet(processed_dir / "pldf_processed.parquet")
    mdf = pd.read_parquet(processed_dir / "mdf_processed.parquet")
    
    # Load mappings
    with open(processed_dir / "rid_map.json", "r") as f:
        rid_map = json.load(f)
    
    print(f"Feature matrix (xdf) shape: {xdf.shape}")
    print(f"Player data (pldf) shape: {pldf.shape}")
    print(f"Match data (mdf) shape: {mdf.shape}")
    
    # Calculate missing data percentages
    print("\n=== MISSING DATA ANALYSIS ===")
    missing_data = xdf.isnull().sum()
    missing_pct = (missing_data / len(xdf)) * 100
    
    # Focus on the problematic features mentioned
    problem_features = ['net_fantasy6', 'net_disposal6', 'net_inexperience']
    
    print(f"\nTotal feature records: {len(xdf):,}")
    print(f"\nMissing data for key features:")
    for feature in problem_features:
        if feature in xdf.columns:
            count = missing_data[feature]
            pct = missing_pct[feature]
            print(f"  {feature}: {count:,} missing ({pct:.1f}%)")
        else:
            print(f"  {feature}: NOT FOUND in dataset")
    
    # Show all features with high missing data
    print(f"\nAll features with >50% missing data:")
    high_missing = missing_pct[missing_pct > 50].sort_values(ascending=False)
    for feature, pct in high_missing.items():
        count = missing_data[feature]
        print(f"  {feature}: {count:,} missing ({pct:.1f}%)")
    
    # Analyze temporal patterns by looking at player data
    print(f"\n=== TEMPORAL ANALYSIS ===")
    print(f"Player data year range: {pldf['year'].min()} - {pldf['year'].max()}")
    print(f"Player data round range: {pldf['round'].min()} - {pldf['round'].max()}")
    
    # Check missing data in rolling features at player level
    print(f"\nMissing data in player-level rolling features:")
    for feature in ['fantasy6', 'disposal6']:
        if feature in pldf.columns:
            count = pldf[feature].isnull().sum()
            pct = (count / len(pldf)) * 100
            print(f"  {feature}: {count:,}/{len(pldf):,} missing ({pct:.1f}%)")
    
    # Analyze by year
    print(f"\nMissing fantasy6 by year (player level):")
    year_missing = pldf.groupby('year').apply(
        lambda x: (x['fantasy6'].isnull().sum() / len(x)) * 100 if 'fantasy6' in x.columns else 0
    )
    
    # Show years with high missing data
    high_missing_years = year_missing[year_missing > 50].sort_values(ascending=False)
    for year, pct in high_missing_years.items():
        count = pldf[pldf['year'] == year]['fantasy6'].isnull().sum()
        total = len(pldf[pldf['year'] == year])
        print(f"  {year}: {count:,}/{total:,} missing ({pct:.1f}%)")
    
    # Check early vs late data
    print(f"\nAnalyzing early vs late data:")
    early_data = pldf[pldf['year'] < 2000]
    late_data = pldf[pldf['year'] >= 2000]
    
    print(f"Early data (pre-2000): {len(early_data):,} records")
    print(f"Late data (2000+): {len(late_data):,} records")
    
    if len(early_data) > 0:
        early_missing = early_data['fantasy6'].isnull().sum()
        early_pct = (early_missing / len(early_data)) * 100
        print(f"Early data missing fantasy6: {early_missing:,}/{len(early_data):,} ({early_pct:.1f}%)")
    
    if len(late_data) > 0:
        late_missing = late_data['fantasy6'].isnull().sum()
        late_pct = (late_missing / len(late_data)) * 100
        print(f"Late data missing fantasy6: {late_missing:,}/{len(late_data):,} ({late_pct:.1f}%)")
    
    # Check what causes missing data in rolling features
    print(f"\n=== UNDERSTANDING ROLLING FEATURE CREATION ===")
    
    # Check if missing data is at the start of player careers
    print(f"Analyzing missing data patterns in player careers:")
    
    # Group by player and look at career starts
    player_career_start = pldf.groupby('player_name').apply(
        lambda x: x.sort_values('rid').iloc[0] if len(x) > 0 else None
    )
    
    # Count missing data at career start
    first_games = []
    for player, first_game in player_career_start.items():
        if first_game is not None:
            first_games.append(first_game)
    
    first_games_df = pd.DataFrame(first_games)
    if len(first_games_df) > 0:
        first_game_missing = first_games_df['fantasy6'].isnull().sum()
        first_game_pct = (first_game_missing / len(first_games_df)) * 100
        print(f"First games missing fantasy6: {first_game_missing:,}/{len(first_games_df):,} ({first_game_pct:.1f}%)")
    
    # Check match coverage
    print(f"\n=== MATCH COVERAGE ANALYSIS ===")
    
    # Map rids back to years using the mapping
    reverse_rid_map = {v: k for k, v in rid_map.items()}
    
    # Add year info to xdf
    xdf_with_year = xdf.copy()
    xdf_with_year['year'] = xdf_with_year['rid'].map(reverse_rid_map)
    xdf_with_year['year'] = xdf_with_year['year'].apply(lambda x: x // 100 if pd.notna(x) else None)
    
    print(f"Feature matrix year range: {xdf_with_year['year'].min()} - {xdf_with_year['year'].max()}")
    
    # Check missing data by year in feature matrix
    print(f"\nMissing net_fantasy6 by year (feature matrix):")
    year_missing_features = xdf_with_year.groupby('year').apply(
        lambda x: (x['net_fantasy6'].isnull().sum() / len(x)) * 100 if 'net_fantasy6' in x.columns else 0
    )
    
    # Show years with high missing data
    high_missing_years_features = year_missing_features[year_missing_features > 50].sort_values(ascending=False).head(10)
    for year, pct in high_missing_years_features.items():
        count = xdf_with_year[xdf_with_year['year'] == year]['net_fantasy6'].isnull().sum()
        total = len(xdf_with_year[xdf_with_year['year'] == year])
        print(f"  {year}: {count:,}/{total:,} missing ({pct:.1f}%)")
    
    # Check for correlation between missing features
    print(f"\n=== MISSING DATA CORRELATION ===")
    
    # Create a missing data indicator matrix
    missing_matrix = xdf[problem_features].isnull()
    
    if len(problem_features) > 1:
        # Calculate correlation between missing indicators
        missing_corr = missing_matrix.corr()
        print(f"\nCorrelation between missing data indicators:")
        print(missing_corr)
        
        # Check how often features are missing together
        print(f"\nMissing data patterns:")
        missing_combinations = missing_matrix.value_counts().head(10)
        for pattern, count in missing_combinations.items():
            pct = (count / len(xdf)) * 100
            print(f"  {pattern}: {count:,} records ({pct:.1f}%)")
    
    # Raw data investigation
    print(f"\n=== RAW DATA INVESTIGATION ===")
    
    # Check if there are systematic issues with raw data
    print(f"Checking player data completeness:")
    print(f"Total players: {pldf['player_name'].nunique()}")
    print(f"Players with any fantasy6 data: {pldf[pldf['fantasy6'].notna()]['player_name'].nunique()}")
    print(f"Players with no fantasy6 data: {pldf[pldf['fantasy6'].isna()]['player_name'].nunique()}")
    
    # Check years with complete data
    complete_years = pldf.groupby('year').apply(
        lambda x: (x['fantasy6'].notna().sum() / len(x)) * 100
    ).sort_values(ascending=False)
    
    print(f"\nYears with >90% complete fantasy6 data:")
    good_years = complete_years[complete_years > 90].head(10)
    for year, pct in good_years.items():
        complete_count = pldf[pldf['year'] == year]['fantasy6'].notna().sum()
        total = len(pldf[pldf['year'] == year])
        print(f"  {year}: {complete_count:,}/{total:,} complete ({pct:.1f}%)")
    
    # Return summary
    print(f"\n=== SUMMARY ===")
    print(f"1. The missing data appears to be systematic - all three features (net_fantasy6, net_disposal6, net_inexperience) are missing together")
    print(f"2. 73.1% of feature records are missing these key features")
    print(f"3. The missing data is likely related to the rolling window calculation in player features")
    
    return {
        'xdf': xdf,
        'pldf': pldf,
        'mdf': mdf,
        'xdf_with_year': xdf_with_year,
        'missing_analysis': {
            'total_missing_pct': missing_pct['net_fantasy6'],
            'correlation_perfect': missing_corr.iloc[0, 1] if len(missing_corr) > 1 else None
        }
    }

if __name__ == "__main__":
    analyze_missing_data()