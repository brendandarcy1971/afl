#!/usr/bin/env python3
"""
Explore different approaches to handle missing data in AFL dataset.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from config import Settings

def load_data():
    """Load the AFL dataset."""
    settings = Settings()
    x = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")
    y = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "ydf.parquet")
    
    # Filter for matches after 2004 (consistent with current pipeline)
    x_filtered = x[x['mid'] > 300].reset_index(drop=True)
    y_filtered = y[y['mid'] > 300].reset_index(drop=True)
    
    return x_filtered, y_filtered

def analyze_missing_data_options():
    """Analyze different approaches to handle missing data."""
    print("🔍 EXPLORING MISSING DATA SOLUTIONS")
    print("=" * 50)
    
    x, y = load_data()
    
    # Define the problematic features
    missing_features = ['net_fantasy6', 'net_disposal6', 'net_inexperience']
    available_features = [col for col in x.columns if col not in missing_features + ['mid']]
    
    print(f"📊 Dataset Overview:")
    print(f"   Total samples: {len(x)}")
    print(f"   Complete samples: {(~x[missing_features].isna().any(axis=1)).sum()}")
    print(f"   Missing samples: {(x[missing_features].isna().any(axis=1)).sum()}")
    print(f"   Available features: {len(available_features)}")
    
    return x, y, missing_features, available_features

def approach_1_simple_imputation(x, missing_features):
    """Approach 1: Simple imputation strategies."""
    print(f"\n🔧 APPROACH 1: SIMPLE IMPUTATION")
    print("-" * 40)
    
    strategies = ['mean', 'median', 'constant']
    results = {}
    
    for strategy in strategies:
        x_imputed = x.copy()
        
        if strategy == 'constant':
            # Use 0 for net features (neutral)
            imputer = SimpleImputer(strategy='constant', fill_value=0)
        else:
            imputer = SimpleImputer(strategy=strategy)
        
        # Apply imputation
        x_imputed[missing_features] = imputer.fit_transform(x[missing_features])
        
        # Calculate imputed values
        missing_mask = x[missing_features].isna().any(axis=1)
        imputed_values = x_imputed[missing_mask][missing_features]
        
        results[strategy] = {
            'complete_samples': len(x_imputed),
            'imputed_samples': missing_mask.sum(),
            'sample_imputed_values': imputed_values.iloc[:5].to_dict('records') if len(imputed_values) > 0 else []
        }
        
        print(f"   {strategy.capitalize()} Imputation:")
        print(f"     Complete samples: {results[strategy]['complete_samples']}")
        print(f"     Imputed samples: {results[strategy]['imputed_samples']}")
        if results[strategy]['sample_imputed_values']:
            print(f"     Sample values: {results[strategy]['sample_imputed_values'][0]}")
    
    return results

def approach_2_knn_imputation(x, missing_features, available_features):
    """Approach 2: KNN imputation using available features."""
    print(f"\n🔧 APPROACH 2: KNN IMPUTATION")
    print("-" * 40)
    
    # Use only available features for KNN
    feature_subset = available_features[:10]  # Use first 10 available features
    
    print(f"   Using features: {feature_subset}")
    
    # Prepare data for KNN
    x_knn = x[feature_subset + missing_features].copy()
    
    # Remove rows where ALL features are missing
    complete_feature_mask = ~x_knn[feature_subset].isna().all(axis=1)
    x_knn = x_knn[complete_feature_mask]
    
    print(f"   Samples with some available features: {len(x_knn)}")
    
    # Apply KNN imputation
    try:
        imputer = KNNImputer(n_neighbors=5)
        x_knn_imputed = imputer.fit_transform(x_knn)
        
        # Convert back to DataFrame
        x_knn_df = pd.DataFrame(x_knn_imputed, columns=x_knn.columns)
        
        # Check results
        missing_before = x_knn[missing_features].isna().sum().sum()
        missing_after = x_knn_df[missing_features].isna().sum().sum()
        
        print(f"   Missing values before: {missing_before}")
        print(f"   Missing values after: {missing_after}")
        print(f"   Sample imputed values: {x_knn_df[missing_features].iloc[:3].to_dict('records')}")
        
        return x_knn_df
        
    except Exception as e:
        print(f"   ❌ KNN imputation failed: {e}")
        return None

def approach_3_feature_substitution(x, y):
    """Approach 3: Use alternative features that have more complete data."""
    print(f"\n🔧 APPROACH 3: FEATURE SUBSTITUTION")
    print("-" * 40)
    
    # Analyze completeness of all features
    completeness = {}
    for col in x.columns:
        if col != 'mid':
            complete_pct = (1 - x[col].isna().mean()) * 100
            completeness[col] = complete_pct
    
    # Sort by completeness
    sorted_features = sorted(completeness.items(), key=lambda x: x[1], reverse=True)
    
    print(f"   Feature completeness:")
    for feature, pct in sorted_features[:10]:
        print(f"     {feature}: {pct:.1f}%")
    
    # Find alternative features with high completeness
    high_completeness_features = [f for f, pct in sorted_features if pct > 80]
    
    print(f"\n   High completeness features ({len(high_completeness_features)}):")
    for feature in high_completeness_features[:10]:
        print(f"     • {feature}")
    
    return high_completeness_features

def approach_4_temporal_modeling(x, missing_features):
    """Approach 4: Use temporal patterns to predict missing values."""
    print(f"\n🔧 APPROACH 4: TEMPORAL MODELING")
    print("-" * 40)
    
    # Add year column for temporal analysis
    x_temporal = x.copy()
    
    # Check if we have any temporal patterns
    temporal_features = [col for col in x.columns if 'year' in col.lower() or 'rid' in col.lower()]
    print(f"   Available temporal features: {temporal_features}")
    
    if temporal_features:
        # Try to use temporal features to predict missing values
        for feature in missing_features:
            complete_mask = ~x_temporal[feature].isna()
            if complete_mask.sum() > 100:  # Need enough complete data
                print(f"   {feature}: {complete_mask.sum()} complete samples for modeling")
            else:
                print(f"   {feature}: Not enough complete data ({complete_mask.sum()} samples)")
    
    return temporal_features

def approach_5_hybrid_strategy(x, y):
    """Approach 5: Hybrid strategy combining multiple approaches."""
    print(f"\n🔧 APPROACH 5: HYBRID STRATEGY")
    print("-" * 40)
    
    missing_features = ['net_fantasy6', 'net_disposal6', 'net_inexperience']
    
    # Strategy: Use different approaches for different time periods
    x_hybrid = x.copy()
    
    # For recent data (2020+): Keep as-is (complete)
    recent_mask = x['year'] >= 2020 if 'year' in x.columns else x.index >= len(x) * 0.7
    
    # For older data: Use simple imputation or feature substitution
    older_mask = ~recent_mask
    
    print(f"   Recent data (keep complete): {recent_mask.sum() if hasattr(recent_mask, 'sum') else 'N/A'}")
    print(f"   Older data (needs imputation): {older_mask.sum() if hasattr(older_mask, 'sum') else 'N/A'}")
    
    # Apply zero imputation for older data
    for feature in missing_features:
        if feature in x_hybrid.columns:
            x_hybrid.loc[older_mask, feature] = x_hybrid.loc[older_mask, feature].fillna(0)
    
    # Check results
    remaining_missing = x_hybrid[missing_features].isna().sum().sum()
    print(f"   Remaining missing values: {remaining_missing}")
    
    return x_hybrid

def evaluate_approaches():
    """Evaluate different approaches."""
    print(f"\n📊 EVALUATION SUMMARY")
    print("=" * 50)
    
    x, y, missing_features, available_features = analyze_missing_data_options()
    
    # Approach 1: Simple imputation
    simple_results = approach_1_simple_imputation(x, missing_features)
    
    # Approach 2: KNN imputation
    knn_result = approach_2_knn_imputation(x, missing_features, available_features)
    
    # Approach 3: Feature substitution
    alternative_features = approach_3_feature_substitution(x, y)
    
    # Approach 4: Temporal modeling
    temporal_features = approach_4_temporal_modeling(x, missing_features)
    
    # Approach 5: Hybrid strategy
    hybrid_result = approach_5_hybrid_strategy(x, y)
    
    print(f"\n🎯 RECOMMENDATIONS:")
    print(f"   1. SHORT-TERM: Use simple imputation (zero/mean) for 4,007 samples")
    print(f"   2. MEDIUM-TERM: Develop alternative features with higher completeness")
    print(f"   3. LONG-TERM: Create separate models for different time periods")
    print(f"   4. BEST PRACTICE: Use hybrid approach with recent complete data + imputed historical data")

if __name__ == "__main__":
    evaluate_approaches()