#!/usr/bin/env python3
"""Debug prediction data preprocessing."""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY

def debug_prediction_data():
    settings = Settings()
    
    # Load prediction data
    prediction_csv = settings.PROCESSED_VERSION_DIR / "xdf_prediction.csv"
    prediction_df = pd.read_csv(prediction_csv)
    print(f"Raw prediction data shape: {prediction_df.shape}")
    print(f"Raw prediction features:\n{prediction_df[FEATURE_CONTINUOUS + FEATURE_BINARY].head()}")
    
    # Load preprocessors
    ohe = joblib.load(settings.PROCESSED_VERSION_DIR / 'ohe.pkl')
    
    # Extract continuous and binary features
    x_cont = prediction_df[FEATURE_CONTINUOUS]
    x_bin = prediction_df[FEATURE_BINARY].fillna(0).astype(int)
    
    print(f"\nContinuous features shape: {x_cont.shape}")
    print(f"Binary features shape: {x_bin.shape}")
    
    # Apply binning to continuous features
    custom_bins = settings.CUSTOM_BINS
    bin_labels = settings.BIN_LABELS
    print(f"Custom bins: {custom_bins}")
    print(f"Bin labels: {bin_labels}")
    
    x_cont_with_bins = x_cont.copy()
    for col in FEATURE_CONTINUOUS:
        binned_values = pd.cut(x_cont_with_bins[col], bins=custom_bins, labels=bin_labels)
        x_cont_with_bins[f'{col}_binned'] = binned_values
        print(f"{col}: {x_cont_with_bins[col].iloc[0]:.1f} → {binned_values.iloc[0]}")
    
    # One-hot encode binned features
    binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
    x_binned_encoded = ohe.transform(x_cont_with_bins[binned_cols])
    
    print(f"\nOne-hot encoded shape: {x_binned_encoded.shape}")
    print(f"Sample one-hot encoded (first row): {x_binned_encoded[0]}")
    
    # Get feature names
    binned_feature_names = ohe.get_feature_names_out(binned_cols)
    print(f"Feature names: {binned_feature_names}")
    
    # Create dataframe
    X_binned_df = pd.DataFrame(
        x_binned_encoded, 
        columns=binned_feature_names, 
        index=x_cont_with_bins.index
    )
    
    # Combine with binary features
    X_pred = pd.concat([X_binned_df, x_bin], axis=1)
    print(f"\nFinal prediction features shape: {X_pred.shape}")
    print(f"Final feature names: {X_pred.columns.tolist()}")
    print(f"Sample final features (first row):\n{X_pred.iloc[0]}")
    
    # Test with model
    model = joblib.load(settings.PROCESSED_VERSION_DIR / 'model.pkl')
    test_pred = model.predict_proba(X_pred.values[:1])
    print(f"\nTest prediction: {test_pred}")

if __name__ == "__main__":
    debug_prediction_data()