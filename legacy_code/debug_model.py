#!/usr/bin/env python3
"""Debug model weights and predictions."""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from config import Settings

def debug_model():
    settings = Settings()
    
    # Load model
    model = joblib.load(settings.PROCESSED_VERSION_DIR / 'model.pkl')
    print('Model type:', type(model))
    print('Pipeline steps:', model.steps if hasattr(model, 'steps') else 'Not a pipeline')
    
    # Get the logistic model
    if hasattr(model, 'steps'):
        logistic_model = model.steps[-1][1]
        print('Logistic model coef shape:', logistic_model.coef_.shape if hasattr(logistic_model, 'coef_') else 'No coef_')
        if hasattr(logistic_model, 'coef_'):
            print('Coef sum:', logistic_model.coef_.sum())
            print('Coef non-zero:', np.sum(logistic_model.coef_ != 0))
            print('Coef range:', logistic_model.coef_.min(), 'to', logistic_model.coef_.max())
            print('First 10 coefficients:', logistic_model.coef_[:10])
    
    # Test with some sample data
    print('\nTesting with sample data...')
    sample_data = np.array([[1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1]])
    print('Sample data shape:', sample_data.shape)
    
    try:
        pred = model.predict_proba(sample_data)
        print('Sample prediction:', pred)
    except Exception as e:
        print('Error in prediction:', e)

if __name__ == "__main__":
    debug_model()