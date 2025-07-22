#!/usr/bin/env python3
"""Debug training convergence section."""

import sys
from pathlib import Path
import joblib
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from config.settings import Settings

def debug_model_training_history():
    """Debug what's happening with the model's training history."""
    
    settings = Settings()
    model_path = settings.PROCESSED_VERSION_DIR / 'model.pkl'
    
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        return
    
    print("🔍 Loading model for debugging...")
    try:
        model = joblib.load(model_path)
        print(f"✅ Model loaded successfully")
        print(f"Model type: {type(model)}")
        
        # Check if it's a pipeline
        if hasattr(model, 'steps'):
            print(f"📍 Pipeline model with {len(model.steps)} steps:")
            for i, (name, step) in enumerate(model.steps):
                print(f"  Step {i}: {name} ({type(step).__name__})")
            
            # Get logistic regression component
            logistic_model = model.steps[-1][1]
            print(f"📍 Logistic model type: {type(logistic_model).__name__}")
        else:
            logistic_model = model
            print(f"📍 Direct model type: {type(logistic_model).__name__}")
        
        # Check attributes
        print(f"\n🔍 Model attributes:")
        attrs = [attr for attr in dir(logistic_model) if not attr.startswith('_')]
        for attr in sorted(attrs):
            if hasattr(logistic_model, attr):
                value = getattr(logistic_model, attr)
                if attr == 'loss_history_':
                    print(f"  ✅ {attr}: {type(value)} with {len(value) if value else 0} entries")
                    if value and len(value) > 0:
                        print(f"      First 5 values: {value[:5]}")
                        print(f"      Last 5 values: {value[-5:]}")
                elif attr == 'top30_acc_history_':
                    print(f"  ✅ {attr}: {type(value)} with {len(value) if value else 0} entries")
                elif callable(value):
                    print(f"  🔧 {attr}: {type(value).__name__}")
                else:
                    print(f"  📊 {attr}: {type(value).__name__} = {value}")
        
        # Specifically check for training history
        if hasattr(logistic_model, 'loss_history_'):
            loss_history = logistic_model.loss_history_
            if loss_history and len(loss_history) > 0:
                print(f"\n✅ Training history found!")
                print(f"   Length: {len(loss_history)}")
                print(f"   Range: {min(loss_history):.6f} to {max(loss_history):.6f}")
            else:
                print(f"\n❌ Training history is empty or None")
        else:
            print(f"\n❌ No loss_history_ attribute found")
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_model_training_history()