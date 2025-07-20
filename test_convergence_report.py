#!/usr/bin/env python3
"""Test the training convergence section in isolation."""

import sys
from pathlib import Path
import tempfile
import os

# Add src to path  
sys.path.append(str(Path(__file__).parent / 'src'))
os.chdir(Path(__file__).parent)

try:
    from pipelines.reporting_pipeline import ReportingPipeline
    
    # Create a temporary file to test the method
    pipeline = ReportingPipeline()
    
    # Load model and data
    if pipeline._load_model_and_data():
        print("✅ Model and data loaded successfully")
        
        # Test the training convergence method
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.txt') as f:
            try:
                pipeline._write_training_convergence(f)
                f.flush()
                
                # Read back the content
                with open(f.name, 'r') as rf:
                    content = rf.read()
                    print("📊 Training Convergence Output:")
                    print("-" * 50)
                    print(content)
                    
            finally:
                # Clean up
                os.unlink(f.name)
                
    else:
        print("❌ Failed to load model and data")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()