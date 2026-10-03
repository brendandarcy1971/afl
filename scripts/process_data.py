#!/usr/bin/env python3
"""
Process raw AFL data into features for model training.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.data_pipeline import DataPipeline


def main():
    """Run the data processing pipeline."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    print("[process_data] Initialising pipeline...", flush=True)
    pipeline = DataPipeline()

    # Run all transformations
    data = pipeline.run_transformations()

    # Validate output
    if pipeline.validate_output():
        print("\n✅ Data processing complete!")
        print(f"📁 Processed data saved to: {pipeline.settings.PROCESSED_VERSION_DIR}")
        return 0
    else:
        print("\n❌ Data processing failed - some output files are missing!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
