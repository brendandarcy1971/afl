#!/usr/bin/env python3
"""Command-line interface for data processing."""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from pipelines.data_pipeline import DataPipeline


def main():
    parser = argparse.ArgumentParser(description="Process AFL data")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate existing processed data"
    )
    
    args = parser.parse_args()
    
    pipeline = DataPipeline()
    
    if args.validate_only:
        print("Validating existing data...")
        if pipeline.validate_output():
            print("\n✓ All data files are present and valid!")
            sys.exit(0)
        else:
            print("\n✗ Some data files are missing!")
            sys.exit(1)
    else:
        # Run full processing pipeline
        data = pipeline.run_transformations()
        
        # Validate output
        if pipeline.validate_output():
            print("\n✓ Data processing completed successfully!")
            sys.exit(0)
        else:
            print("\n✗ Data processing failed!")
            sys.exit(1)


if __name__ == "__main__":
    main()