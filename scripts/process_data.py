#!/usr/bin/env python3
"""
Process raw AFL data into features for model training.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.data_pipeline import DataPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run AFL data processing pipeline")
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Run Steps 1-3c only (player/match/lineup/FW merge) without regenerating xdf",
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Run Step 4 only, regenerating xdf from existing processed intermediates",
    )
    return parser.parse_args()


def main():
    """Run the data processing pipeline."""
    args = parse_args()
    if args.base_only and args.features_only:
        print("Choose only one of --base-only or --features-only", flush=True)
        return 2

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    print("[process_data] Initialising pipeline...", flush=True)
    pipeline = DataPipeline()

    if args.base_only:
        pipeline.run_base_transformations()
        print("\n✅ Base data processing complete!")
        print(f"📁 Processed data saved to: {pipeline.settings.PROCESSED_VERSION_DIR}")
        return 0

    if args.features_only:
        pipeline.run_feature_engineering()
        if pipeline.validate_output():
            print("\n✅ Feature regeneration complete!")
            print(f"📁 Processed data saved to: {pipeline.settings.PROCESSED_VERSION_DIR}")
            return 0
        print("\n❌ Feature regeneration failed - some output files are missing!")
        return 1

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
