#!/usr/bin/env python
"""Train model with cross-validation."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
from pipelines.training_pipeline import TrainingPipeline


def main():
    """Main function to run cross-validation training."""
    parser = argparse.ArgumentParser(description="Train AFL model with cross-validation")
    parser.add_argument(
        "--cv-type", 
        choices=["standard", "stratified", "timeseries"], 
        default="stratified",
        help="Type of cross-validation to use"
    )
    parser.add_argument(
        "--n-folds", 
        type=int, 
        default=5,
        help="Number of folds for cross-validation"
    )
    
    args = parser.parse_args()
    
    # Create and run training pipeline with cross-validation
    pipeline = TrainingPipeline(
        use_cross_validation=True,
        cv_type=args.cv_type
    )
    
    print(f"Starting cross-validation training with {args.n_folds}-fold {args.cv_type} CV")
    
    model, metrics = pipeline.run()
    
    print("\n=== Cross-Validation Training Complete ===")
    print(f"CV Results saved to processed data directory")
    print(f"Model and metrics saved successfully")
    
    return model, metrics


if __name__ == "__main__":
    main()