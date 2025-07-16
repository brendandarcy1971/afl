#!/usr/bin/env python
"""Run benchmarking with cross-validation comparisons."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
from pipelines.training_pipeline import TrainingPipeline
from pipelines.reporting_pipeline import ReportingPipeline


def main():
    """Main function to run benchmarking with CV comparisons."""
    parser = argparse.ArgumentParser(description="Run AFL model benchmarking with cross-validation")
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
    parser.add_argument(
        "--skip-training", 
        action="store_true",
        help="Skip training and only generate benchmark report (assumes model exists)"
    )
    
    args = parser.parse_args()
    
    if not args.skip_training:
        print(f"Starting model training with {args.n_folds}-fold {args.cv_type} cross-validation...")
        
        # Create and run training pipeline with cross-validation
        training_pipeline = TrainingPipeline(
            use_cross_validation=True,
            cv_type=args.cv_type
        )
        
        model, metrics = training_pipeline.run()
        
        print("\\n=== Training Complete ===")
        print(f"Model trained with CV results")
    else:
        print("Skipping training - using existing model...")
    
    # Generate comprehensive benchmark report
    print("\\nGenerating comprehensive benchmark report...")
    
    reporting_pipeline = ReportingPipeline()
    results = reporting_pipeline.run(['benchmark'])
    
    print("\\n=== Benchmark Report Complete ===")
    if results['status'] == 'success':
        print(f"✅ Benchmark report generated successfully!")
        if 'benchmark' in results['reports']:
            print(f"📁 Report saved to: {results['reports']['benchmark']}")
        print("\\nReport includes:")
        print("  • Naive baseline comparisons")
        print("  • Cross-validation performance analysis")
        print("  • Feature stability across folds")
        print("  • CV vs single split comparison")
        print("  • Statistical significance testing")
        print("  • Model consistency analysis")
        print("  • Recommendations for improvement")
    else:
        print(f"❌ Benchmark report generation failed: {results.get('error', 'Unknown error')}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())