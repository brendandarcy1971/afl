#!/usr/bin/env python3

"""
AFL Model Combined Report
Trains model and generates benchmark report with detailed model analysis appendix
"""

import os
import sys
import argparse
from pathlib import Path

# ANSI color codes
RED = '\033[0;31m'
GREEN = '\033[0;32m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
PURPLE = '\033[0;35m'
CYAN = '\033[0;36m'
NC = '\033[0m'  # No Color

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="AFL Model Training & Comprehensive Report Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/report.py                    # Full pipeline (train + tune + report)
  python3 scripts/report.py --skip-training   # Skip training, use existing model
  python3 scripts/report.py --skip-tuning     # Skip hyperparameter tuning
  python3 scripts/report.py --reports-only    # Skip training and tuning, generate report only

Note: Benchmark report has been deprecated. Only detailed reports are generated.
        """
    )
    
    # Main workflow options
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip model training, use existing trained model')
    parser.add_argument('--skip-tuning', action='store_true', 
                        help='Skip hyperparameter tuning')
    parser.add_argument('--reports-only', action='store_true',
                        help='Skip training and tuning, only generate reports')
    
    # Report type options (benchmark report deprecated - only detailed report available)
    # Keeping --only-detailed for backwards compatibility but it's now the default
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Get script directory and project root
    script_dir = Path(__file__).parent.absolute()
    project_root = script_dir.parent
    
    print(f"{BLUE}==========================================={NC}")
    print(f"{BLUE}🏈 AFL Model Training & Report{NC}")
    print(f"{BLUE}==========================================={NC}")
    print()
    
    # Change to project root
    os.chdir(project_root)
    sys.path.append(str(project_root))
    
    try:
        from scripts.utils.reporting_pipeline import ReportingPipeline
        from scripts.utils.training_pipeline import TrainingPipeline
        
        # Training phase
        if not args.reports_only and not args.skip_training:
            print(f"{CYAN}Training model...{NC}")
            training_pipeline = TrainingPipeline()
            model, metrics = training_pipeline.run()
            print(f"{GREEN}✅ Model training complete!{NC}")
        elif args.skip_training or args.reports_only:
            print(f"{YELLOW}⏭️  Skipping model training (using existing model){NC}")
        
        # Hyperparameter tuning phase
        if not args.reports_only and not args.skip_tuning:
            print(f"{CYAN}Running hyperparameter tuning...{NC}")
            from scripts.hyperparameter_tuning import HyperparameterTuner
            tuner = HyperparameterTuner()
            tuning_results = tuner.run_grid_search()
            tuner.save_results()
            print(f"{GREEN}✅ Hyperparameter tuning complete!{NC}")
        elif args.skip_tuning or args.reports_only:
            print(f"{YELLOW}⏭️  Skipping hyperparameter tuning{NC}")
        
        # Report generation phase (benchmark report deprecated, only detailed report)
        pipeline = ReportingPipeline()

        print(f"{CYAN}Generating detailed model report...{NC}")
        detailed_results = pipeline.run(['detailed'])

        if detailed_results['status'] != 'success':
            print(f"\n❌ Detailed report generation failed: {detailed_results.get('error', 'Unknown error')}")
            sys.exit(1)

        # Show results
        print(f"\n✅ Report generation complete!")
        print(f"📁 Detailed report: {detailed_results['reports'].get('detailed', 'N/A')}")

        # Summary
        print(f"\n{GREEN}📊 Report Summary:{NC}")
        if not args.reports_only and not args.skip_training:
            print(f"  ✅ Model trained with new hyperparameters")
        if not args.reports_only and not args.skip_tuning:
            print(f"  ✅ Hyperparameter tuning completed")
        print(f"  ✅ Detailed model analysis generated")
            
    except Exception as e:
        print(f"\n❌ Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print(f"{GREEN}✅ Training and report generation complete!{NC}")

if __name__ == "__main__":
    main()