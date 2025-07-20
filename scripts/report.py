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
  python scripts/combined_report.py                    # Full pipeline (default)
  python scripts/combined_report.py --skip-training   # Skip training, use existing model
  python scripts/combined_report.py --skip-tuning     # Skip hyperparameter tuning
  python scripts/combined_report.py --only-benchmark  # Only benchmark report
  python scripts/combined_report.py --only-detailed   # Only detailed report
  python scripts/combined_report.py --reports-only    # Skip training and tuning
  python scripts/combined_report.py --only-benchmark --skip-tuning  # Benchmark only, skip tuning
        """
    )
    
    # Main workflow options
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip model training, use existing trained model')
    parser.add_argument('--skip-tuning', action='store_true', 
                        help='Skip hyperparameter tuning')
    parser.add_argument('--reports-only', action='store_true',
                        help='Skip training and tuning, only generate reports')
    
    # Report type options  
    parser.add_argument('--only-benchmark', action='store_true',
                        help='Generate only benchmark report (no detailed report)')
    parser.add_argument('--only-detailed', action='store_true',
                        help='Generate only detailed report (no benchmark)')
    parser.add_argument('--no-combine', action='store_true',
                        help='Don\'t create combined report file')
    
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
        from pipelines.reporting_pipeline import ReportingPipeline
        from pipelines.training_pipeline import TrainingPipeline
        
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
        
        # Report generation phase
        pipeline = ReportingPipeline()
        benchmark_results = None
        detailed_results = None
        
        # Generate benchmark report
        if not args.only_detailed:
            print(f"{CYAN}Generating benchmark report...{NC}")
            benchmark_results = pipeline.run(['benchmark'])
            
            if benchmark_results['status'] != 'success':
                print(f"\n❌ Benchmark report generation failed: {benchmark_results.get('error', 'Unknown error')}")
                sys.exit(1)
        
        # Generate detailed report  
        if not args.only_benchmark:
            print(f"{CYAN}Generating detailed report...{NC}")
            detailed_results = pipeline.run(['detailed'])
            
            if detailed_results['status'] != 'success':
                print(f"\n❌ Detailed report generation failed: {detailed_results.get('error', 'Unknown error')}")
                sys.exit(1)
        
        # Combine reports (unless disabled)
        combined_report_path = None
        if not args.no_combine and benchmark_results and detailed_results:
            print(f"{CYAN}Combining reports...{NC}")
            combined_report_path = pipeline.reports_dir / f'combined_report_{pipeline.timestamp}.txt'
            
            with open(combined_report_path, 'w') as combined_file:
                # Write benchmark report
                if 'benchmark' in benchmark_results['reports']:
                    benchmark_path = benchmark_results['reports']['benchmark']
                    with open(benchmark_path, 'r') as benchmark_file:
                        combined_file.write(benchmark_file.read())
                
                # Add separator
                combined_file.write("\n\n")
                combined_file.write("=" * 80 + "\n")
                combined_file.write("APPENDIX: DETAILED MODEL ANALYSIS\n")
                combined_file.write("=" * 80 + "\n\n")
                
                # Write detailed report
                if 'detailed' in detailed_results['reports']:
                    detailed_path = detailed_results['reports']['detailed']
                    with open(detailed_path, 'r') as detailed_file:
                        combined_file.write(detailed_file.read())
        
        # Show results
        print(f"\n✅ Report generation complete!")
        if benchmark_results:
            print(f"📁 Benchmark report: {benchmark_results['reports'].get('benchmark', 'N/A')}")
        if detailed_results:
            print(f"📁 Detailed report: {detailed_results['reports'].get('detailed', 'N/A')}")
        if combined_report_path:
            print(f"📁 Combined report: {combined_report_path}")
        
        # Summary
        print(f"\n{GREEN}📊 Report Summary:{NC}")
        if not args.reports_only and not args.skip_training:
            print(f"  ✅ Model trained with new hyperparameters")
        if not args.reports_only and not args.skip_tuning:
            print(f"  ✅ Hyperparameter tuning completed")
        if benchmark_results:
            print(f"  ✅ Benchmark analysis generated")
        if detailed_results:
            print(f"  ✅ Detailed model analysis generated")
        if combined_report_path:
            print(f"  ✅ Combined comprehensive report created")
            
    except Exception as e:
        print(f"\n❌ Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print(f"{GREEN}✅ Training and combined report generation complete!{NC}")

if __name__ == "__main__":
    main()