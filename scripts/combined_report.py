#!/usr/bin/env python3

"""
AFL Model Combined Report
Trains model and generates benchmark report with detailed model analysis appendix
"""

import os
import sys
from pathlib import Path

# ANSI color codes
RED = '\033[0;31m'
GREEN = '\033[0;32m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
PURPLE = '\033[0;35m'
CYAN = '\033[0;36m'
NC = '\033[0m'  # No Color

def main():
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
        
        # Train model first
        print(f"{CYAN}Training model...{NC}")
        training_pipeline = TrainingPipeline()
        model, metrics = training_pipeline.run()
        print(f"{GREEN}✅ Model training complete!{NC}")
        
        # Run benchmark report
        pipeline = ReportingPipeline()
        print(f"{CYAN}Generating benchmark report...{NC}")
        benchmark_results = pipeline.run(['benchmark'])
        
        if benchmark_results['status'] != 'success':
            print(f"\n❌ Benchmark report generation failed: {benchmark_results.get('error', 'Unknown error')}")
            sys.exit(1)
        
        print(f"{CYAN}Generating detailed report...{NC}")
        detailed_results = pipeline.run(['detailed'])
        
        if detailed_results['status'] != 'success':
            print(f"\n❌ Detailed report generation failed: {detailed_results.get('error', 'Unknown error')}")
            sys.exit(1)
        
        # Combine reports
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
            combined_file.write("APPENDIX\n")
            combined_file.write("=" * 80 + "\n\n")
            
            # Write detailed report
            if 'detailed' in detailed_results['reports']:
                detailed_path = detailed_results['reports']['detailed']
                with open(detailed_path, 'r') as detailed_file:
                    combined_file.write(detailed_file.read())
        
        # Show results
        print(f"\n✅ Combined report generated successfully!")
        print(f"📁 Benchmark report: {benchmark_results['reports'].get('benchmark', 'N/A')}")
        print(f"📁 Detailed report: {detailed_results['reports'].get('detailed', 'N/A')}")
        print(f"📁 Combined report: {combined_report_path}")
            
    except Exception as e:
        print(f"\n❌ Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print(f"{GREEN}✅ Training and combined report generation complete!{NC}")

if __name__ == "__main__":
    main()