#!/usr/bin/env python3

"""
AFL Model Benchmarking Report
Compares trained model against naive baseline estimators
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
    print(f"{BLUE}🏈 AFL Model Benchmarking Report{NC}")
    print(f"{BLUE}==========================================={NC}")
    print()
    
    # Change to project root
    os.chdir(project_root)
    sys.path.append(str(project_root))
    
    print(f"{GREEN}Running benchmark analysis...{NC}")
    
    try:
        from pipelines.reporting_pipeline import ReportingPipeline
        
        # Run benchmark report
        pipeline = ReportingPipeline()
        results = pipeline.run(['benchmark'])
        
        # Show results
        if results['status'] == 'success':
            print(f"\n✅ Report generated successfully!")
            if 'benchmark' in results['reports']:
                print(f"📁 Benchmark report saved to: {results['reports']['benchmark']}")
        else:
            print(f"\n❌ Report generation failed: {results.get('error', 'Unknown error')}")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n❌ Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print(f"{GREEN}✅ Benchmark report generation complete!{NC}")

if __name__ == "__main__":
    main()