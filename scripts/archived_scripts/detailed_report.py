#!/usr/bin/env python3
"""
Standalone script to generate comprehensive model reports.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from pipelines.reporting_pipeline import ReportingPipeline


def main():
    """Generate all reports."""
    print("Starting report generation...")
    
    pipeline = ReportingPipeline()
    results = pipeline.run()
    
    if results.get('success', False):
        print("\n✓ All reports generated successfully!")
        print(f"✓ Detailed report: {pipeline.detailed_report_path}")
        print(f"✓ Benchmark report: {pipeline.benchmark_report_path}")
        print(f"✓ CSV metrics: {pipeline.csv_report_path}")
    else:
        print("\n✗ Report generation failed")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())