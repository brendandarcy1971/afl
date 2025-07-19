#!/usr/bin/env python3
"""
Generate AFL model analysis reports using the ReportingPipeline.

Usage:
    python scripts/generate_reports.py              # Generate all reports
    python scripts/generate_reports.py detailed     # Generate detailed report only
    python scripts/generate_reports.py benchmark    # Generate benchmark report only
    python scripts/generate_reports.py csv          # Export metrics to CSV only
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from pipelines.reporting_pipeline import ReportingPipeline


def main():
    """Main entry point for report generation."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Generate AFL model analysis reports',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        'report_types',
        nargs='*',
        choices=['detailed', 'benchmark', 'csv', 'all'],
        default=['all'],
        help='Types of reports to generate (default: all)'
    )
    
    args = parser.parse_args()
    
    # If no report types specified, generate all
    if not args.report_types:
        args.report_types = ['all']
    
    # Run the reporting pipeline
    print("🏈 AFL Data Analysis - Report Generation")
    print("=" * 50)
    
    pipeline = ReportingPipeline()
    results = pipeline.run(args.report_types)
    
    # Display results
    if results['status'] == 'success':
        print("\n✅ Report generation completed successfully!")
        print(f"📁 Reports saved to: {results['reports_dir']}")
        
        if 'reports' in results:
            print("\nGenerated reports:")
            for report_type, path in results['reports'].items():
                print(f"  - {report_type}: {path}")
                
        return 0
    else:
        print(f"\n❌ Report generation failed: {results.get('error', 'Unknown error')}")
        return 1


if __name__ == '__main__':
    sys.exit(main())