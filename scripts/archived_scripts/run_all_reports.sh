#!/bin/bash

# Run all reports using the ReportingPipeline
# Generates comprehensive model analysis, benchmarks, and CSV exports

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${BLUE}===========================================${NC}"
echo -e "${BLUE}🏈 AFL Data Analysis - All Reports${NC}"
echo -e "${BLUE}===========================================${NC}"
echo ""

cd "$PROJECT_ROOT"

# Run the reporting pipeline with all report types
echo -e "${GREEN}Generating all reports...${NC}"
python -c "
import sys
sys.path.append('.')
from pipelines.reporting_pipeline import ReportingPipeline

# Run all reports
pipeline = ReportingPipeline()
results = pipeline.run(['all'])

# Show results
if results['status'] == 'success':
    print(f\"\n✅ All reports generated successfully!\")
    print(f\"📁 Reports saved to: {results['reports_dir']}\")
    
    # List generated reports
    if 'reports' in results:
        print(\"\nGenerated reports:\")
        for report_type, path in results['reports'].items():
            print(f\"  - {report_type}: {path}\")
else:
    print(f\"\n❌ Report generation failed: {results.get('error', 'Unknown error')}\")
    exit(1)
"

echo ""
echo -e "${GREEN}✅ All reports generated successfully!${NC}"