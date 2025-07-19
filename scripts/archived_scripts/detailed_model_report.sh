#!/bin/bash

# Enhanced AFL Model Report using ReportingPipeline
# Provides comprehensive model summary, feature importance, and benchmarking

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
echo -e "${BLUE}🏈 AFL Model Comprehensive Analysis${NC}"
echo -e "${BLUE}===========================================${NC}"
echo ""

cd "$PROJECT_ROOT"

# Run the reporting pipeline
echo -e "${GREEN}Running detailed model analysis...${NC}"
python3 -c "
import sys
sys.path.append('.')
from pipelines.reporting_pipeline import ReportingPipeline

# Run detailed report
pipeline = ReportingPipeline()
results = pipeline.run(['detailed'])

# Show results
if results['status'] == 'success':
    print(f\"\n✅ Report generated successfully!\")
    if 'detailed' in results['reports']:
        print(f\"📁 Detailed report saved to: {results['reports']['detailed']}\")
else:
    print(f\"\n❌ Report generation failed: {results.get('error', 'Unknown error')}\")
    exit(1)
"

echo ""
echo -e "${GREEN}✅ Detailed model report generation complete!${NC}"