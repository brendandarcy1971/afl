#!/bin/bash

# AFL Data Analysis - Run Model and Generate Reports Only
# This script assumes data has already been processed

set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Timestamp
RUN_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo -e "${BLUE}${BOLD}===========================================${NC}"
echo -e "${BLUE}${BOLD}🏈 AFL Model Training & Reporting${NC}"
echo -e "${BLUE}${BOLD}===========================================${NC}"
echo ""

# Check virtual environment
if [[ -f "venv/bin/activate" ]]; then
    source venv/bin/activate
fi

# Check if processed data exists
if [ ! -f "data/processed/v1/xdf.parquet" ]; then
    echo -e "${YELLOW}Warning: Processed data not found.${NC}"
    echo "Running data processing first..."
    make process
fi

# Step 1: Train model
echo -e "${CYAN}➜ Training model...${NC}"
make train

# Step 2: Generate all reports
echo -e "${CYAN}➜ Generating reports...${NC}"
make report-all

# Summary
echo ""
echo -e "${GREEN}${BOLD}✅ All reports generated successfully!${NC}"
echo ""

# Find and display generated reports
echo -e "${BOLD}Generated files:${NC}"
ls -lt reports/*.txt reports/*.csv 2>/dev/null | head -10 | while read line; do
    echo "  $line"
done

echo ""
echo -e "${CYAN}To view reports, check the reports/ directory${NC}"