#!/bin/bash

# AFL Data Analysis - Quick Model Analysis
# Generates benchmark and detailed reports for existing model

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${BLUE}🏈 AFL Quick Model Analysis${NC}"
echo "============================"
echo ""

# Activate virtual environment if available
[[ -f "venv/bin/activate" ]] && source venv/bin/activate

# Check if model exists
if [ ! -f "data/processed/v1/model.pkl" ]; then
    echo "Error: No trained model found!"
    echo "Please run 'make train' first."
    exit 1
fi

# Generate reports
echo -e "${CYAN}Generating benchmark report...${NC}"
make benchmark

echo ""
echo -e "${CYAN}Generating detailed analysis...${NC}"
make model-analysis

echo ""
echo -e "${GREEN}✅ Analysis complete!${NC}"
echo ""

# Show latest reports
echo "Latest reports:"
ls -t reports/*.txt | head -2 | while read report; do
    echo "  📄 $(basename "$report")"
done