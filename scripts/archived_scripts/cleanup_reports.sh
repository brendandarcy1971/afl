#!/bin/bash

# Cleanup Reports - Keep only the most recent report of each type
# Usage: ./scripts/cleanup_reports.sh [--dry-run]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
REPORTS_DIR="$PROJECT_ROOT/reports"

# Parse arguments
DRY_RUN=false
if [[ "$1" == "--dry-run" ]]; then
    DRY_RUN=true
    echo -e "${YELLOW}🔍 DRY RUN MODE - No files will be deleted${NC}"
fi

echo -e "${BLUE}🧹 Cleaning up old reports...${NC}"
echo "=================================================="

# Change to reports directory
cd "$REPORTS_DIR"

# Define all report patterns to clean up
declare -a PATTERNS=(
    "model_metrics_*.csv"
    "detailed_model_report_*.txt"
    "benchmark_report_*.txt"
    "detailed_model_analysis_*.txt"
    "full_analysis_*.log"
    "*_metrics_*.csv"
)

# Track statistics
TOTAL_FILES=0
DELETED_FILES=0
KEPT_FILES=0

# Process each pattern
for PATTERN in "${PATTERNS[@]}"; do
    # Get all files matching this pattern, sorted by modification time (newest first)
    FILES=($(ls -t $PATTERN 2>/dev/null))
    FILE_COUNT=${#FILES[@]}
    
    if [[ $FILE_COUNT -eq 0 ]]; then
        continue  # Skip if no files match
    fi
    
    echo -e "${BLUE}📊 Processing $PATTERN ($FILE_COUNT files)${NC}"
    
    # Keep the most recent file
    MOST_RECENT="${FILES[0]}"
    echo -e "${GREEN}✅ Keeping: $MOST_RECENT${NC}"
    
    # Process files to delete (all except the first/most recent)
    if [[ $FILE_COUNT -gt 1 ]]; then
        for ((i=1; i<${#FILES[@]}; i++)); do
            FILE="${FILES[$i]}"
            echo -e "${RED}🗑️  Deleting: $FILE${NC}"
            TOTAL_FILES=$((TOTAL_FILES + 1))
            
            if [[ "$DRY_RUN" == false ]]; then
                rm "$FILE"
                DELETED_FILES=$((DELETED_FILES + 1))
            else
                echo -e "${YELLOW}   (would delete in real run)${NC}"
            fi
        done
    else
        echo -e "${GREEN}✅ Only one file exists${NC}"
    fi
    
    KEPT_FILES=$((KEPT_FILES + 1))
    echo ""
done

# Handle any remaining CSV files that don't match patterns
REMAINING_CSVS=($(ls -t *.csv 2>/dev/null))
if [[ ${#REMAINING_CSVS[@]} -gt 0 ]]; then
    echo -e "${BLUE}📊 Processing remaining CSV files (${#REMAINING_CSVS[@]} files)${NC}"
    
    # Keep the most recent CSV
    MOST_RECENT_CSV="${REMAINING_CSVS[0]}"
    echo -e "${GREEN}✅ Keeping CSV: $MOST_RECENT_CSV${NC}"
    
    # Process remaining files
    if [[ ${#REMAINING_CSVS[@]} -gt 1 ]]; then
        for ((i=1; i<${#REMAINING_CSVS[@]}; i++)); do
            FILE="${REMAINING_CSVS[$i]}"
            echo -e "${RED}🗑️  Deleting: $FILE${NC}"
            TOTAL_FILES=$((TOTAL_FILES + 1))
            
            if [[ "$DRY_RUN" == false ]]; then
                rm "$FILE"
                DELETED_FILES=$((DELETED_FILES + 1))
            else
                echo -e "${YELLOW}   (would delete in real run)${NC}"
            fi
        done
    fi
fi

# Handle any remaining TXT files
REMAINING_TXTS=($(ls -t *.txt 2>/dev/null))
if [[ ${#REMAINING_TXTS[@]} -gt 0 ]]; then
    echo -e "${BLUE}📊 Processing remaining TXT files (${#REMAINING_TXTS[@]} files)${NC}"
    
    # Keep the most recent TXT
    MOST_RECENT_TXT="${REMAINING_TXTS[0]}"
    echo -e "${GREEN}✅ Keeping TXT: $MOST_RECENT_TXT${NC}"
    
    # Process remaining files
    if [[ ${#REMAINING_TXTS[@]} -gt 1 ]]; then
        for ((i=1; i<${#REMAINING_TXTS[@]}; i++)); do
            FILE="${REMAINING_TXTS[$i]}"
            echo -e "${RED}🗑️  Deleting: $FILE${NC}"
            TOTAL_FILES=$((TOTAL_FILES + 1))
            
            if [[ "$DRY_RUN" == false ]]; then
                rm "$FILE"
                DELETED_FILES=$((DELETED_FILES + 1))
            else
                echo -e "${YELLOW}   (would delete in real run)${NC}"
            fi
        done
    fi
fi

# Summary
echo "=================================================="
echo -e "${BLUE}📋 Cleanup Summary:${NC}"
echo "Total files processed: $TOTAL_FILES"
echo "Files deleted: $DELETED_FILES"
echo "Files kept: $KEPT_FILES"
echo ""

if [[ "$DRY_RUN" == true ]]; then
    echo -e "${YELLOW}🔍 This was a dry run - no files were actually deleted${NC}"
    echo -e "${GREEN}Run without --dry-run to perform actual cleanup${NC}"
else
    echo -e "${GREEN}✅ Cleanup complete!${NC}"
fi

# Show remaining files
echo ""
echo -e "${BLUE}📁 Remaining files:${NC}"
ls -la "$REPORTS_DIR" 2>/dev/null || echo "No files remaining"
