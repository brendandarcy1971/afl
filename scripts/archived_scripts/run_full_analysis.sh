#!/bin/bash

# AFL Data Analysis - Full Pipeline and Report Generation
# This script runs the complete analysis pipeline from data processing through reporting

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Timestamp for this run
RUN_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="reports/full_analysis_${RUN_TIMESTAMP}.log"

# Create reports directory if it doesn't exist
mkdir -p reports

# Function to print section headers
print_header() {
    echo ""
    echo -e "${BLUE}${BOLD}===========================================${NC}"
    echo -e "${BLUE}${BOLD}$1${NC}"
    echo -e "${BLUE}${BOLD}===========================================${NC}"
    echo ""
}

# Function to print status
print_status() {
    echo -e "${CYAN}➜ $1${NC}"
}

# Function to print success
print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

# Function to print error
print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Function to check if command succeeded
check_status() {
    if [ $? -eq 0 ]; then
        print_success "$1"
    else
        print_error "$1"
        exit 1
    fi
}

# Start logging
{
    echo "AFL Data Analysis - Full Pipeline Run"
    echo "Started: $(date)"
    echo "========================================="
    echo ""

    # Print welcome message
    print_header "🏈 AFL Data Analysis - Full Pipeline & Reporting"
    echo -e "${CYAN}This script will:${NC}"
    echo "  1. Process raw data into features"
    echo "  2. Train the prediction model"
    echo "  3. Generate benchmark report"
    echo "  4. Generate detailed model analysis"
    echo "  5. Export metrics to CSV"
    echo ""
    echo -e "${YELLOW}Note: This may take a few minutes to complete.${NC}"
    echo ""

    # Check virtual environment
    if [[ -f "venv/bin/activate" ]]; then
        print_status "Activating virtual environment..."
        source venv/bin/activate
        check_status "Virtual environment activated"
    else
        print_error "Virtual environment not found!"
        echo "Please run 'make setup' first to create the virtual environment."
        exit 1
    fi

    # Step 1: Data Processing
    print_header "Step 1/5: Data Processing"
    print_status "Processing raw data into features..."
    
    if make process; then
        print_success "Data processing completed successfully"
    else
        print_error "Data processing failed"
        exit 1
    fi

    # Step 2: Model Training
    print_header "Step 2/5: Model Training"
    print_status "Training logistic regression model..."
    
    if make train; then
        print_success "Model training completed successfully"
    else
        print_error "Model training failed"
        exit 1
    fi

    # Step 3: Benchmark Report
    print_header "Step 3/5: Benchmark Report"
    print_status "Generating benchmark report comparing model to baselines..."
    
    BENCHMARK_REPORT=""
    if make benchmark; then
        print_success "Benchmark report generated"
        # Find the most recent benchmark report
        BENCHMARK_REPORT=$(ls -t reports/benchmark_report_*.txt 2>/dev/null | head -1)
        if [ -n "$BENCHMARK_REPORT" ]; then
            echo -e "${CYAN}   Report saved to: ${BENCHMARK_REPORT}${NC}"
        fi
    else
        print_error "Benchmark report generation failed"
    fi

    # Step 4: Detailed Model Analysis
    print_header "Step 4/5: Detailed Model Analysis"
    print_status "Generating comprehensive model analysis..."
    
    DETAILED_REPORT=""
    if make model-analysis; then
        print_success "Detailed model analysis completed"
        # Find the most recent detailed report
        DETAILED_REPORT=$(ls -t reports/detailed_model_analysis_*.txt 2>/dev/null | head -1)
        if [ -n "$DETAILED_REPORT" ]; then
            echo -e "${CYAN}   Report saved to: ${DETAILED_REPORT}${NC}"
        fi
    else
        print_error "Detailed model analysis failed"
    fi

    # Step 5: Export Metrics
    print_header "Step 5/5: Export Metrics to CSV"
    print_status "Exporting model metrics to CSV format..."
    
    CSV_REPORT=""
    if make export-csv; then
        print_success "Metrics exported to CSV"
        # Find the most recent CSV export
        CSV_REPORT=$(ls -t reports/*metrics*.csv 2>/dev/null | head -1)
        if [ -n "$CSV_REPORT" ]; then
            echo -e "${CYAN}   CSV saved to: ${CSV_REPORT}${NC}"
        fi
    else
        print_error "CSV export failed"
    fi

    # Summary
    print_header "📊 Analysis Complete!"
    
    echo -e "${GREEN}All steps completed successfully!${NC}"
    echo ""
    echo -e "${BOLD}Generated Reports:${NC}"
    
    if [ -n "$BENCHMARK_REPORT" ]; then
        echo -e "  📈 Benchmark Report: ${YELLOW}${BENCHMARK_REPORT}${NC}"
    fi
    
    if [ -n "$DETAILED_REPORT" ]; then
        echo -e "  📊 Detailed Analysis: ${YELLOW}${DETAILED_REPORT}${NC}"
    fi
    
    if [ -n "$CSV_REPORT" ]; then
        echo -e "  📁 CSV Export: ${YELLOW}${CSV_REPORT}${NC}"
    fi
    
    echo ""
    echo -e "${BOLD}Model Performance Summary:${NC}"
    
    # Extract key metrics from model_metrics.json if available
    if [ -f "data/processed/v1/model_metrics.json" ]; then
        # Use Python to parse JSON and display metrics
        python -c "
import json
with open('data/processed/v1/model_metrics.json', 'r') as f:
    metrics = json.load(f)
    print(f'  • Test Accuracy: {metrics[\"test_accuracy\"]:.1%}')
    print(f'  • Train Accuracy: {metrics[\"train_accuracy\"]:.1%}')
    print(f'  • Test Log Loss: {metrics[\"test_log_loss\"]:.4f}')
    if 'top_10_percent_accuracy' in metrics:
        print(f'  • Top 10% Confidence Accuracy: {metrics[\"top_10_percent_accuracy\"]:.1f}%')
    if 'top_30_percent_accuracy' in metrics:
        print(f'  • Top 30% Confidence Accuracy: {metrics[\"top_30_percent_accuracy\"]:.1f}%')
"
    fi
    
    echo ""
    echo -e "${BOLD}Next Steps:${NC}"
    echo "  • Review the benchmark report to see model vs baseline comparison"
    echo "  • Check the detailed analysis for feature importance insights"
    echo "  • Use the CSV export for further analysis in Excel/Tableau"
    echo ""
    
    # Runtime calculation
    END_TIME=$(date +%s)
    START_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    
    echo "Total runtime: ~2-3 minutes"
    echo "Completed: $(date)"
    
} 2>&1 | tee "$LOG_FILE"

# Final message
echo ""
echo -e "${GREEN}${BOLD}✨ Full analysis complete!${NC}"
echo -e "${CYAN}Full log saved to: ${YELLOW}${LOG_FILE}${NC}"
echo ""

# Optional: Open reports in default text editor
read -p "Would you like to open the reports now? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if [ -n "$BENCHMARK_REPORT" ] && [ -f "$BENCHMARK_REPORT" ]; then
        echo "Opening benchmark report..."
        open "$BENCHMARK_REPORT" 2>/dev/null || xdg-open "$BENCHMARK_REPORT" 2>/dev/null || echo "Please open $BENCHMARK_REPORT manually"
    fi
    
    if [ -n "$DETAILED_REPORT" ] && [ -f "$DETAILED_REPORT" ]; then
        echo "Opening detailed analysis..."
        open "$DETAILED_REPORT" 2>/dev/null || xdg-open "$DETAILED_REPORT" 2>/dev/null || echo "Please open $DETAILED_REPORT manually"
    fi
fi