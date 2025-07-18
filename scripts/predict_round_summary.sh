#!/bin/bash

# AFL Round Prediction Summary Script
# Quick access to prediction pipeline functionality

echo "🏈 AFL Round Prediction Pipeline"
echo "================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Run 'make setup' first."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check arguments
if [ $# -eq 0 ]; then
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  summary-20      - Round 20 summary only"
    echo "  deep-20         - Round 20 with deep dive analysis"
    echo "  summary-21      - Round 21 summary only"
    echo "  deep-21         - Round 21 with deep dive analysis"
    echo "  compare         - Compare Round 20 vs 21"
    echo "  verbose-20      - Round 20 with detailed calculation steps"
    echo "  help            - Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 summary-20   # Quick Round 20 summary"
    echo "  $0 deep-20      # Detailed Round 20 analysis"
    echo "  $0 compare      # Compare multiple rounds"
    exit 1
fi

case $1 in
    "summary-20")
        echo "🏈 Generating Round 20 Summary..."
        python scripts/run_prediction_pipeline.py --round 20 --summary-only
        ;;
    "deep-20")
        echo "🏈 Generating Round 20 Deep Dive Analysis..."
        python scripts/run_prediction_pipeline.py --round 20 --deep-dive
        ;;
    "summary-21")
        echo "🏈 Generating Round 21 Summary..."
        python scripts/run_prediction_pipeline.py --round 21 --summary-only
        ;;
    "deep-21")
        echo "🏈 Generating Round 21 Deep Dive Analysis..."
        python scripts/run_prediction_pipeline.py --round 21 --deep-dive
        ;;
    "compare")
        echo "🏈 Comparing Rounds..."
        python scripts/run_prediction_pipeline.py --compare-rounds
        ;;
    "verbose-20")
        echo "🏈 Generating Round 20 with verbose output..."
        python scripts/run_prediction_pipeline.py --round 20 --verbose --summary-only
        ;;
    "help")
        echo "🏈 AFL Prediction Pipeline Help"
        echo "=============================="
        echo ""
        echo "SUMMARY OUTPUT:"
        echo "  • Quick prediction overview"
        echo "  • Confidence rankings"
        echo "  • Home advantage analysis"
        echo "  • Venue breakdown"
        echo ""
        echo "DEEP DIVE OUTPUT:"
        echo "  • Detailed feature analysis"
        echo "  • Match context and travel info"
        echo "  • Key insights and explanations"
        echo "  • Individual match breakdowns"
        echo ""
        echo "COMPARE OUTPUT:"
        echo "  • Side-by-side round analysis"
        echo "  • Confidence comparisons"
        echo "  • Home advantage trends"
        echo ""
        python scripts/run_prediction_pipeline.py --help
        ;;
    *)
        echo "❌ Unknown option: $1"
        echo "Run '$0 help' for usage information"
        exit 1
        ;;
esac