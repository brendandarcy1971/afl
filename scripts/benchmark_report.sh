#!/bin/bash

# AFL Model Benchmarking Report
# Compares trained model against naive baseline estimators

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
echo -e "${BLUE}🏈 AFL Model Benchmarking Report${NC}"
echo -e "${BLUE}===========================================${NC}"
echo ""

cd "$PROJECT_ROOT"

# Create analysis script
cat > temp_analysis.py << 'EOF'
import pandas as pd
import numpy as np
import json
from pathlib import Path
import joblib

def load_data_and_metrics():
    """Load data and model metrics for analysis."""
    
    # Load target data to calculate baselines - ALWAYS try full dataset first
    try:
        ydf = pd.read_parquet('data/processed/v1/ydf.parquet')
        data_source = "FULL DATASET"
        print(f"✅ Successfully loaded full dataset: {len(ydf):,} matches")
    except Exception as e:
        print(f"❌ Could not load full dataset: {e}")
        print("⚠️  Falling back to sample data - results will NOT be representative!")
        ydf = pd.read_csv('data/processed/v1/ydf_sample.csv')
        data_source = "sample data (LIMITED)"
    
    # Extract home team wins
    home_team_won = ydf['home_team_won']
    if hasattr(home_team_won, 'dtype') and str(home_team_won.dtype) == 'boolean':
        y = home_team_won.fillna(False).astype(int)
    else:
        y = home_team_won.astype(int)
    
    # Load model metrics
    try:
        with open('data/processed/v1/model_metrics.json', 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        print("❌ Model metrics not found. Please run training first.")
        return None, None, None, None
    
    # Try to load test predictions if available
    test_predictions = None
    try:
        # Check if test predictions were saved as separate file
        import os
        test_pred_path = 'data/processed/v1/test_predictions.json'
        if os.path.exists(test_pred_path):
            with open(test_pred_path, 'r') as f:
                test_predictions = json.load(f)
            print("✅ Loaded test predictions from file")
        else:
            print("⚠️  Test predictions file not found. Run 'make train' to generate.")
    except Exception as e:
        print(f"⚠️  Could not load test predictions: {e}")
    
    return y, metrics, data_source, test_predictions

def calculate_baselines(y):
    """Calculate various baseline accuracies."""
    home_win_rate = y.mean()
    
    baselines = {
        'always_home_wins': home_win_rate,
        'always_away_wins': 1 - home_win_rate,
        'random_prediction': 0.5,
        'majority_class': max(home_win_rate, 1 - home_win_rate)
    }
    
    return baselines

def format_percentage(value, use_icons=True):
    """Format value as percentage with optional color coding."""
    if use_icons:
        if value >= 0.6:
            return f"🟢 {value:.1%}"
        elif value >= 0.55:
            return f"🟡 {value:.1%}" 
        else:
            return f"🔴 {value:.1%}"
    else:
        # Plain text version for file output
        if value >= 0.6:
            return f"{value:.1%} (Excellent)"
        elif value >= 0.55:
            return f"{value:.1%} (Good)" 
        else:
            return f"{value:.1%} (Fair)"

def calculate_cumulative_accuracy(y_true, y_prob, percentiles=10):
    """Calculate cumulative accuracy for lift chart."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    sorted_indices = np.argsort(y_prob)[::-1]
    sorted_y_true = y_true[sorted_indices]
    sorted_y_prob = y_prob[sorted_indices]

    data_size = len(y_true)
    group_size = data_size // percentiles

    accuracy = []
    volume = []

    for percentile in range(1, percentiles + 1):
        end_index = min(percentile * group_size, data_size)

        y_top = sorted_y_true[:end_index]
        prob_top = sorted_y_prob[:end_index]

        # Convert probs to predictions using 0.5 threshold
        y_pred = (prob_top >= 0.5).astype(int)

        acc = (y_top == y_pred).mean()
        accuracy.append(acc * 100)  # percent
        volume.append(len(y_top))

    return accuracy, volume

def print_ascii_lift_chart(y_true, y_prob, percentiles=10):
    """Print an ASCII lift chart showing cumulative accuracy by confidence percentile."""
    accuracy, volumes = calculate_cumulative_accuracy(y_true, y_prob, percentiles)
    
    print("\n📊 CUMULATIVE ACCURACY LIFT CHART")
    print("=" * 65)
    print("Top %  | Accuracy | Volume  | Chart")
    print("-------|----------|---------|" + "-" * 35)
    
    # Calculate chart scale
    max_acc = max(accuracy)
    min_acc = min(accuracy)
    chart_width = 30
    
    for i in range(percentiles):
        percentile = (i + 1) * (100 // percentiles)
        acc = accuracy[i]
        vol = volumes[i]
        
        # Create bar chart
        bar_length = int((acc - 50) / (max_acc - 50) * chart_width) if max_acc > 50 else 0
        bar_length = max(0, bar_length)
        bar = "█" * bar_length
        
        # Color code the accuracy
        if acc >= 60:
            acc_str = f"🟢 {acc:5.1f}%"
        elif acc >= 55:
            acc_str = f"🟡 {acc:5.1f}%"
        else:
            acc_str = f"🔴 {acc:5.1f}%"
        
        print(f"{percentile:4d}%  | {acc_str} | {vol:7,} | {bar}")
    
    # Print baseline reference
    baseline_acc = y_true.mean() * 100  # home win rate
    print("-------|----------|---------|" + "-" * 35)
    print(f"Baseline (home wins): {baseline_acc:.1f}%")
    print(f"Overall model accuracy: {accuracy[-1]:.1f}%")
    
    # Calculate lift
    if percentiles >= 3:
        top_10_lift = accuracy[0] - baseline_acc
        top_30_lift = accuracy[2] - baseline_acc if percentiles >= 3 else 0
        
        print(f"\nLift Analysis:")
        print(f"Top 10% lift: {top_10_lift:+.1f} percentage points")
        if percentiles >= 3:
            print(f"Top 30% lift: {top_30_lift:+.1f} percentage points")

def main():
    # Load data and metrics
    y, metrics, data_source, test_predictions = load_data_and_metrics()
    if y is None:
        return 1
    
    # Calculate baselines
    baselines = calculate_baselines(y)
    
    # Model performance
    model_acc = metrics['test_accuracy']
    model_train_acc = metrics['train_accuracy']
    
    # Find best baseline
    best_baseline_name = max(baselines.keys(), key=lambda k: baselines[k])
    best_baseline_acc = baselines[best_baseline_name]
    
    print("📊 DATASET OVERVIEW")
    print("=" * 40)
    print(f"Data source: {data_source}")
    print(f"Total matches: {len(y):,}")
    print(f"Home team wins: {y.sum():,} ({y.mean():.1%})")
    print(f"Away team wins: {len(y) - y.sum():,} ({1 - y.mean():.1%})")
    print()
    
    print("🎯 NAIVE BASELINE ESTIMATORS")
    print("=" * 40)
    for name, acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
        marker = "👑" if name == best_baseline_name else "  "
        formatted_name = name.replace('_', ' ').title()
        print(f"{marker} {formatted_name:20s}: {format_percentage(acc)}")
    print()
    
    print("🤖 MODEL PERFORMANCE")
    print("=" * 40)
    print(f"Test Accuracy:          {format_percentage(model_acc)}")
    print(f"Train Accuracy:         {format_percentage(model_train_acc)}")
    print(f"Log Loss (Test):        {metrics['test_log_loss']:.4f}")
    print(f"Log Loss (Train):       {metrics['train_log_loss']:.4f}")
    
    # Overfitting check
    train_test_gap = abs(model_train_acc - model_acc)
    if train_test_gap > 0.05:
        print(f"⚠️  Train-Test Gap:      {train_test_gap:.1%} (possible overfitting)")
    else:
        print(f"✅ Train-Test Gap:      {train_test_gap:.1%} (good generalization)")
    
    print()
    
    # High confidence performance
    if 'top_10_percent_accuracy' in metrics:
        print("🎯 CONFIDENCE-BASED PERFORMANCE")
        print("=" * 40)
        print(f"Top 10% Confidence:     {metrics['top_10_percent_accuracy']:.1f}%")
        if 'top_30_percent_accuracy' in metrics:
            print(f"Top 30% Confidence:     {metrics['top_30_percent_accuracy']:.1f}%")
        print()
    
    # Generate lift chart using actual test data if available
    if test_predictions is not None:
        print("\n📊 CUMULATIVE ACCURACY LIFT CHART (Actual Test Data)")
        print("=" * 65)
        
        # Extract test data
        y_true_test = np.array(test_predictions['y_true'])
        y_prob_test = np.array(test_predictions['y_prob'])
        
        # Generate lift chart with actual data
        print_ascii_lift_chart(y_true_test, y_prob_test)
        print()
    else:
        # Fall back to demo if no test predictions available
        print("\n📊 CUMULATIVE ACCURACY LIFT CHART (Demo)")
        print("=" * 65)
        print("Note: Using simulated predictions for demonstration purposes")
        print("Run 'make train' to generate real test predictions.")
        print()
        
        # Create demo predictions that show realistic lift pattern
        import sys
        sys.path.append('.')
        from src.utils.demo_lift_chart import generate_realistic_demo_predictions
        
        # Use actual model metrics
        model_accuracy = model_acc  # From metrics (0.564)
        baseline_accuracy = 0.571  # Home win rate
        top_10_accuracy = metrics.get('top_10_percent_accuracy', 61.8) / 100  # Convert to decimal
        
        # Generate realistic demo data
        demo_y_true, demo_y_prob = generate_realistic_demo_predictions(
            n_samples=1000,
            model_accuracy=model_accuracy,
            baseline_accuracy=baseline_accuracy,
            top_10_accuracy=top_10_accuracy,
            seed=42
        )
        
        print_ascii_lift_chart(demo_y_true, demo_y_prob)
        print()
    
    print("⚖️  MODEL vs BASELINES COMPARISON")
    print("=" * 40)
    print(f"Model Test Accuracy:    {format_percentage(model_acc)}")
    print(f"Best Baseline:          {format_percentage(best_baseline_acc)} ({best_baseline_name.replace('_', ' ').title()})")
    
    # Calculate improvement
    improvement = model_acc - best_baseline_acc
    if improvement > 0.02:
        status = "🎉 STRONG PERFORMANCE"
        print(f"Model Advantage:        🟢 +{improvement:.1%} ({improvement*100:.1f} percentage points)")
    elif improvement > 0:
        status = "👍 SLIGHT IMPROVEMENT"  
        print(f"Model Advantage:        🟡 +{improvement:.1%} ({improvement*100:.1f} percentage points)")
    elif improvement == 0:
        status = "🤝 TIED PERFORMANCE"
        print(f"Model Advantage:        ⚪ {improvement:.1%} (tied with baseline)")
    else:
        status = "📉 UNDERPERFORMING"
        print(f"Model Disadvantage:     🔴 {improvement:.1%} ({abs(improvement)*100:.1f} percentage points)")
    
    print(f"Overall Assessment:     {status}")
    print()
    
    # Detailed comparison against all baselines
    print("📈 DETAILED BASELINE COMPARISON")
    print("=" * 40)
    for name, baseline_acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
        diff = model_acc - baseline_acc
        if diff > 0.01:
            status_icon = "✅"
        elif diff > -0.01:
            status_icon = "➖"
        else:
            status_icon = "❌"
        
        formatted_name = name.replace('_', ' ').title()
        print(f"{status_icon} vs {formatted_name:20s}: {diff:+.1%}")
    print()
    
    print("💡 INSIGHTS & RECOMMENDATIONS")
    print("=" * 40)
    
    # Home advantage analysis
    home_advantage = baselines['always_home_wins'] - 0.5
    if home_advantage > 0.1:
        print(f"🏠 Strong home advantage detected: {home_advantage:.1%} above 50/50")
    elif home_advantage > 0.05:
        print(f"🏠 Moderate home advantage: {home_advantage:.1%} above 50/50")
    else:
        print(f"🏠 Minimal home advantage: {home_advantage:.1%} above 50/50")
    
    # Model assessment
    if improvement <= 0:
        print("⚠️  Model struggles to beat simple baselines")
        print("   Consider: feature engineering, different algorithms, or ensemble methods")
        print("   Value: Model provides probability estimates vs binary predictions")
    else:
        print("✅ Model successfully improves upon naive strategies")
    
    # Sports prediction context
    if model_acc > 0.6:
        print("🏆 Accuracy >60% is excellent for sports prediction!")
    elif model_acc > 0.55:
        print("👌 Accuracy >55% is good for sports prediction")
    else:
        print("📊 Sports outcomes are inherently difficult to predict")
    
    # Log loss interpretation  
    if metrics['test_log_loss'] < 0.69:
        print("🎯 Good probability calibration - useful for betting odds")
    
    # Confidence-based insights
    if 'top_10_percent_accuracy' in metrics:
        conf_improvement = metrics['top_10_percent_accuracy']/100 - model_acc
        if conf_improvement > 0.05:
            print(f"🔍 Model shows {conf_improvement:.1%} better accuracy on high-confidence predictions")
            print("   Strategy: Focus on high-confidence predictions for better results")
    
    print()
    print("🏁 Analysis Complete!")
    
    return 0

if __name__ == "__main__":
    exit(main())
EOF

# Run the analysis
# Generate timestamp for report
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="reports/benchmark_report_${TIMESTAMP}.txt"

# Create reports directory if it doesn't exist
mkdir -p reports

echo -e "${CYAN}Generating benchmarking report...${NC}"

# Activate virtual environment and run analysis
if [[ -f "venv/bin/activate" ]]; then
    echo -e "${BLUE}Activating virtual environment...${NC}"
    source venv/bin/activate
fi

# Run analysis and capture output to both terminal and file
python temp_analysis.py | tee "$REPORT_FILE"

# Add metadata to report file
echo "" >> "$REPORT_FILE"
echo "===========================================" >> "$REPORT_FILE"
echo "REPORT METADATA" >> "$REPORT_FILE"
echo "===========================================" >> "$REPORT_FILE"
echo "Generated: $(date)" >> "$REPORT_FILE"
echo "Script: $0" >> "$REPORT_FILE"
echo "Working Directory: $(pwd)" >> "$REPORT_FILE"
echo "User: $(whoami)" >> "$REPORT_FILE"
echo "Python Version: $(python --version 2>&1)" >> "$REPORT_FILE"

# Clean up
rm temp_analysis.py

echo ""
echo -e "${GREEN}📊 Benchmarking report complete!${NC}"
echo -e "${YELLOW}📄 Report saved to: ${REPORT_FILE}${NC}"
echo -e "${BLUE}For model retraining: make train${NC}"
echo -e "${BLUE}For data reprocessing: make process${NC}"