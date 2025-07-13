#!/bin/bash

# Export Model Metrics to CSV
# Creates CSV file with key performance metrics for easy analysis

set -e

# Colors for output
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${BLUE}🏈 AFL Model Metrics Export${NC}"
echo "=" * 40

cd "$PROJECT_ROOT"

# Generate timestamp for CSV
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
CSV_FILE="reports/model_metrics_${TIMESTAMP}.csv"

# Create reports directory if it doesn't exist
mkdir -p reports

# Create CSV export script
cat > temp_csv_export.py << 'EOF'
import pandas as pd
import numpy as np
import json
from datetime import datetime

def main():
    # Load model metrics
    try:
        with open('data/processed/v1/model_metrics.json', 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        print("❌ Model metrics not found. Please run training first.")
        return 1
    
    # Load target data for baseline calculations - ALWAYS use full dataset
    try:
        ydf = pd.read_parquet('data/processed/v1/ydf.parquet')
        data_source = "FULL_DATASET"
        total_matches = len(ydf)
        print(f"✅ Using FULL DATASET: {total_matches:,} matches")
    except Exception as e:
        print(f"❌ Could not load full dataset: {e}")
        ydf = pd.read_csv('data/processed/v1/ydf_sample.csv')
        data_source = "sample_data_LIMITED"
        total_matches = len(ydf)
        print(f"⚠️  Using LIMITED sample: {total_matches} matches")
    
    # Calculate home team win rate
    home_team_won = ydf['home_team_won']
    if hasattr(home_team_won, 'dtype') and str(home_team_won.dtype) == 'boolean':
        y = home_team_won.fillna(False).astype(int)
    else:
        y = home_team_won.astype(int)
    
    home_win_rate = y.mean()
    
    # Calculate baselines
    always_home_baseline = home_win_rate
    always_away_baseline = 1 - home_win_rate
    random_baseline = 0.5
    majority_class_baseline = max(home_win_rate, 1 - home_win_rate)
    
    # Model performance
    model_test_acc = metrics['test_accuracy']
    model_train_acc = metrics['train_accuracy']
    
    # Create metrics dictionary
    metrics_data = {
        'timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        'data_source': [data_source],
        'total_matches': [total_matches],
        'home_win_rate': [home_win_rate],
        
        # Model Performance
        'model_test_accuracy': [model_test_acc],
        'model_train_accuracy': [model_train_acc],
        'model_test_log_loss': [metrics['test_log_loss']],
        'model_train_log_loss': [metrics['train_log_loss']],
        'top_10_percent_accuracy': [metrics.get('top_10_percent_accuracy', None)],
        'top_30_percent_accuracy': [metrics.get('top_30_percent_accuracy', None)],
        
        # Baseline Comparisons
        'always_home_baseline': [always_home_baseline],
        'always_away_baseline': [always_away_baseline],
        'random_baseline': [random_baseline],
        'majority_class_baseline': [majority_class_baseline],
        
        # Performance vs Baselines
        'vs_always_home': [model_test_acc - always_home_baseline],
        'vs_always_away': [model_test_acc - always_away_baseline],
        'vs_random': [model_test_acc - random_baseline],
        'vs_majority_class': [model_test_acc - majority_class_baseline],
        
        # Model Assessment
        'train_test_gap': [abs(model_train_acc - model_test_acc)],
        'beats_best_baseline': [model_test_acc > majority_class_baseline],
        'home_advantage': [home_win_rate - 0.5],
        
        # Confidence Performance
        'confidence_improvement_10pct': [
            (metrics.get('top_10_percent_accuracy', 0)/100 - model_test_acc) 
            if metrics.get('top_10_percent_accuracy') else None
        ],
        'confidence_improvement_30pct': [
            (metrics.get('top_30_percent_accuracy', 0)/100 - model_test_acc) 
            if metrics.get('top_30_percent_accuracy') else None
        ],
        
        # Quality Indicators
        'good_generalization': [abs(model_train_acc - model_test_acc) < 0.05],
        'good_calibration': [metrics['test_log_loss'] < 0.7],
        'sports_prediction_quality': [
            'excellent' if model_test_acc > 0.6 
            else 'good' if model_test_acc > 0.55 
            else 'fair'
        ]
    }
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(metrics_data)
    
    return df

if __name__ == "__main__":
    df = main()
    if df is not None:
        print("📊 Model Metrics Summary:")
        print(f"   Model Test Accuracy: {df['model_test_accuracy'].iloc[0]:.1%}")
        print(f"   Best Baseline: {df['majority_class_baseline'].iloc[0]:.1%}")
        print(f"   Performance Gap: {df['vs_majority_class'].iloc[0]:+.1%}")
        print(f"   Data Source: {df['data_source'].iloc[0]}")
        print(f"   Total Matches: {df['total_matches'].iloc[0]:,}")
        
        # Output DataFrame for CSV export
        print("\n" + df.to_csv(index=False))
EOF

echo -e "${BLUE}Generating CSV export...${NC}"

# Activate virtual environment
if [[ -f "venv/bin/activate" ]]; then
    echo -e "${BLUE}Activating virtual environment...${NC}"
    source venv/bin/activate
fi

# Run the export and capture CSV output
python temp_csv_export.py > temp_output.txt

# Extract the CSV content (everything after the last empty line)
tail -n +$(grep -n "^$" temp_output.txt | tail -1 | cut -d: -f1) temp_output.txt | tail -n +2 > "$CSV_FILE"

# Show the summary (everything before the CSV)
head -n $(grep -n "^$" temp_output.txt | tail -1 | cut -d: -f1) temp_output.txt

# Clean up
rm temp_csv_export.py temp_output.txt

echo ""
echo -e "${GREEN}📊 CSV export complete!${NC}"
echo -e "${YELLOW}📄 Metrics saved to: ${CSV_FILE}${NC}"

# Show first few lines of CSV
echo -e "${BLUE}CSV Preview:${NC}"
head -3 "$CSV_FILE" | column -t -s ','