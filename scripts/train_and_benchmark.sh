#!/bin/bash

# AFL Model Training and Benchmarking Script
# This script trains the model and compares it against naive baseline estimators

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo -e "${BLUE}===========================================${NC}"
echo -e "${BLUE}AFL Model Training and Benchmarking${NC}"
echo -e "${BLUE}===========================================${NC}"
echo ""

# Check if we're in the right directory
if [[ ! -f "$PROJECT_ROOT/config/settings.py" ]]; then
    echo -e "${RED}Error: Not in AFL project root directory${NC}"
    echo "Please run this script from the AFL-Data-Analysis directory"
    exit 1
fi

cd "$PROJECT_ROOT"

# Check if virtual environment exists
if [[ ! -d "venv" ]]; then
    echo -e "${YELLOW}Virtual environment not found. Creating one...${NC}"
    python3 -m venv venv
fi

# Activate virtual environment
echo -e "${BLUE}Activating virtual environment...${NC}"
source venv/bin/activate

# Install dependencies if needed
if [[ ! -f "venv/.deps_installed" ]]; then
    echo -e "${BLUE}Installing dependencies...${NC}"
    pip install -r requirements.txt
    touch venv/.deps_installed
fi

# Check if processed data exists
if [[ ! -f "data/processed/v1/ydf.parquet" ]]; then
    echo -e "${YELLOW}Processed data not found. Running data processing...${NC}"
    make process
fi

echo -e "${BLUE}Starting model training and evaluation...${NC}"
echo ""

# Create a Python script to run training and benchmarking
cat > temp_benchmark.py << 'EOF'
import sys
import pandas as pd
import numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from pipelines.training_pipeline import TrainingPipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
import json
import time

def calculate_naive_baselines(y_test, y_train=None):
    """Calculate various naive baseline accuracies."""
    baselines = {}
    
    # Always predict home team wins (most common class)
    home_win_rate = y_test.mean()
    baselines['always_home_wins'] = home_win_rate
    
    # Always predict away team wins
    baselines['always_away_wins'] = 1 - home_win_rate
    
    # Random prediction (50/50)
    baselines['random_50_50'] = 0.5
    
    # Use training set distribution if available
    if y_train is not None:
        train_home_rate = y_train.mean()
        baselines['train_distribution'] = train_home_rate
    
    return baselines

def main():
    print("🏈 AFL Model Training and Benchmarking")
    print("=" * 50)
    
    # Load data
    print("📊 Loading processed data...")
    try:
        # Try to load parquet first
        ydf = pd.read_parquet('data/processed/v1/ydf.parquet')
        xdf = pd.read_parquet('data/processed/v1/xdf.parquet')
        
        # Ensure matching indices
        common_idx = ydf.index.intersection(xdf.index)
        ydf = ydf.loc[common_idx]
        xdf = xdf.loc[common_idx]
        
        print(f"   Loaded {len(ydf)} matches with {xdf.shape[1]} features")
    except ImportError:
        print("   Parquet engine not available, loading CSV samples...")
        ydf = pd.read_csv('data/processed/v1/ydf_sample.csv', index_col=0)
        xdf = pd.read_csv('data/processed/v1/xdf_sample.csv', index_col=0)
        
        # Ensure matching indices
        common_idx = ydf.index.intersection(xdf.index)
        ydf = ydf.loc[common_idx]
        xdf = xdf.loc[common_idx]
        
        print(f"   Loaded {len(ydf)} sample matches with {xdf.shape[1]} features")
    
    # Extract target variable (handle boolean conversion carefully)
    home_team_won = ydf['home_team_won']
    if home_team_won.dtype == 'boolean':  # pandas boolean type
        y = home_team_won.fillna(False).astype(int).values
    else:
        y = home_team_won.astype(int).values
    
    # Data overview
    print(f"📈 Dataset Overview:")
    print(f"   Total matches: {len(y)}")
    print(f"   Home team wins: {y.sum()} ({y.mean():.1%})")
    print(f"   Away team wins: {len(y) - y.sum()} ({(1-y.mean()):.1%})")
    print()
    
    # Split data (same as training pipeline)
    from config.settings import Settings
    settings = Settings()
    
    X_train, X_test, y_train, y_test = train_test_split(
        xdf.values, y, 
        test_size=settings.TEST_SIZE, 
        stratify=y, 
        random_state=settings.RANDOM_STATE
    )
    
    print(f"🔄 Train-Test Split ({settings.TEST_SIZE:.0%} test):")
    print(f"   Training set: {len(y_train)} matches")
    print(f"   Test set: {len(y_test)} matches")
    print(f"   Train home win rate: {y_train.mean():.1%}")
    print(f"   Test home win rate: {y_test.mean():.1%}")
    print()
    
    # Calculate naive baselines
    print("🎯 Naive Baseline Estimators:")
    baselines = calculate_naive_baselines(y_test, y_train)
    
    best_baseline_name = max(baselines.keys(), key=lambda k: baselines[k])
    best_baseline_acc = baselines[best_baseline_name]
    
    for name, acc in baselines.items():
        marker = "👑" if name == best_baseline_name else "  "
        print(f"   {marker} {name.replace('_', ' ').title()}: {acc:.1%}")
    print()
    
    # Train model
    print("🤖 Training ML Model...")
    start_time = time.time()
    
    try:
        # Initialize and run training pipeline
        pipeline = TrainingPipeline()
        
        # Load the already processed features
        print("   Loading feature matrix...")
        
        # Train model using the pipeline
        model, metrics = pipeline.train_model(
            pd.DataFrame(X_train), y_train
        )
        
        training_time = time.time() - start_time
        print(f"   Training completed in {training_time:.2f} seconds")
        print()
        
        # Model performance
        print("📊 Model Performance:")
        print(f"   Test Accuracy: {metrics['test_accuracy']:.1%}")
        print(f"   Train Accuracy: {metrics['train_accuracy']:.1%}")
        print(f"   Test Log Loss: {metrics['test_log_loss']:.4f}")
        print(f"   Train Log Loss: {metrics['train_log_loss']:.4f}")
        print(f"   Top 10% Confidence Accuracy: {metrics['top_10_percent_accuracy']:.1f}%")
        if metrics.get('top_30_percent_accuracy'):
            print(f"   Top 30% Confidence Accuracy: {metrics['top_30_percent_accuracy']:.1f}%")
        print()
        
        # Comparison with baselines
        print("⚖️  Model vs Baselines:")
        model_acc = metrics['test_accuracy']
        
        print(f"   Model Accuracy: {model_acc:.1%}")
        print(f"   Best Baseline ({best_baseline_name.replace('_', ' ').title()}): {best_baseline_acc:.1%}")
        
        improvement = model_acc - best_baseline_acc
        if improvement > 0:
            print(f"   ✅ Model beats baseline by {improvement:.1%} ({improvement*100:.1f} percentage points)")
        else:
            print(f"   ❌ Model underperforms baseline by {abs(improvement):.1%} ({abs(improvement)*100:.1f} percentage points)")
        
        # Performance vs all baselines
        print()
        print("   Detailed Comparison:")
        for name, baseline_acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
            diff = model_acc - baseline_acc
            status = "✅" if diff > 0 else "❌" if diff < 0 else "="
            print(f"     {status} vs {name.replace('_', ' ').title()}: {diff:+.1%}")
        
        print()
        
        # Summary and recommendations
        print("💡 Summary & Recommendations:")
        if improvement > 0.02:  # More than 2% improvement
            print("   🎉 Strong model performance! Significantly outperforms naive baselines.")
        elif improvement > 0:
            print("   👍 Model shows improvement over baselines, but margin is small.")
        else:
            print("   ⚠️  Model underperforms simple baselines. Consider:")
            print("     - Feature engineering improvements")
            print("     - Different model architectures") 
            print("     - Addressing class imbalance")
            print("     - Using probability calibration for betting applications")
        
        if metrics['test_accuracy'] > 0.6:
            print("   🏆 Accuracy above 60% is strong for sports prediction!")
        
        if abs(metrics['test_accuracy'] - metrics['train_accuracy']) > 0.05:
            print("   📈 Large train-test gap suggests possible overfitting")
        
        # Log loss interpretation
        if metrics['test_log_loss'] < 0.7:
            print("   🎯 Good probability calibration (low log loss)")
        
        print()
        print("🏁 Benchmarking Complete!")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        print("   Falling back to metrics from saved model...")
        
        # Try to load saved metrics
        try:
            with open('data/processed/v1/model_metrics.json', 'r') as f:
                metrics = json.load(f)
            
            print("📊 Saved Model Performance:")
            print(f"   Test Accuracy: {metrics['test_accuracy']:.1%}")
            print(f"   Train Accuracy: {metrics['train_accuracy']:.1%}")
            print(f"   Best Baseline: {best_baseline_acc:.1%}")
            
            improvement = metrics['test_accuracy'] - best_baseline_acc
            if improvement > 0:
                print(f"   ✅ Model beats baseline by {improvement:.1%}")
            else:
                print(f"   ❌ Model underperforms baseline by {abs(improvement):.1%}")
                
        except Exception as e2:
            print(f"❌ Could not load saved metrics: {e2}")
            return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
EOF

# Generate timestamp for report
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
TRAINING_REPORT="reports/training_benchmark_${TIMESTAMP}.txt"

# Create reports directory if it doesn't exist
mkdir -p reports

# Run the benchmarking script
echo -e "${BLUE}Running training and benchmarking...${NC}"
python temp_benchmark.py | tee "$TRAINING_REPORT"

# Add metadata to training report
echo "" >> "$TRAINING_REPORT"
echo "===========================================" >> "$TRAINING_REPORT"
echo "TRAINING REPORT METADATA" >> "$TRAINING_REPORT"
echo "===========================================" >> "$TRAINING_REPORT"
echo "Generated: $(date)" >> "$TRAINING_REPORT"
echo "Script: $0" >> "$TRAINING_REPORT"
echo "Working Directory: $(pwd)" >> "$TRAINING_REPORT"
echo "Model Config: config/settings.py" >> "$TRAINING_REPORT"
echo "Data Version: $(ls -la data/processed/ | grep '^d' | awk '{print $9}' | grep -v '^\.$' | tail -1)" >> "$TRAINING_REPORT"

# Clean up
rm temp_benchmark.py

echo ""
echo -e "${GREEN}Training and benchmarking complete!${NC}"
echo -e "${YELLOW}📄 Training report saved to: ${TRAINING_REPORT}${NC}"
echo -e "${BLUE}📊 Model metrics saved to: data/processed/v1/model_metrics.json${NC}"

# Deactivate virtual environment
deactivate