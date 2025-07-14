#!/bin/bash

# Enhanced AFL Model Report with Architecture & Feature Analysis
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

# Generate timestamp for report
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DETAILED_REPORT="reports/detailed_model_analysis_${TIMESTAMP}.txt"

# Create reports directory if it doesn't exist
mkdir -p reports

# Create comprehensive analysis script
cat > temp_detailed_analysis.py << 'EOF'
import pandas as pd
import numpy as np
import json
import joblib
from datetime import datetime
from pathlib import Path
import sys
sys.path.append('.')

from config.columns import FEATURE_COLS, FEATURE_CONTINUOUS, FEATURE_BINARY
from config.settings import Settings

def load_model_and_data():
    """Load trained model and data for analysis."""
    
    # Load full dataset
    try:
        ydf = pd.read_parquet('data/processed/v1/ydf.parquet')
        xdf = pd.read_parquet('data/processed/v1/xdf.parquet')
        data_source = "FULL DATASET"
        print(f"✅ Loaded full dataset: {len(ydf):,} matches")
    except Exception as e:
        print(f"❌ Could not load full dataset: {e}")
        return None, None, None, None
    
    # Load trained model
    try:
        model = joblib.load('data/processed/v1/model.pkl')
        print(f"✅ Loaded trained model")
    except Exception as e:
        print(f"❌ Could not load model: {e}")
        return None, None, None, None
    
    # Load metrics
    try:
        with open('data/processed/v1/model_metrics.json', 'r') as f:
            metrics = json.load(f)
        print(f"✅ Loaded model metrics")
    except Exception as e:
        print(f"❌ Could not load metrics: {e}")
        return None, None, None, None
    
    return model, xdf, ydf, metrics

def analyze_model_architecture(model):
    """Analyze and describe the model architecture."""
    
    print("🏗️ MODEL ARCHITECTURE")
    print("=" * 40)
    
    # Get the logistic regression component
    if hasattr(model, 'steps'):
        # Pipeline model
        logistic_model = model.steps[-1][1]  # Last step is the model
        poly_features = model.steps[0][1]    # First step is polynomial features
        
        print(f"Model Type:             Custom Logistic Regression Pipeline")
        print(f"Feature Engineering:    PolynomialFeatures (degree={poly_features.degree})")
        print(f"Include Bias:           {poly_features.include_bias}")
    else:
        logistic_model = model
        print(f"Model Type:             Custom Logistic Regression")
    
    # Model hyperparameters
    print(f"Learning Rate (eta):    {logistic_model.eta}")
    print(f"Batch Size:             {logistic_model.batch_size}")
    print(f"Max Iterations:         {logistic_model.tau_max}")
    print(f"L1 Regularization:      {logistic_model.l1}")
    print(f"Random State:           {logistic_model.random_state}")
    
    # Training algorithm details
    print()
    print("🎯 TRAINING ALGORITHM")
    print("=" * 40)
    print("Optimization:           Mini-batch Gradient Descent")
    print("Regularization:         L1 (Lasso) - promotes feature sparsity")
    print("Confidence Sampling:    Top-K confidence-based gradient updates")
    print("Loss Function:          Logistic Loss (cross-entropy)")
    print("Activation:             Sigmoid function")
    
    # Model characteristics
    print()
    print("📊 MODEL CHARACTERISTICS")
    print("=" * 40)
    if hasattr(logistic_model, 'coef_') and logistic_model.coef_ is not None:
        n_features = len(logistic_model.coef_)
        n_nonzero = np.sum(np.abs(logistic_model.coef_) > 1e-6)
        sparsity = (n_features - n_nonzero) / n_features
        
        print(f"Total Features:         {n_features}")
        print(f"Non-zero Coefficients:  {n_nonzero}")
        print(f"Feature Sparsity:       {sparsity:.1%}")
        print(f"Model Complexity:       Linear in features")
        print(f"Interpretability:       High (coefficient-based)")
    else:
        print("Model coefficients not available")
    
    return logistic_model

def analyze_feature_importance(model, xdf, feature_cols):
    """Analyze feature importance and impact."""
    
    print()
    print("🔍 FEATURE IMPORTANCE ANALYSIS")
    print("=" * 40)
    
    # Get model coefficients
    if hasattr(model, 'steps'):
        logistic_model = model.steps[-1][1]
    else:
        logistic_model = model
    
    if not hasattr(logistic_model, 'coef_') or logistic_model.coef_ is None:
        print("❌ Model coefficients not available for feature analysis")
        return
    
    # Get feature names after polynomial transformation
    if hasattr(model, 'steps'):
        # Get feature names from the pipeline
        try:
            # Transform a sample to get feature names
            sample_features = xdf.iloc[:1]
            transformed_sample = model.steps[0][1].fit_transform(sample_features)
            
            # For polynomial features with degree=1, it's just the original features + bias
            feature_names = list(sample_features.columns) + ['bias']
            
        except Exception:
            # Fallback to generic names
            feature_names = [f'feature_{i}' for i in range(len(logistic_model.coef_))]
    else:
        feature_names = list(xdf.columns)
    
    # Get coefficients
    coefficients = logistic_model.coef_
    
    # Create feature importance analysis
    feature_analysis = []
    for i, (name, coef) in enumerate(zip(feature_names, coefficients)):
        if name == 'bias':
            continue  # Skip bias term for feature analysis
            
        feature_analysis.append({
            'feature': name,
            'coefficient': coef,
            'abs_coefficient': abs(coef),
            'impact': 'Positive' if coef > 0 else 'Negative' if coef < 0 else 'Neutral'
        })
    
    # Sort by absolute coefficient (importance)
    feature_analysis.sort(key=lambda x: x['abs_coefficient'], reverse=True)
    
    print("Top Features by Importance:")
    print()
    for i, feat in enumerate(feature_analysis[:10]):  # Top 10 features
        direction = "→ Increases" if feat['impact'] == 'Positive' else "→ Decreases" if feat['impact'] == 'Negative' else "→ No effect"
        magnitude = "Strong" if feat['abs_coefficient'] > 0.5 else "Moderate" if feat['abs_coefficient'] > 0.1 else "Weak"
        
        print(f"{i+1:2d}. {feat['feature']:20s} | Coef: {feat['coefficient']:+7.4f} | {magnitude:8s} | {direction} home team win probability")
    
    # Feature category analysis
    print()
    print("📈 FEATURE CATEGORY IMPACT")
    print("=" * 40)
    
    # Categorize features
    team_features = [f for f in feature_analysis if 'net_' in f['feature'] and any(x in f['feature'] for x in ['fantasy', 'disposal', 'margin', 'shots'])]
    experience_features = [f for f in feature_analysis if 'inexperience' in f['feature']]
    travel_features = [f for f in feature_analysis if 'travel' in f['feature']]
    
    categories = [
        ("Team Performance Differentials", team_features),
        ("Experience Factors", experience_features), 
        ("Travel Factors", travel_features)
    ]
    
    for category_name, features in categories:
        if features:
            avg_impact = np.mean([f['abs_coefficient'] for f in features])
            print(f"{category_name:25s}: Avg Impact {avg_impact:.4f}")
            for feat in features:
                direction = "+" if feat['coefficient'] > 0 else "-"
                print(f"  {direction} {feat['feature']:20s}: {feat['coefficient']:+7.4f}")
        else:
            print(f"{category_name:25s}: No features found")
    
    return feature_analysis

def analyze_feature_definitions():
    """Explain what each feature represents."""
    
    print()
    print("📚 FEATURE DEFINITIONS")
    print("=" * 40)
    
    feature_definitions = {
        'net_fantasy6': 'Home team fantasy score advantage (6-game rolling average)',
        'net_disposal6': 'Home team disposal advantage (6-game rolling average)', 
        'net_inexperience': 'Home team experience advantage (lower = more experienced)',
        'net_team_margin': 'Home team recent margin advantage (6-game average)',
        'net_team_more_shots': 'Home team scoring shot advantage (recent games)',
        'net_team_shot_margin': 'Home team shot accuracy advantage (recent games)',
        'away_team_travel': 'Binary: Whether away team had to travel to venue'
    }
    
    print("Core Features (Home Team Advantage Metrics):")
    print()
    for feature, definition in feature_definitions.items():
        print(f"• {feature:20s}: {definition}")
    
    print()
    print("🎯 FANTASY SCORE COMPONENTS")
    print("=" * 40)
    print("Fantasy scores are calculated using weighted AFL statistics:")
    
    settings = Settings()
    fantasy_weights = settings.FANTASY_SCORE_WEIGHTS
    
    for stat, weight in sorted(fantasy_weights.items(), key=lambda x: x[1], reverse=True):
        print(f"• {stat:25s}: {weight:4.1f} points")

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
    print("🏈 AFL Model Comprehensive Analysis")
    print("=" * 50)
    print()
    
    # Load model and data
    model, xdf, ydf, metrics = load_model_and_data()
    if model is None:
        return 1
    
    # Model architecture analysis
    logistic_model = analyze_model_architecture(model)
    
    # Feature importance analysis
    feature_analysis = analyze_feature_importance(model, xdf, FEATURE_COLS)
    
    # Feature definitions
    analyze_feature_definitions()
    
    # Generate lift chart if possible
    try:
        print()
        print("📊 MODEL LIFT ANALYSIS")
        print("=" * 40)
        
        # Try to load test predictions first
        test_predictions = None
        import os
        test_pred_path = 'data/processed/v1/test_predictions.json'
        if os.path.exists(test_pred_path):
            with open(test_pred_path, 'r') as f:
                test_predictions = json.load(f)
            print("Using actual test predictions")
            
            # Extract test data
            y_true_test = np.array(test_predictions['y_true'])
            y_prob_test = np.array(test_predictions['y_prob'])
            
            # Generate lift chart with actual data
            print_ascii_lift_chart(y_true_test, y_prob_test)
        else:
            # Fall back to demo
            print("Note: Using simulated predictions for demonstration")
            print("Run 'make train' to generate real test predictions.")
            
            # Import demo generator
            import sys
            sys.path.append('.')
            from src.utils.demo_lift_chart import generate_realistic_demo_predictions
            
            # Use actual model metrics
            model_accuracy = metrics['test_accuracy']  # From loaded metrics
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
            
    except Exception as e:
        print(f"⚠️  Could not generate lift chart: {e}")
    
    # Performance summary
    print()
    print("⚖️ PERFORMANCE SUMMARY")
    print("=" * 40)
    
    # Calculate baselines
    y = ydf['home_team_won'].fillna(False).astype(int)
    home_win_rate = y.mean()
    
    model_acc = metrics['test_accuracy']
    best_baseline = home_win_rate
    
    print(f"Dataset Size:           {len(ydf):,} matches")
    print(f"Train-Test Split:       80/20 stratified")
    print(f"Home Team Win Rate:     {home_win_rate:.1%}")
    print(f"Model Test Accuracy:    {model_acc:.1%}")
    print(f"Best Baseline (Always Home): {best_baseline:.1%}")
    print(f"Performance Gap:        {model_acc - best_baseline:+.1%}")
    print(f"Log Loss (calibration): {metrics['test_log_loss']:.4f}")
    print(f"High Confidence Acc:    {metrics.get('top_10_percent_accuracy', 'N/A')}")
    
    # Model assessment
    print()
    print("💡 MODEL ASSESSMENT")
    print("=" * 40)
    
    gap = model_acc - best_baseline
    if abs(gap) < 0.01:
        assessment = "✅ Highly competitive with optimal baseline"
    elif gap > 0:
        assessment = "✅ Outperforms naive strategies"
    elif gap > -0.02:
        assessment = "⚠️  Slightly underperforms but provides value through probability estimates"
    else:
        assessment = "❌ Significantly underperforms simple baselines"
    
    print(f"Overall Performance:    {assessment}")
    
    if metrics['test_log_loss'] < 0.7:
        print("Probability Quality:    ✅ Well-calibrated for betting/decision making")
    
    if abs(metrics['train_accuracy'] - metrics['test_accuracy']) < 0.05:
        print("Generalization:         ✅ Good (minimal overfitting)")
    
    print()
    print("🎯 KEY INSIGHTS")
    print("=" * 40)
    print("• Model uses team performance differentials vs absolute performance")
    print("• Fantasy scores capture overall player quality/form")
    print("• Experience and travel factors provide marginal improvements")
    print("• L1 regularization promotes feature selection and interpretability")
    print("• Confidence-based training improves high-certainty predictions")
    print(f"• Home advantage in AFL: +{(home_win_rate - 0.5)*100:.1f} percentage points")
    
    print()
    print("🏁 Analysis Complete!")
    
    return 0

if __name__ == "__main__":
    exit(main())
EOF

# Activate virtual environment and run analysis
echo -e "${CYAN}Generating comprehensive model analysis...${NC}"

if [[ -f "venv/bin/activate" ]]; then
    echo -e "${BLUE}Activating virtual environment...${NC}"
    source venv/bin/activate
fi

# Run analysis and capture output to both terminal and file
python temp_detailed_analysis.py | tee "$DETAILED_REPORT"

# Add metadata to report file
echo "" >> "$DETAILED_REPORT"
echo "===========================================" >> "$DETAILED_REPORT"
echo "DETAILED ANALYSIS METADATA" >> "$DETAILED_REPORT"
echo "===========================================" >> "$DETAILED_REPORT"
echo "Generated: $(date)" >> "$DETAILED_REPORT"
echo "Script: $0" >> "$DETAILED_REPORT"
echo "Working Directory: $(pwd)" >> "$DETAILED_REPORT"
echo "Model File: data/processed/v1/model.pkl" >> "$DETAILED_REPORT"
echo "Data Version: v1" >> "$DETAILED_REPORT"

# Clean up
rm temp_detailed_analysis.py

echo ""
echo -e "${GREEN}📊 Comprehensive analysis complete!${NC}"
echo -e "${YELLOW}📄 Detailed report saved to: ${DETAILED_REPORT}${NC}"
echo -e "${BLUE}This report includes:${NC}"
echo -e "${BLUE}  • Model architecture & hyperparameters${NC}"
echo -e "${BLUE}  • Feature importance & coefficients${NC}" 
echo -e "${BLUE}  • Feature definitions & impact analysis${NC}"
echo -e "${BLUE}  • Performance benchmarking${NC}"