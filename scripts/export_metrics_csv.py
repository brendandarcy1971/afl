#!/usr/bin/env python3
"""
Export Model Metrics to CSV
Creates CSV file with key performance metrics for easy analysis
"""

import pandas as pd
import numpy as np
import json
import argparse
from datetime import datetime
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import Settings

def export_metrics_to_csv(output_path=None, version='latest'):
    """Export model metrics to CSV format."""
    
    settings = Settings()
    
    # Determine data directory
    if version == 'latest':
        data_dir = settings.PROCESSED_DATA_DIR / 'latest'
    else:
        data_dir = settings.PROCESSED_VERSION_DIR
    
    # Load model metrics
    try:
        metrics_path = data_dir / "model_metrics.json"
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        print(f"❌ Model metrics not found at {metrics_path}. Please run training first.")
        return None
    
    # Load target data for baseline calculations
    try:
        ydf = pd.read_parquet(data_dir / "ydf.parquet")
        data_source = "FULL_DATASET"
        total_matches = len(ydf)
        print(f"✅ Using FULL DATASET: {total_matches:,} matches")
    except Exception as e:
        print(f"❌ Could not load full dataset: {e}")
        return None
    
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
    
    # Create DataFrame
    df = pd.DataFrame(metrics_data)
    
    # Determine output path
    if output_path is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = settings.BASE_DIR / 'reports' / f'model_metrics_{timestamp}.csv'
    
    # Ensure reports directory exists
    output_path.parent.mkdir(exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    return df, output_path

def main():
    """Main entry point for CSV export."""
    parser = argparse.ArgumentParser(description='Export model metrics to CSV')
    parser.add_argument('--output', '-o', help='Output CSV file path')
    parser.add_argument('--version', '-v', default='latest', help='Data version to use (default: latest)')
    
    args = parser.parse_args()
    
    print("🏈 AFL Model Metrics Export")
    print("=" * 40)
    
    result = export_metrics_to_csv(args.output, args.version)
    
    if result is None:
        return 1
    
    df, output_path = result
    
    print("\n📊 Model Metrics Summary:")
    print(f"   Model Test Accuracy: {df['model_test_accuracy'].iloc[0]:.1%}")
    print(f"   Best Baseline: {df['majority_class_baseline'].iloc[0]:.1%}")
    print(f"   Performance Gap: {df['vs_majority_class'].iloc[0]:+.1%}")
    print(f"   Data Source: {df['data_source'].iloc[0]}")
    print(f"   Total Matches: {df['total_matches'].iloc[0]:,}")
    
    print(f"\n✅ CSV export complete!")
    print(f"📄 Metrics saved to: {output_path}")
    
    # Show first few lines
    print("\nCSV Preview:")
    print(df.head().to_string())
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
