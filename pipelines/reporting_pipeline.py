"""
Reporting pipeline for generating comprehensive model and data analysis reports.

This pipeline generates various reports including:
- Model architecture analysis
- Feature importance reports
- Performance metrics
- Data distribution analysis
- Benchmarking summaries
"""

import pandas as pd
import numpy as np
import json
import joblib
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

from config.columns import FEATURE_COLS, FEATURE_CONTINUOUS, FEATURE_BINARY
from config.settings import Settings
from src.utils.training_chart import generate_ascii_training_chart


class ReportingPipeline:
    """Generates comprehensive reports for the AFL prediction model."""
    
    def __init__(self):
        """Initialize the reporting pipeline."""
        self.settings = Settings()
        self.reports_dir = self.settings.BASE_DIR / 'reports'
        self.reports_dir.mkdir(exist_ok=True)
        
        # Report paths
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.detailed_report_path = self.reports_dir / f'detailed_model_report_{self.timestamp}.txt'
        self.benchmark_report_path = self.reports_dir / f'benchmark_report_{self.timestamp}.txt'
        self.csv_report_path = self.reports_dir / 'model_metrics.csv'
        
        # Data and model holders
        self.model = None
        self.xdf = None
        self.ydf = None
        self.metrics = None
        
    def run(self, report_types: Optional[list] = None) -> Dict[str, Any]:
        """
        Run the reporting pipeline.
        
        Args:
            report_types: List of report types to generate. 
                         Options: ['detailed', 'benchmark', 'csv', 'all']
                         Default is ['all']
        
        Returns:
            Dictionary with report paths and status
        """
        if report_types is None:
            report_types = ['all']
            
        if 'all' in report_types:
            report_types = ['detailed', 'benchmark', 'csv']
            
        print("=" * 60)
        print("AFL DATA ANALYSIS - REPORTING PIPELINE")
        print("=" * 60)
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Load data and model
        if not self._load_model_and_data():
            return {'status': 'failed', 'error': 'Could not load model or data'}
            
        results = {}
        
        # Generate requested reports
        if 'detailed' in report_types:
            results['detailed'] = self._generate_detailed_report()
            
        if 'benchmark' in report_types:
            results['benchmark'] = self._generate_benchmark_report()
            
        if 'csv' in report_types:
            results['csv'] = self._export_metrics_csv()
            
        print("\n✅ Reporting pipeline completed successfully")
        print(f"📁 Reports saved to: {self.reports_dir}")
        
        return {
            'status': 'success',
            'reports': results,
            'reports_dir': str(self.reports_dir)
        }
        
    def _load_model_and_data(self) -> bool:
        """Load trained model and data for analysis."""
        print("Loading model and data...")
        
        # Load full dataset
        try:
            self.ydf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / 'ydf.parquet')
            self.xdf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / 'xdf.parquet')
            print(f"✓ Loaded full dataset: {len(self.ydf):,} matches")
        except Exception as e:
            print(f"✗ Could not load full dataset: {e}")
            return False
        
        # Load trained model
        try:
            self.model = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'model.pkl')
            print(f"✓ Loaded trained model")
        except Exception as e:
            print(f"✗ Could not load model: {e}")
            return False
        
        # Load metrics
        try:
            with open(self.settings.PROCESSED_VERSION_DIR / 'model_metrics.json', 'r') as f:
                self.metrics = json.load(f)
            print(f"✓ Loaded model metrics")
        except Exception as e:
            print(f"✗ Could not load metrics: {e}")
            return False
            
        return True
        
    def _generate_detailed_report(self) -> str:
        """Generate comprehensive model analysis report."""
        print("\nGenerating detailed model report...")
        
        try:
            with open(self.detailed_report_path, 'w') as f:
                # Header
                # f.write("=" * 80 + "\n")
                # f.write("AFL DATA ANALYSIS - COMPREHENSIVE MODEL REPORT\n")
                # f.write("=" * 80 + "\n")
                # f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                # Model Architecture
                try:
                    self._write_model_architecture(f)
                except Exception as e:
                    f.write(f"Error writing model architecture: {e}\n\n")
                
                # Training Convergence
                try:
                    self._write_training_convergence(f)
                except Exception as e:
                    f.write(f"Error writing training convergence: {e}\n\n")
                
                # Feature Analysis
                try:
                    self._write_feature_analysis(f)
                except Exception as e:
                    f.write(f"Error writing feature analysis: {e}\n\n")
                
                # Performance Metrics
                try:
                    self._write_performance_metrics(f)
                except Exception as e:
                    f.write(f"Error writing performance metrics: {e}\n\n")
                
                # Data Coverage
                try:
                    self._write_data_coverage(f)
                except Exception as e:
                    f.write(f"Error writing data coverage: {e}\n\n")
                
                # Feature Importance
                try:
                    self._write_feature_importance(f)
                except Exception as e:
                    f.write(f"Error writing feature importance: {e}\n\n")
                
                # Cross-Validation Results
                try:
                    self._write_cv_results(f)
                except Exception as e:
                    f.write(f"Error writing cross-validation results: {e}\n\n")
                
                # Calibration Analysis
                try:
                    self._write_calibration_analysis(f)
                except Exception as e:
                    f.write(f"Error writing calibration analysis: {e}\n\n")
                
                # Benchmark Summary
                try:
                    self._write_benchmark_summary(f)
                except Exception as e:
                    f.write(f"Error writing benchmark summary: {e}\n\n")
                
                # Hyperparameter Tuning Results
                try:
                    self._write_hyperparameter_tuning_results(f)
                except Exception as e:
                    f.write(f"Error writing hyperparameter tuning results: {e}\n\n")
                    
            print(f"✓ Detailed report saved to: {self.detailed_report_path}")
            return str(self.detailed_report_path)
            
        except Exception as e:
            print(f"✗ Error generating detailed report: {e}")
            raise
        
    def _write_model_architecture(self, f):
        """Write model architecture section."""
        f.write("🏗️ MODEL ARCHITECTURE\n")
        f.write("=" * 40 + "\n")
        
        # Get the logistic regression component
        if hasattr(self.model, 'steps'):
            # Pipeline model
            logistic_model = self.model.steps[-1][1]
            poly_features = self.model.steps[0][1]
            
            f.write(f"Model Type:             Custom Logistic Regression Pipeline\n")
            f.write(f"Feature Engineering:    PolynomialFeatures (degree={poly_features.degree})\n")
            f.write(f"Interaction Only:       {poly_features.interaction_only}\n")
            f.write(f"Include Bias:           {poly_features.include_bias}\n")
        else:
            logistic_model = self.model
            f.write(f"Model Type:             Logistic Regression\n")
            
        f.write(f"Regularization:         L1 (Lasso)\n")
        f.write(f"L1 Regularization:      {getattr(logistic_model, 'l1', 'N/A')}\n")
        f.write(f"Learning Rate (eta):    {getattr(logistic_model, 'eta', 'N/A')}\n")
        f.write(f"Batch Size:             {getattr(logistic_model, 'batch_size', 'N/A')}\n")
        f.write(f"Max Iterations:         {getattr(logistic_model, 'tau_max', 'N/A')}\n")
        f.write(f"Confidence Percentile:  {getattr(logistic_model, 'confidence_percentile', 'N/A')}\n")
        
        # Add team performance configuration
        from config import Settings
        settings = Settings()
        f.write(f"Rolling Window:         {settings.ROLLING_WINDOW} games\n")
        f.write(f"Exponential Decay:      {settings.USE_EXPONENTIAL_DECAY}\n")
        f.write(f"Decay Factor:           {settings.DECAY_FACTOR}\n")
        
        if hasattr(logistic_model, 'coef_'):
            # Handle both 1D and 2D coefficient arrays
            if len(logistic_model.coef_.shape) == 1:
                num_features = logistic_model.coef_.shape[0]
                non_zero = np.sum(logistic_model.coef_ != 0)
            else:
                num_features = logistic_model.coef_.shape[1]
                non_zero = np.sum(logistic_model.coef_ != 0)
            
            f.write(f"Number of Features:     {num_features}\n")
            f.write(f"Non-zero Coefficients:  {non_zero} ({non_zero/num_features*100:.1f}%)\n")
            
        f.write("\n")
        
    def _write_training_convergence(self, f):
        """Write training convergence analysis section."""
        f.write("📈 TRAINING CONVERGENCE\n")
        f.write("=" * 40 + "\n")
        
        try:
            # Check if model exists
            if not hasattr(self, 'model') or self.model is None:
                f.write("❌ No model found\n")
                return
                
            # Get the logistic regression component
            if hasattr(self.model, 'steps'):
                logistic_model = self.model.steps[-1][1]
            else:
                logistic_model = self.model
            
            # Check if model has training history
            if hasattr(logistic_model, 'loss_history_'):
                loss_history = logistic_model.loss_history_
                
                if loss_history and len(loss_history) > 0:
                    # Generate ASCII training chart
                    chart = generate_ascii_training_chart(
                        loss_history, 
                        title="TRAINING LOSS CONVERGENCE"
                    )
                    f.write(chart)
                    f.write("\n\n")
                    
                    # Additional training insights
                    f.write("Training Analysis:\n")
                    if len(loss_history) >= 10:
                        # Check for early convergence
                        final_10pct = loss_history[int(len(loss_history) * 0.9):]
                        if len(final_10pct) > 1:
                            final_variance = np.var(final_10pct)
                            if final_variance < 1e-6:
                                f.write("  ✅ Model converged to stable minimum\n")
                            elif final_variance < 1e-4:
                                f.write("  🟡 Model achieved reasonable convergence\n")
                            else:
                                f.write("  🔴 Model did not converge properly\n")
                        
                        # Check for overfitting signs
                        initial_loss = loss_history[0]
                        final_loss = loss_history[-1]
                        if initial_loss > 0 and final_loss / initial_loss < 0.5:
                            f.write("  📉 Good loss reduction achieved\n")
                        
                        # Learning rate assessment
                        if hasattr(logistic_model, 'eta'):
                            eta = logistic_model.eta
                            if eta <= 0:
                                f.write("  🚨 Learning rate is zero - no training occurred!\n")
                            elif eta < 0.001:
                                f.write("  ⚠️  Very low learning rate - may need more epochs\n")
                            elif eta > 0.1:
                                f.write("  ⚠️  High learning rate - may cause instability\n")
                            else:
                                f.write("  ✅ Learning rate appears appropriate\n")
                    
                    # Top 30% accuracy history if available
                    if hasattr(logistic_model, 'top30_acc_history_') and logistic_model.top30_acc_history_:
                        top_acc_history = logistic_model.top30_acc_history_
                        f.write(f"  📊 Final top-30% batch accuracy: {top_acc_history[-1]:.1%}\n")
                        
                        # Check accuracy trend
                        if len(top_acc_history) >= 10:
                            early_acc = np.mean(top_acc_history[:5])
                            late_acc = np.mean(top_acc_history[-5:])
                            acc_improvement = late_acc - early_acc
                            if acc_improvement > 0.05:
                                f.write("  ✅ Strong accuracy improvement during training\n")
                            elif acc_improvement > 0.01:
                                f.write("  🟡 Moderate accuracy improvement during training\n")
                            else:
                                f.write("  🔴 Limited accuracy improvement during training\n")
                
                else:
                    f.write("❌ No training history found - model may not have been trained\n")
            else:
                f.write("❌ Model does not have loss_history_ attribute\n")
                
        except Exception as e:
            f.write(f"❌ Error analyzing training convergence: {e}\n")
            
        f.write("\n")
        
    def _write_feature_analysis(self, f):
        """Write feature analysis section."""
        f.write("📊 FEATURE ANALYSIS\n")
        f.write("=" * 40 + "\n")
        
        # Calculate actual model features after transformation
        # Model uses: continuous features + binned features + binary features + bias
        
        # Get current configuration
        from config import Settings
        settings = Settings()
        
        # Calculate expected model features based on current configuration
        continuous_count = len(settings.CONTINUOUS_FEATURES)
        binned_count = len(settings.BINNED_FEATURES) * len(settings.BIN_LABELS)
        binary_count = len(FEATURE_BINARY)
        bias_count = 1
        
        expected_model_features = continuous_count + binned_count + binary_count + bias_count
        
        # Get actual model features if available
        if hasattr(self.model, 'steps') and len(self.model.steps) > 1:
            logistic_model = self.model.steps[-1][1]
            if hasattr(logistic_model, 'coef_'):
                actual_model_features = len(logistic_model.coef_[0]) if len(logistic_model.coef_.shape) > 1 else len(logistic_model.coef_)
            else:
                actual_model_features = expected_model_features
        else:
            actual_model_features = expected_model_features
            
        f.write(f"Raw Input Features:     {len(FEATURE_COLS)}\n")
        f.write(f"  Continuous Features:  {len(FEATURE_CONTINUOUS)}\n")
        f.write(f"  Binary Features:      {len(FEATURE_BINARY)}\n\n")
        
        f.write("Model Features (After Transformation):\n")
        f.write(f"  Total Model Features: {actual_model_features}\n")
        f.write(f"  Continuous Features:  {continuous_count}\n")
        f.write(f"  Binned Features:      {len(settings.BINNED_FEATURES)} × {len(settings.BIN_LABELS)} bins = {binned_count}\n")
        f.write(f"  Binary Features:      {binary_count}\n")
        f.write(f"  Bias Term:            {bias_count}\n\n")
        
        # Feature categories based on original feature types
        categories = {
            'Player Stats': [col for col in FEATURE_CONTINUOUS if any(x in col for x in ['inexperience','disposal','fantasy'])],
            'Team Metrics': [col for col in FEATURE_CONTINUOUS if 'team_' in col],
            'Match Context': FEATURE_BINARY
        }
        
        f.write("Raw Feature Categories:\n")
        for category, features in categories.items():
            f.write(f"  {category}: {len(features)} features\n")
            if features:
                for feat in features:
                    f.write(f"    - {feat}\n")
            
        f.write("\n")
        
    def _write_performance_metrics(self, f):
        """Write performance metrics section."""
        f.write("🎯 PERFORMANCE METRICS\n")
        f.write("=" * 40 + "\n")
        
        if self.metrics:
            # Training performance
            if 'train_accuracy' in self.metrics:
                f.write("Training Set Performance:\n")
                f.write(f"  Accuracy:    {self.metrics['train_accuracy']:.4f}\n")
                if 'train_log_loss' in self.metrics:
                    f.write(f"  Log Loss:    {self.metrics['train_log_loss']:.4f}\n")
                f.write("\n")
                
            # Test performance
            if 'test_accuracy' in self.metrics:
                f.write("Test Set Performance:\n")
                f.write(f"  Accuracy:    {self.metrics['test_accuracy']:.4f}\n")
                if 'test_log_loss' in self.metrics:
                    f.write(f"  Log Loss:    {self.metrics['test_log_loss']:.4f}\n")
                f.write("\n")
                
            # Top performer analysis
            if 'top_10_percent_accuracy' in self.metrics:
                f.write("High Confidence Predictions:\n")
                f.write(f"  Top 10% Accuracy: {self.metrics['top_10_percent_accuracy']:.2f}%\n")
                if 'top_30_percent_accuracy' in self.metrics:
                    f.write(f"  Top 30% Accuracy: {self.metrics['top_30_percent_accuracy']:.2f}%\n")
                f.write("\n")
                
        # Performance comparison
        if self.metrics and 'train_accuracy' in self.metrics and 'test_accuracy' in self.metrics:
            f.write("Model Generalization:\n")
            acc_diff = self.metrics['train_accuracy'] - self.metrics['test_accuracy']
            f.write(f"  Train-Test Accuracy Gap: {acc_diff:.4f}")
            if acc_diff < 0.01:
                f.write(" ✅ Excellent generalization\n")
            elif acc_diff < 0.03:
                f.write(" ✓ Good generalization\n")
            else:
                f.write(" ⚠️ Possible overfitting\n")
                
        f.write("\n")
        
    def _write_data_coverage(self, f):
        """Write data coverage section."""
        f.write("📅 DATA COVERAGE\n")
        f.write("=" * 40 + "\n")
        
        # Load additional data for coverage analysis
        try:
            matches_df = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet')
            players_df = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / 'pldf_processed.parquet')
            
            f.write(f"Total Matches:          {len(matches_df):,}\n")
            f.write(f"Total Players:          {len(players_df):,}\n")
            f.write(f"Total Performance Rows: {len(self.ydf):,}\n")
            
            # Year range
            if 'year' in matches_df.columns:
                f.write(f"Year Range:             {matches_df['year'].min()}-{matches_df['year'].max()}\n")
                
            # Team coverage
            if 'home_team' in matches_df.columns:
                unique_teams = pd.concat([matches_df['home_team'], matches_df['away_team']]).nunique()
                f.write(f"Unique Teams:           {unique_teams}\n")
                
        except Exception as e:
            f.write(f"Could not load additional data for coverage analysis: {e}\n")
            
        f.write("\n")
        
    def _write_feature_importance(self, f):
        """Write feature importance section."""
        f.write("🏆 TOP FEATURES BY IMPORTANCE\n")
        f.write("=" * 40 + "\n")
        
        if hasattr(self.model, 'steps'):
            logistic_model = self.model.steps[-1][1]
        else:
            logistic_model = self.model
            
        if hasattr(logistic_model, 'coef_'):
            # Get feature importances (absolute values of coefficients)
            # Handle both 1D and 2D coefficient arrays
            if len(logistic_model.coef_.shape) == 1:
                feature_importance = np.abs(logistic_model.coef_)
            else:
                feature_importance = np.abs(logistic_model.coef_[0])
            
            # Create meaningful feature names based on flexible configuration structure
            try:
                feature_names = []
                
                # Reconstruct the actual feature names in the same order as training
                # This matches the order in training_pipeline.py prepare_features()
                
                # 1. Continuous features (if any and not scaled, or scaled but bias comes first)
                if self.settings.CONTINUOUS_FEATURES:
                    feature_names.extend(self.settings.CONTINUOUS_FEATURES)
                
                # 2. Binned features (one-hot encoded)
                if self.settings.BINNED_FEATURES:
                    ohe_path = self.settings.PROCESSED_VERSION_DIR / 'ohe.pkl'
                    if ohe_path.exists():
                        import joblib
                        ohe = joblib.load(ohe_path)
                        # Get the actual one-hot encoded feature names
                        encoded_feature_names = ohe.get_feature_names_out()
                        feature_names.extend(list(encoded_feature_names))
                
                # 3. Binary features
                from config import FEATURE_BINARY
                feature_names.extend(FEATURE_BINARY)
                
                # Now handle PolynomialFeatures transformation
                # PolynomialFeatures with degree=1 and include_bias=True adds bias term at index 0
                if hasattr(self.model, 'steps') and len(self.model.steps) > 0:
                    poly_features = self.model.steps[0][1]
                    if hasattr(poly_features, 'include_bias') and poly_features.include_bias:
                        # Insert bias term at the beginning
                        feature_names = ['bias_intercept'] + feature_names
                
                # Ensure we have the right number of feature names
                if len(feature_names) != len(feature_importance):
                    print(f"Warning: Feature name count mismatch. Expected {len(feature_importance)}, got {len(feature_names)}")
                    print(f"Continuous: {len(self.settings.CONTINUOUS_FEATURES) if self.settings.CONTINUOUS_FEATURES else 0}")
                    print(f"Binned (encoded): {len(ohe.get_feature_names_out()) if 'ohe' in locals() and ohe else 0}")
                    print(f"Binary: {len(FEATURE_BINARY) if 'FEATURE_BINARY' in locals() else 0}")
                    
                    # Fallback with meaningful generic names
                    feature_names = [f'feature_{i}' for i in range(len(feature_importance))]
                    
            except Exception as e:
                print(f"Error creating feature names: {e}")
                # Ultimate fallback
                feature_names = [f'feature_{i}' for i in range(len(feature_importance))]
                
            # Get actual weights (with sign)
            if len(logistic_model.coef_.shape) == 1:
                actual_weights = logistic_model.coef_
            else:
                actual_weights = logistic_model.coef_[0]
            
            # Sort by importance
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'weight': actual_weights,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            # All features with weights and importance
            f.write("All Features by Importance:\n")
            f.write(f"{'Feature':<50} {'Weight':<10} {'Importance':<10}\n")
            f.write("-" * 70 + "\n")
            for idx, row in importance_df.iterrows():
                f.write(f"  {row['feature']:<48} {row['weight']:>8.4f} {row['importance']:>10.4f}\n")
                
            # Feature type breakdown (only if using original features)
            if not hasattr(self.model, 'steps'):
                f.write("\nImportance by Feature Type:\n")
                continuous_importance = importance_df[importance_df['feature'].isin(FEATURE_CONTINUOUS)]['importance'].sum()
                binary_importance = importance_df[importance_df['feature'].isin(FEATURE_BINARY)]['importance'].sum()
                total_importance = importance_df['importance'].sum()
                
                f.write(f"  Continuous Features: {continuous_importance:.2f} ({continuous_importance/total_importance*100:.1f}%)\n")
                f.write(f"  Binary Features:     {binary_importance:.2f} ({binary_importance/total_importance*100:.1f}%)\n")
            
        f.write("\n")
        
    def _write_cv_results(self, f):
        """Write cross-validation results section."""
        f.write("📊 CROSS-VALIDATION RESULTS\n")
        f.write("=" * 40 + "\n")
        
        # Check if CV results are available
        cv_data = self.metrics.get('cross_validation', {})
        cv_comparison = self.metrics.get('cv_vs_single_split', {})
        
        if not cv_data:
            f.write("Cross-validation was not performed for this model.\n")
            f.write("Run training with cross-validation enabled to see CV results.\n\n")
            return
        
        # CV Setup Information
        cv_type = cv_data.get('cv_type', 'unknown')
        n_folds = cv_data.get('n_folds', 0)
        f.write(f"CV Type: {cv_type.title()}\n")
        f.write(f"Number of Folds: {n_folds}\n\n")
        
        # CV Performance Statistics
        cv_stats = cv_data.get('cv_statistics', {})
        if cv_stats:
            f.write("Cross-Validation Performance:\n")
            
            # Validation accuracy
            if 'val_accuracy' in cv_stats:
                acc = cv_stats['val_accuracy']
                f.write(f"  Validation Accuracy: {acc['mean']:.4f} ± {acc['std']:.4f}\n")
                f.write(f"    Range: [{acc['min']:.4f}, {acc['max']:.4f}]\n")
                f.write(f"    95% CI: [{acc['confidence_interval_lower']:.4f}, {acc['confidence_interval_upper']:.4f}]\n")
            
            # Validation log loss
            if 'val_log_loss' in cv_stats:
                loss = cv_stats['val_log_loss']
                f.write(f"  Validation Log Loss: {loss['mean']:.4f} ± {loss['std']:.4f}\n")
                f.write(f"    Range: [{loss['min']:.4f}, {loss['max']:.4f}]\n")
            
            # Top percentile accuracies
            if 'top_10_percent_accuracy' in cv_stats:
                top10 = cv_stats['top_10_percent_accuracy']
                f.write(f"  Top 10% Accuracy: {top10['mean']:.2f}% ± {top10['std']:.2f}%\n")
            
            if 'top_30_percent_accuracy' in cv_stats:
                top30 = cv_stats['top_30_percent_accuracy']
                f.write(f"  Top 30% Accuracy: {top30['mean']:.2f}% ± {top30['std']:.2f}%\n")
            
            f.write("\n")
        
        # Feature Stability Analysis
        feature_stability = cv_data.get('feature_stability', {})
        if feature_stability:
            overall_stability = feature_stability.get('overall_stability', {})
            f.write("Feature Stability Analysis:\n")
            f.write(f"  Overall Stability Score: {overall_stability.get('mean_cv_coefficient', 0):.4f}\n")
            f.write(f"  Stable Features: {overall_stability.get('stable_features', 0)}\n")
            f.write(f"  Unstable Features: {overall_stability.get('unstable_features', 0)}\n")
            
            # Show most stable and unstable features
            feature_stats = feature_stability.get('feature_stats', {})
            if feature_stats:
                # Sort by CV coefficient (lower = more stable)
                sorted_features = sorted(feature_stats.items(), key=lambda x: x[1]['cv_coefficient'])
                
                f.write("\n  Most Stable Features (low CV coefficient):\n")
                for feature, stats in sorted_features[:5]:
                    f.write(f"    {feature}: {stats['cv_coefficient']:.4f}\n")
                
                f.write("\n  Most Unstable Features (high CV coefficient):\n")
                for feature, stats in sorted_features[-5:]:
                    f.write(f"    {feature}: {stats['cv_coefficient']:.4f}\n")
            
            f.write("\n")
        
        # CV vs Single Split Comparison
        if cv_comparison:
            f.write("Cross-Validation vs Single Split Comparison:\n")
            for metric, comparison in cv_comparison.items():
                f.write(f"  {metric.replace('_', ' ').title()}:\n")
                f.write(f"    Single Split: {comparison['single_split_value']:.4f}\n")
                f.write(f"    CV Mean: {comparison['cv_mean']:.4f} ± {comparison['cv_std']:.4f}\n")
                f.write(f"    Difference: {comparison['difference']:+.4f}\n")
                f.write(f"    Z-Score: {comparison['z_score']:+.2f}\n")
                f.write(f"    Assessment: {comparison['interpretation']}\n")
                if comparison['within_2_std']:
                    f.write("    ✓ Within 2 standard deviations\n")
                else:
                    f.write("    ⚠ Outside 2 standard deviations\n")
                f.write("\n")
        
        # CV Analysis Summary
        cv_analysis = cv_data.get('cv_analysis', {})
        if cv_analysis:
            overall_stability = cv_analysis.get('overall_stability', {})
            stability_interpretation = overall_stability.get('interpretation', 'Unknown')
            f.write(f"Overall Model Stability: {stability_interpretation}\n")
            f.write(f"Stability Score: {overall_stability.get('stability_score', 0):.4f}\n")
            
            # Performance consistency
            if 'val_accuracy' in cv_analysis:
                acc_analysis = cv_analysis['val_accuracy']
                cv_coeff = acc_analysis.get('cv_coefficient', 0)
                f.write(f"Performance Consistency (CV coefficient): {cv_coeff:.4f}\n")
                if cv_coeff < 0.1:
                    f.write("  ✓ Very consistent performance across folds\n")
                elif cv_coeff < 0.2:
                    f.write("  ✓ Good consistency across folds\n")
                elif cv_coeff < 0.3:
                    f.write("  ⚠ Moderate consistency across folds\n")
                else:
                    f.write("  ❌ Poor consistency across folds\n")
        
        f.write("\n")
        
    def _write_calibration_analysis(self, f):
        """Write calibration analysis section."""
        f.write("📈 CALIBRATION ANALYSIS\n")
        f.write("=" * 40 + "\n")
        
        try:
            # Use test predictions if available
            test_pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
            if test_pred_path.exists():
                with open(test_pred_path, 'r') as pred_file:
                    test_predictions = json.load(pred_file)
                
                # Extract predictions and actuals
                if isinstance(test_predictions, dict):
                    if 'y_prob' in test_predictions and 'y_true' in test_predictions:
                        y_pred_proba = np.array(test_predictions['y_prob'])
                        y_test = np.array(test_predictions['y_true'])
                    else:
                        raise ValueError("Test predictions format not recognized")
                else:
                    y_pred_proba = np.array([p['predicted_probability'] for p in test_predictions])
                    y_test = np.array([p['actual'] for p in test_predictions])
                
                # Calibration bins
                n_bins = 10
                bin_edges = np.linspace(0, 1, n_bins + 1)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                
                f.write("Calibration by Probability Bins:\n")
                f.write("Bin Range    | Predicted | Actual | Count | Calibration\n")
                f.write("-" * 55 + "\n")
                
                for i in range(n_bins):
                    mask = (y_pred_proba >= bin_edges[i]) & (y_pred_proba < bin_edges[i+1])
                    if mask.sum() > 0:
                        actual_prob = y_test[mask].mean()
                        predicted_prob = y_pred_proba[mask].mean()
                        calibration = actual_prob / predicted_prob if predicted_prob > 0 else 0
                        
                        f.write(f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}    | "
                               f"{predicted_prob:9.3f} | {actual_prob:6.3f} | "
                               f"{mask.sum():5d} | {calibration:11.3f}\n")
                        
                # Overall calibration
                f.write("\nOverall Calibration Metrics:\n")
                overall_predicted = y_pred_proba.mean()
                overall_actual = y_test.mean()
                f.write(f"  Mean Predicted Probability: {overall_predicted:.4f}\n")
                f.write(f"  Mean Actual Win Rate:       {overall_actual:.4f}\n")
                f.write(f"  Calibration Ratio:          {overall_actual/overall_predicted:.4f}")
                
                if abs(overall_actual/overall_predicted - 1) < 0.05:
                    f.write(" ✅ Well calibrated\n")
                else:
                    f.write(" ⚠️ Calibration could be improved\n")
            else:
                f.write("No test predictions available for calibration analysis.\n")
                    
        except Exception as e:
            f.write(f"Could not perform calibration analysis: {str(e)}\n")
            
        f.write("\n")
        
    def _write_benchmark_summary(self, f):
        """Write benchmark summary section."""
        f.write("⚡ BENCHMARK SUMMARY\n")
        f.write("=" * 40 + "\n")
        
        # Check for benchmark file
        benchmark_file = self.reports_dir / 'benchmark_summary.txt'
        if benchmark_file.exists():
            f.write("Latest Benchmark Results:\n")
            with open(benchmark_file, 'r') as bf:
                lines = bf.readlines()
                # Extract key metrics
                for line in lines:
                    if 'Processing Time:' in line or 'Training Time:' in line or 'Memory Usage:' in line:
                        f.write(f"  {line.strip()}\n")
        else:
            f.write("No benchmark results available. Run 'make benchmark' to generate.\n")
            
        f.write("\n")
    
    def _write_hyperparameter_tuning_results(self, f):
        """Write hyperparameter tuning results section."""
        f.write("🔧 HYPERPARAMETER TUNING RESULTS\n")
        f.write("=" * 40 + "\n")
        
        # Check for hyperparameter tuning results
        tuning_results_path = self.settings.PROCESSED_VERSION_DIR / 'hyperparameter_tuning_results.json'
        if tuning_results_path.exists():
            try:
                with open(tuning_results_path, 'r') as tuning_file:
                    tuning_results = json.load(tuning_file)
                
                f.write("Top 30% Accuracy Matrix (L1 Regularization vs Batch Size)\n")
                f.write("-" * 70 + "\n")
                
                # Header
                f.write("L1\\Batch")
                for batch_size in tuning_results['batch_sizes']:
                    f.write(f"{batch_size:>8}")
                f.write("\n")
                
                # Matrix rows
                import numpy as np
                matrix = np.array(tuning_results['top_30_accuracy_matrix'])
                for i, l1_val in enumerate(tuning_results['l1_values']):
                    f.write(f"{l1_val:>7}")
                    for j in range(len(tuning_results['batch_sizes'])):
                        if np.isnan(matrix[i, j]):
                            f.write(f"{'N/A':>8}")
                        else:
                            f.write(f"{matrix[i, j]:>8.3f}")
                    f.write("\n")
                
                f.write("-" * 70 + "\n")
                
                # Best combination
                best = tuning_results['best_combination']
                f.write(f"Best Hyperparameter Combination:\n")
                f.write(f"  L1 Regularization: {best['l1_regularization']}\n")
                f.write(f"  Batch Size: {best['batch_size']}\n")
                f.write(f"  Top 30% Accuracy: {best['top_30_accuracy']:.4f}\n")
                
                # Analysis
                f.write(f"\nHyperparameter Analysis:\n")
                
                # L1 regularization analysis
                l1_avg_scores = np.nanmean(matrix, axis=1)
                best_l1_idx = np.nanargmax(l1_avg_scores)
                f.write(f"  Best L1 regularization (avg across batch sizes): {tuning_results['l1_values'][best_l1_idx]}\n")
                
                # Batch size analysis
                batch_avg_scores = np.nanmean(matrix, axis=0)
                best_batch_idx = np.nanargmax(batch_avg_scores)
                f.write(f"  Best batch size (avg across L1 values): {tuning_results['batch_sizes'][best_batch_idx]}\n")
                
                # Current vs optimal
                current_l1 = getattr(self.model.steps[-1][1], 'l1', 0.0) if hasattr(self.model, 'steps') else 0.0
                current_batch = getattr(self.model.steps[-1][1], 'batch_size', 'N/A') if hasattr(self.model, 'steps') else 'N/A'
                f.write(f"  Current model uses: L1={current_l1}, Batch Size={current_batch}\n")
                
                if best['l1_regularization'] != current_l1 or best['batch_size'] != current_batch:
                    f.write("  ⚠️  Current model is not using optimal hyperparameters\n")
                else:
                    f.write("  ✅ Current model uses optimal hyperparameters\n")
                    
            except Exception as e:
                f.write(f"Error loading hyperparameter tuning results: {e}\n")
        else:
            f.write("No hyperparameter tuning results available.\n")
            f.write("Run 'python scripts/hyperparameter_tuning.py' to generate tuning results.\n")
            
        f.write("\n")
        
    def _generate_benchmark_report(self) -> str:
        """Generate comprehensive benchmark report comparing model to baselines."""
        print("\nGenerating benchmark report...")
        
        try:
            with open(self.benchmark_report_path, 'w') as f:
                # Header
                f.write("=" * 80 + "\n")
                f.write("AFL DATA ANALYSIS - BENCHMARK REPORT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                # Dataset overview
                self._write_dataset_overview(f)
                
                # Baseline estimators
                self._write_baseline_estimators(f)
                
                # Cross-validation baseline comparisons
                self._write_cv_baseline_comparisons(f)
                
                # Model performance comparison
                self._write_model_comparison(f)
                
                # Confidence-based performance
                self._write_confidence_performance(f)
                
                # Lift chart
                self._write_lift_chart(f)
                
                # # Training convergence
                # self._write_training_convergence(f)
                
                # Summary
                self._write_benchmark_summary_section(f)
                
            print(f"✓ Benchmark report saved to: {self.benchmark_report_path}")
            return str(self.benchmark_report_path)
            
        except Exception as e:
            print(f"✗ Error generating benchmark report: {e}")
            raise
            
    def _write_dataset_overview(self, f):
        """Write dataset overview section for benchmark report."""
        f.write("📊 DATASET OVERVIEW\n")
        f.write("=" * 40 + "\n")
        
        # Load test predictions to get test set statistics
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
        if test_pred_path.exists():
            try:
                with open(test_pred_path, 'r') as pred_file:
                    test_predictions = json.load(pred_file)
                    
                if isinstance(test_predictions, dict) and 'y_true' in test_predictions:
                    y_test = np.array(test_predictions['y_true'])
                    f.write(f"Test set size: {len(y_test):,}\n")
                    f.write(f"Test home wins: {y_test.sum():,} ({y_test.mean():.1%})\n")
                    f.write(f"Test away wins: {len(y_test) - y_test.sum():,} ({1 - y_test.mean():.1%})\n")
                    
                    # Also show full dataset for context
                    if hasattr(self, 'ydf') and self.ydf is not None and 'home_team_won' in self.ydf.columns:
                        home_team_won = self.ydf['home_team_won']
                        if hasattr(home_team_won, 'dtype') and str(home_team_won.dtype) == 'boolean':
                            y_full = home_team_won.fillna(False).astype(int)
                        else:
                            y_full = home_team_won.fillna(0).astype(int)
                        f.write(f"\nFull dataset: {len(y_full):,} matches ({len(y_test)/len(y_full)*100:.1f}% used for testing)\n")
                else:
                    f.write("Test predictions format not recognized.\n")
            except Exception as e:
                f.write(f"Could not load test data: {e}\n")
        else:
            f.write("Test predictions not available.\n")
            
        f.write("\n")
        
    def _write_baseline_estimators(self, f):
        """Write baseline estimator comparison using test set data."""
        f.write("🎯 NAIVE BASELINE ESTIMATORS (Test Set)\n")
        f.write("=" * 40 + "\n")
        
        # Load test predictions to get test set home win rate
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
        if test_pred_path.exists():
            try:
                with open(test_pred_path, 'r') as pred_file:
                    test_predictions = json.load(pred_file)
                    
                if isinstance(test_predictions, dict) and 'y_true' in test_predictions:
                    y_test = np.array(test_predictions['y_true'])
                    home_win_rate = y_test.mean()
                    
                    baselines = {
                        'Always Home Wins': home_win_rate,
                        'Always Away Wins': 1 - home_win_rate,
                        'Random Prediction': 0.5,
                        'Majority Class': max(home_win_rate, 1 - home_win_rate)
                    }
                    
                    # Find best baseline
                    best_baseline = max(baselines.items(), key=lambda x: x[1])
                    
                    for name, acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
                        marker = "👑" if name == best_baseline[0] else "  "
                        f.write(f"{marker} {name:20s}: {self._format_percentage(acc)}\n")
                else:
                    f.write("Test predictions format not recognized.\n")
            except Exception as e:
                f.write(f"Could not load test data: {e}\n")
        else:
            f.write("Test predictions not available.\n")
            
        f.write("\n")
        
    def _write_cv_baseline_comparisons(self, f):
        """Write cross-validation baseline comparisons."""
        f.write("🔄 CROSS-VALIDATION BASELINE COMPARISONS\n")
        f.write("=" * 40 + "\n")
        
        # Check if CV results are available
        cv_data = self.metrics.get('cross_validation', {}) if self.metrics else {}
        cv_comparison = self.metrics.get('cv_vs_single_split', {}) if self.metrics else {}
        
        if not cv_data:
            f.write("Cross-validation was not performed for this model.\n")
            f.write("Run training with cross-validation enabled to see CV baseline comparisons.\n\n")
            return
        
        # CV vs Single Split Comparison
        if cv_comparison:
            f.write("Performance Comparison: CV vs Single Train/Test Split\n")
            f.write("-" * 50 + "\n")
            
            # Accuracy comparison
            if 'test_accuracy' in cv_comparison:
                acc_comp = cv_comparison['test_accuracy']
                f.write(f"Single Split Accuracy:    {acc_comp.get('single_split_value', 0):.4f}\n")
                f.write(f"CV Mean Accuracy:         {acc_comp.get('cv_mean', 0):.4f}\n")
                f.write(f"CV Std Accuracy:          {acc_comp.get('cv_std', 0):.4f}\n")
                f.write(f"Difference:               {acc_comp.get('difference', 0):.4f}\n")
                f.write(f"Z-Score:                  {acc_comp.get('z_score', 0):.4f}\n")
                
                # Statistical significance
                interpretation = acc_comp.get('interpretation', 'Unknown')
                if 'within expected range' in interpretation.lower():
                    f.write("Statistical Significance: ✗ No significant difference (within expected range)\n")
                else:
                    f.write("Statistical Significance: ✓ Significant difference detected\n")
                
                # Range checks
                if acc_comp.get('within_1_std', False):
                    f.write("Within 1 Std Dev:         ✓ Yes\n")
                else:
                    f.write("Within 1 Std Dev:         ✗ No\n")
                
                if acc_comp.get('within_2_std', False):
                    f.write("Within 2 Std Dev:         ✓ Yes\n")
                else:
                    f.write("Within 2 Std Dev:         ✗ No\n")
            
            f.write("\n")
            
            # Log loss comparison
            if 'test_log_loss' in cv_comparison:
                loss_comp = cv_comparison['test_log_loss']
                f.write("Log Loss Comparison:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Single Split Log Loss:    {loss_comp.get('single_split_value', 0):.4f}\n")
                f.write(f"CV Mean Log Loss:         {loss_comp.get('cv_mean', 0):.4f}\n")
                f.write(f"CV Std Log Loss:          {loss_comp.get('cv_std', 0):.4f}\n")
                f.write(f"Difference:               {loss_comp.get('difference', 0):.4f}\n")
                f.write(f"Z-Score:                  {loss_comp.get('z_score', 0):.4f}\n")
                
                # Statistical significance
                interpretation = loss_comp.get('interpretation', 'Unknown')
                if 'within expected range' in interpretation.lower():
                    f.write("Statistical Significance: ✗ No significant difference (within expected range)\n")
                else:
                    f.write("Statistical Significance: ✓ Significant difference detected\n")
                
                f.write("\n")
        
        # CV Baseline Performance
        cv_stats = cv_data.get('cv_statistics', {})
        if cv_stats:
            f.write("Cross-Validation Baseline Performance:\n")
            f.write("-" * 40 + "\n")
            
            # Compare to naive baselines across all folds
            if 'val_accuracy' in cv_stats:
                acc = cv_stats['val_accuracy']
                f.write(f"CV Accuracy Mean:         {acc['mean']:.4f} ± {acc['std']:.4f}\n")
                f.write(f"CV Accuracy Range:        [{acc['min']:.4f}, {acc['max']:.4f}]\n")
                f.write(f"CV Accuracy 95% CI:       [{acc['confidence_interval_lower']:.4f}, {acc['confidence_interval_upper']:.4f}]\n")
                
                # Improvement over random
                random_baseline = 0.5
                improvement = acc['mean'] - random_baseline
                f.write(f"Improvement over Random:  {improvement:.4f} ({improvement/random_baseline*100:+.1f}%)\n")
                
                # Consistency check
                if acc['std'] < 0.02:
                    f.write("Consistency:              ✓ High (low variance across folds)\n")
                elif acc['std'] < 0.05:
                    f.write("Consistency:              ⚠ Moderate (some variance across folds)\n")
                else:
                    f.write("Consistency:              ✗ Low (high variance across folds)\n")
            
            f.write("\n")
            
            # Feature stability across folds
            feature_stability = cv_data.get('feature_stability', {})
            if feature_stability:
                f.write("Feature Stability Across Folds:\n")
                f.write("-" * 35 + "\n")
                
                if 'top_features_consistency' in feature_stability:
                    top_consistency = feature_stability['top_features_consistency']
                    f.write(f"Top Features Consistency: {top_consistency:.4f}")
                    if top_consistency > 0.8:
                        f.write(" ✓ High consistency\n")
                    elif top_consistency > 0.6:
                        f.write(" ⚠ Moderate consistency\n")
                    else:
                        f.write(" ✗ Low consistency\n")
                
                if 'coefficient_variance' in feature_stability:
                    coef_var = feature_stability['coefficient_variance']
                    f.write(f"Coefficient Variance:     {coef_var:.4f}")
                    if coef_var < 0.1:
                        f.write(" ✓ Low variance (stable)\n")
                    elif coef_var < 0.3:
                        f.write(" ⚠ Moderate variance\n")
                    else:
                        f.write(" ✗ High variance (unstable)\n")
                
                # Most stable features
                if 'most_stable_features' in feature_stability:
                    stable_features = feature_stability['most_stable_features']
                    f.write(f"\nMost Stable Features (top 5):\n")
                    for i, (feature, stability) in enumerate(stable_features[:5], 1):
                        f.write(f"  {i}. {feature}: {stability:.4f}\n")
                
                f.write("\n")
        
        # CV Recommendations
        self._write_cv_recommendations(f, cv_data, cv_comparison)
        
        f.write("\n")
        
    def _write_cv_recommendations(self, f, cv_data, cv_comparison):
        """Write recommendations based on CV analysis."""
        f.write("💡 CROSS-VALIDATION RECOMMENDATIONS\n")
        f.write("=" * 40 + "\n")
        
        recommendations = []
        
        # Check accuracy stability
        cv_stats = cv_data.get('cv_statistics', {})
        if 'val_accuracy' in cv_stats:
            acc = cv_stats['val_accuracy']
            if acc['std'] > 0.05:
                recommendations.append("⚠️ High variance in CV accuracy - consider feature engineering or regularization")
            elif acc['std'] < 0.02:
                recommendations.append("✅ Low variance in CV accuracy - model shows good stability")
        
        # Check feature stability
        feature_stability = cv_data.get('feature_stability', {})
        if 'coefficient_variance' in feature_stability:
            coef_var = feature_stability['coefficient_variance']
            if coef_var > 0.3:
                recommendations.append("⚠️ High coefficient variance - consider stronger regularization")
            elif coef_var < 0.1:
                recommendations.append("✅ Low coefficient variance - features are stable across folds")
        
        # Check CV vs single split
        if cv_comparison and 'test_accuracy' in cv_comparison:
            acc_comp = cv_comparison['test_accuracy']
            interpretation = acc_comp.get('interpretation', 'Unknown')
            if 'within expected range' not in interpretation.lower():
                if acc_comp.get('cv_mean', 0) > acc_comp.get('single_split_value', 0):
                    recommendations.append("✅ CV shows higher accuracy than single split - more reliable estimate")
                else:
                    recommendations.append("⚠️ CV shows lower accuracy than single split - possible overfitting in single split")
            else:
                recommendations.append("✅ CV and single split results are consistent - good validation")
        
        # General recommendations
        cv_type = cv_data.get('cv_type', 'unknown')
        if cv_type == 'timeseries':
            recommendations.append("✅ Time-series CV used - respects temporal structure of AFL data")
        elif cv_type == 'stratified':
            recommendations.append("✅ Stratified CV used - maintains class balance across folds")
        
        if recommendations:
            for rec in recommendations:
                f.write(f"{rec}\n")
        else:
            f.write("No specific recommendations - CV analysis looks good.\n")
        
        f.write("\n")
        
    def _write_model_comparison(self, f):
        """Write model performance comparison."""
        f.write("🤖 MODEL PERFORMANCE\n")
        f.write("=" * 40 + "\n")
        
        if self.metrics:
            if 'test_accuracy' in self.metrics:
                f.write(f"Test Accuracy:          {self._format_percentage(self.metrics['test_accuracy'])}\n")
            if 'train_accuracy' in self.metrics:
                f.write(f"Train Accuracy:         {self._format_percentage(self.metrics['train_accuracy'])}\n")
            if 'test_log_loss' in self.metrics:
                f.write(f"Log Loss (Test):        {self.metrics['test_log_loss']:.4f}\n")
            if 'train_log_loss' in self.metrics:
                f.write(f"Log Loss (Train):       {self.metrics['train_log_loss']:.4f}\n")
                
            # Overfitting check
            if 'train_accuracy' in self.metrics and 'test_accuracy' in self.metrics:
                train_test_gap = abs(self.metrics['train_accuracy'] - self.metrics['test_accuracy'])
                if train_test_gap > 0.05:
                    f.write(f"⚠️  Train-Test Gap:      {train_test_gap:.1%} (possible overfitting)\n")
                else:
                    f.write(f"✅ Train-Test Gap:      {train_test_gap:.1%} (good generalization)\n")
                    
        f.write("\n")
        
    def _write_confidence_performance(self, f):
        """Write confidence-based performance metrics."""
        if self.metrics and 'top_10_percent_accuracy' in self.metrics:
            f.write("🎯 CONFIDENCE-BASED PERFORMANCE\n")
            f.write("=" * 40 + "\n")
            f.write(f"Top 10% Confidence:     {self.metrics['top_10_percent_accuracy']:.1f}%\n")
            if 'top_30_percent_accuracy' in self.metrics:
                f.write(f"Top 30% Confidence:     {self.metrics['top_30_percent_accuracy']:.1f}%\n")
            f.write("\n")
            
    def _write_lift_chart(self, f):
        """Write lift chart analysis."""
        f.write("📊 CUMULATIVE ACCURACY LIFT CHART\n")
        f.write("=" * 65 + "\n")
        
        # Try to load test predictions
        test_pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
        if test_pred_path.exists():
            try:
                with open(test_pred_path, 'r') as pred_file:
                    test_predictions = json.load(pred_file)
                    
                # Extract data
                if isinstance(test_predictions, dict) and 'y_true' in test_predictions and 'y_prob' in test_predictions:
                    y_true = np.array(test_predictions['y_true'])
                    y_prob = np.array(test_predictions['y_prob'])
                    
                    # Calculate cumulative accuracy
                    accuracy, volumes, predicted_accuracy = self._calculate_cumulative_accuracy(y_true, y_prob)
                    
                    f.write("Top %  | E(Accuracy)  | Accuracy | Volume  | Chart\n")
                    f.write("-------|--------|----------|---------|" + "-" * 35 + "\n")
                    
                    # Display results
                    max_acc = max(accuracy)
                    chart_width = 30
                    
                    for i in range(len(accuracy)):
                        percentile = (i + 1) * 10
                        acc = accuracy[i]
                        vol = volumes[i]
                        pred_acc = predicted_accuracy[i]
                        
                        # Create bar chart
                        bar_length = int((acc - 50) / (max_acc - 50) * chart_width) if max_acc > 50 else 0
                        bar_length = max(0, bar_length)
                        bar = "█" * bar_length
                        
                        # Format accuracy with color coding
                        acc_str = self._format_percentage(acc/100, use_emoji=True)
                        
                        f.write(f"{percentile:4d}%  | {pred_acc:5.1f}% | {acc_str:8s} | {vol:7,} | {bar}\n")
                        
                    # Baseline reference
                    baseline_acc = y_true.mean() * 100
                    f.write("-------|--------|----------|---------|" + "-" * 35 + "\n")
                    f.write(f"Baseline (home wins): {baseline_acc:.1f}%\n")
                    f.write(f"Overall model accuracy: {accuracy[-1]:.1f}%\n")
                    
                    # Calculate lift
                    if len(accuracy) >= 3:
                        top_10_lift = accuracy[0] - baseline_acc
                        top_30_lift = accuracy[2] - baseline_acc
                        
                        f.write(f"\nLift Analysis:\n")
                        f.write(f"Top 10% lift: {top_10_lift:+.1f} percentage points\n")
                        f.write(f"Top 30% lift: {top_30_lift:+.1f} percentage points\n")
                else:
                    f.write("Test predictions format not recognized.\n")
            except Exception as e:
                f.write(f"Could not generate lift chart: {e}\n")
        else:
            f.write("Test predictions not available. Run training to generate.\n")
            
        f.write("\n")
        
    def _write_benchmark_summary_section(self, f):
        """Write benchmark summary section."""
        f.write("📋 SUMMARY\n")
        f.write("=" * 40 + "\n")
        
        if self.metrics and 'test_accuracy' in self.metrics:
            model_acc = self.metrics['test_accuracy']
            
            # Load test predictions to get test set baseline
            test_pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'
            if test_pred_path.exists():
                try:
                    with open(test_pred_path, 'r') as pred_file:
                        test_predictions = json.load(pred_file)
                        
                    if isinstance(test_predictions, dict) and 'y_true' in test_predictions:
                        y_test = np.array(test_predictions['y_true'])
                        home_win_rate = y_test.mean()
                        majority_baseline = max(home_win_rate, 1 - home_win_rate)
                        
                        improvement = model_acc - majority_baseline
                        f.write(f"Model Accuracy (Test):  {model_acc:.1%}\n")
                        f.write(f"Best Baseline (Test):   {majority_baseline:.1%}\n")
                        f.write(f"Improvement:            {improvement:+.1%}\n")
                        
                        if improvement > 0:
                            f.write("\n✅ Model outperforms naive baselines on test set\n")
                        else:
                            f.write("\n❌ Model does not outperform naive baselines on test set\n")
                    else:
                        f.write("Could not calculate test set baseline.\n")
                except Exception as e:
                    f.write(f"Error loading test data: {e}\n")
            else:
                f.write("Test predictions not available for baseline comparison.\n")
        else:
            f.write("Insufficient data for summary.\n")
            
        f.write("\n")
        
    def _format_percentage(self, value, use_emoji=False):
        """Format value as percentage with optional emoji."""
        if use_emoji:
            if value >= 0.6:
                return f"🟢 {value:.1%}"
            elif value >= 0.55:
                return f"🟡 {value:.1%}"
            else:
                return f"🔴 {value:.1%}"
        else:
            return f"{value:.1%}"
            
    def _calculate_cumulative_accuracy(self, y_true, y_prob, percentiles=10):
        """Calculate cumulative accuracy for lift chart."""
        sorted_indices = np.argsort(y_prob)[::-1]
        sorted_y_true = y_true[sorted_indices]
        sorted_y_prob = y_prob[sorted_indices]
        
        data_size = len(y_true)
        
        accuracy = []
        volume = []
        predicted_accuracy = []
        
        for percentile in range(1, percentiles + 1):
            # Use exact percentiles to ensure we include all samples at 100%
            if percentile == percentiles:
                # For 100%, use all samples
                end_index = data_size
            else:
                # For other percentiles, use proportional calculation
                end_index = int((percentile / percentiles) * data_size)
            
            y_top = sorted_y_true[:end_index]
            prob_top = sorted_y_prob[:end_index]
            
            # Convert probs to predictions using 0.5 threshold
            y_pred = (prob_top >= 0.5).astype(int)
            
            acc = (y_top == y_pred).mean()
            accuracy.append(acc * 100)  # percent
            volume.append(len(y_top))
            
            # Calculate predicted accuracy: for each prediction, use the higher of prob or (1-prob)
            pred_acc = np.where(prob_top >= 0.5, prob_top, 1 - prob_top).mean() * 100
            predicted_accuracy.append(pred_acc)
            
        return accuracy, volume, predicted_accuracy
        
    def _export_metrics_csv(self) -> str:
        """Export model metrics to CSV format."""
        print("\nExporting metrics to CSV...")
        
        # Prepare metrics data
        metrics_data = []
        
        if self.metrics:
            # Add test metrics
            if 'test' in self.metrics:
                for metric, value in self.metrics['test'].items():
                    metrics_data.append({
                        'dataset': 'test',
                        'metric': metric,
                        'value': value,
                        'timestamp': self.timestamp
                    })
                    
            # Add train metrics
            if 'train' in self.metrics:
                for metric, value in self.metrics['train'].items():
                    metrics_data.append({
                        'dataset': 'train',
                        'metric': metric,
                        'value': value,
                        'timestamp': self.timestamp
                    })
                    
        # Convert to DataFrame and save
        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data)
            metrics_df.to_csv(self.csv_report_path, index=False)
            print(f"✓ Metrics CSV saved to: {self.csv_report_path}")
        else:
            print("✗ No metrics available to export")
            
        return str(self.csv_report_path)
        
    def generate_ascii_chart(self, data: list, title: str, width: int = 50, height: int = 20) -> str:
        """Generate ASCII chart for visualization."""
        if not data:
            return "No data available for chart"
            
        # Normalize data
        max_val = max(data)
        min_val = min(data)
        range_val = max_val - min_val if max_val != min_val else 1
        
        # Create chart
        chart = [title.center(width)]
        chart.append("=" * width)
        
        # Scale data to fit height
        scaled_data = [(val - min_val) / range_val * (height - 3) for val in data]
        
        # Create chart rows
        for row in range(height - 3, -1, -1):
            line = ""
            for val in scaled_data:
                if val >= row:
                    line += "█"
                else:
                    line += " "
            chart.append(line)
            
        chart.append("-" * len(data))
        
        return "\n".join(chart)