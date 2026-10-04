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
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

from config.columns import FEATURE_COLS, FEATURE_CONTINUOUS, FEATURE_BINARY
from config.settings import Settings
from src.utils.training_chart import generate_ascii_training_chart
from src.utils.data_loaders import DataLoader
from src.utils.file_io import FileIO


class ReportingPipeline:
    """Generates comprehensive reports for the AFL prediction model."""

    def __init__(self):
        """Initialize the reporting pipeline."""
        self.settings = Settings()
        self.data_loader = DataLoader(settings=self.settings)
        self.reports_dir = self.settings.BASE_DIR / 'reports'
        self.reports_dir.mkdir(exist_ok=True)

        # Report paths
        self.month_tag = datetime.now().strftime('(%m-%y)')
        self.detailed_report_path = self.reports_dir / f'detailed_model_report_{self.month_tag}.md'
        self.benchmark_report_path = self.reports_dir / f'benchmark_report_{self.month_tag}.md'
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
                         Options: ['detailed', 'csv', 'all']
                         Note: 'benchmark' is deprecated - all benchmark metrics are now in detailed report
                         Default is ['all']

        Returns:
            Dictionary with report paths and status
        """
        if report_types is None:
            report_types = ['all']

        if 'all' in report_types:
            report_types = ['detailed', 'csv']  # Removed 'benchmark' - deprecated
            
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
            print("\n⚠️  WARNING: The 'benchmark' report is deprecated.")
            print("    All benchmark metrics are now included in the 'detailed' report.")
            print("    Generating benchmark report for backwards compatibility...\n")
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

        try:
            # Load full dataset using DataLoader
            data = self.data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=True)
            self.xdf = data['xdf']
            self.ydf = data['ydf']

            # Load model
            artifacts = self.data_loader.load_model_artifacts(include=['model'], verbose=True)
            self.model = artifacts['model']

            # Load metrics using FileIO
            metrics_path = self.settings.PROCESSED_VERSION_DIR / 'model_metrics.json'
            self.metrics = FileIO.load_json(metrics_path, verbose=True)

            if not self.model or self.metrics is None:
                return False

            return True

        except Exception as e:
            print(f"✗ Error loading model and data: {e}")
            return False
        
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
                
                # 1. Dataset Overview & Data Coverage (combined first section)
                try:
                    self._write_dataset_overview(f)
                except Exception as e:
                    f.write(f"Error writing dataset overview: {e}\n\n")

                # 2. Model Architecture
                try:
                    self._write_model_architecture(f)
                except Exception as e:
                    f.write(f"Error writing model architecture: {e}\n\n")

                # 3. Training Convergence
                try:
                    self._write_training_convergence(f)
                except Exception as e:
                    f.write(f"Error writing training convergence: {e}\n\n")

                # 4. Performance Metrics (includes naive baselines)
                try:
                    self._write_performance_metrics(f)
                except Exception as e:
                    f.write(f"Error writing performance metrics: {e}\n\n")

                # 5. Naive Baseline Estimators (within performance section)
                try:
                    self._write_baseline_estimators(f)
                except Exception as e:
                    f.write(f"Error writing baseline estimators: {e}\n\n")

                # 6. Cumulative Lift Chart
                try:
                    self._write_lift_chart(f)
                except Exception as e:
                    f.write(f"Error writing lift chart: {e}\n\n")

                # 7. Calibration Analysis (right after lift chart)
                try:
                    self._write_calibration_analysis(f)
                except Exception as e:
                    f.write(f"Error writing calibration analysis: {e}\n\n")

                # 8. Feature Analysis (before feature importance)
                try:
                    self._write_feature_analysis(f)
                except Exception as e:
                    f.write(f"Error writing feature analysis: {e}\n\n")

                # 9. Feature Importance (right after feature analysis)
                try:
                    self._write_feature_importance(f)
                except Exception as e:
                    f.write(f"Error writing feature importance: {e}\n\n")

                # 10. Cross-Validation Results
                try:
                    self._write_cv_results(f)
                except Exception as e:
                    f.write(f"Error writing cross-validation results: {e}\n\n")
                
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

                # Feature Win Rate Analysis
                try:
                    self._write_feature_win_rate_analysis(f)
                except Exception as e:
                    f.write(f"Error writing feature win rate analysis: {e}\n\n")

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
                    # Generate ASCII training chart (includes summary & analysis)
                    chart = generate_ascii_training_chart(
                        loss_history,
                        title="TRAINING LOSS CONVERGENCE"
                    )
                    f.write(chart)

                    # Additional metrics if available
                    additional_metrics = []
                    if hasattr(logistic_model, 'eta'):
                        eta = logistic_model.eta
                        if eta <= 0:
                            additional_metrics.append("  🚨 Learning rate is zero - no training occurred!")
                        elif eta < 0.001:
                            additional_metrics.append("  ⚠️  Very low learning rate - may need more epochs")
                        elif eta > 0.1:
                            additional_metrics.append("  ⚠️  High learning rate - may cause instability")
                        else:
                            additional_metrics.append("  ✅ Learning rate appears appropriate")

                    # Top 30% accuracy if available
                    if hasattr(logistic_model, 'top30_acc_history_') and logistic_model.top30_acc_history_:
                        top_acc_history = logistic_model.top30_acc_history_
                        additional_metrics.append(f"  📊 Final top-30% batch accuracy: {top_acc_history[-1]:.1%}")

                        # Check accuracy trend
                        if len(top_acc_history) >= 10:
                            early_acc = np.mean(top_acc_history[:5])
                            late_acc = np.mean(top_acc_history[-5:])
                            acc_improvement = late_acc - early_acc
                            if acc_improvement > 0.05:
                                additional_metrics.append("  ✅ Strong accuracy improvement during training")
                            elif acc_improvement > 0.01:
                                additional_metrics.append("  🟡 Moderate accuracy improvement during training")
                            else:
                                additional_metrics.append("  🔴 Limited accuracy improvement during training")

                    # Write additional metrics if any
                    if additional_metrics:
                        f.write("\n")
                        for metric in additional_metrics:
                            f.write(f"{metric}\n")
                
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
        binned_features = settings.get_binned_features()  # Use dynamic method
        binned_count = len(binned_features) * len(settings.BIN_LABELS)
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
        f.write(f"  Binned Features:      {len(binned_features)} × {len(settings.BIN_LABELS)} bins = {binned_count}\n")
        f.write(f"  Binary Features:      {binary_count}\n")
        f.write(f"  Bias Term:            {bias_count}\n\n")

        # Feature categories based on original feature types
        # Include both continuous and binned features in categorization (remove duplicates)
        all_features = list(set(FEATURE_CONTINUOUS + binned_features))
        categories = {
            'Player Stats': sorted([col for col in all_features if any(x in col for x in ['inexperience','disposal','fantasy'])]),
            'Team Metrics': sorted([col for col in all_features if 'team_' in col or 'advantage_count' in col]),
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
            data = self.data_loader.load_processed_data(include=['mdf', 'pldf'], verbose=False)
            matches_df = data['mdf']
            players_df = data['pldf']
            
            f.write(f"Total Matches:          {len(matches_df):,}\n")
            f.write(f"Unique Players:         {players_df['player_name'].nunique():,}\n")
            f.write(f"Player Records:         {len(players_df):,}\n")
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

                # 1. Continuous features (scaled)
                if self.settings.CONTINUOUS_FEATURES:
                    feature_names.extend(self.settings.CONTINUOUS_FEATURES)

                # 2. Binned features (now with ordinal encoding, not one-hot)
                # Use dynamic method to include z-scores if enabled
                binned_features = self.settings.get_binned_features()
                if binned_features:
                    feature_names.extend(binned_features)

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
                    print(f"Binned (ordinal): {len(binned_features) if binned_features else 0}")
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
            # Load cached predictions for test set
            from src.models.prediction_cache import PredictionCache
            prediction_cache = PredictionCache(self.settings)
            test_predictions = prediction_cache.load_cached_predictions(split='test')

            if not test_predictions.empty:
                # Extract predictions and actuals from cached format
                y_pred_proba = test_predictions['y_prob'].values
                y_test = test_predictions['y_true'].values
                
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

                # Add calibration method comparison if available
                if 'calibration' in self.metrics:
                    f.write("\n" + "-" * 60 + "\n")
                    f.write("CALIBRATION METHOD COMPARISON\n")
                    f.write("-" * 60 + "\n")

                    calib_metrics = self.metrics['calibration']

                    # Print comparison table header
                    f.write(f"\n{'Method':<20} {'ECE':<10} {'MCE':<10} {'Brier':<10} {'Log Loss':<10}\n")
                    f.write("-" * 60 + "\n")

                    # Print metrics for each method
                    for method in sorted(calib_metrics.keys()):
                        m = calib_metrics[method]
                        f.write(f"{method.title():<20} {m['ece']:<10.4f} {m['mce']:<10.4f} "
                               f"{m['brier']:<10.4f} {m['log_loss']:<10.4f}\n")

                    # Calculate improvements
                    if 'uncalibrated' in calib_metrics:
                        uncalib_ece = calib_metrics['uncalibrated']['ece']

                        f.write("\nCalibration Improvements (vs Uncalibrated):\n")
                        for method in calib_metrics.keys():
                            if method != 'uncalibrated':
                                calib_ece = calib_metrics[method]['ece']
                                improvement = (uncalib_ece - calib_ece) / uncalib_ece * 100

                                if improvement > 0:
                                    f.write(f"  {method.title()}: {improvement:+.1f}% reduction in ECE ✅\n")
                                else:
                                    f.write(f"  {method.title()}: {improvement:+.1f}% change in ECE\n")

                        # Recommend best method
                        best_method = min(
                            [m for m in calib_metrics.keys() if m != 'uncalibrated'],
                            key=lambda m: calib_metrics[m]['ece']
                        )
                        f.write(f"\nRecommended Method: {best_method.title()} "
                               f"(ECE: {calib_metrics[best_method]['ece']:.4f})\n")

                    f.write("\nCalibration Metrics Explained:\n")
                    f.write("  ECE (Expected Calibration Error): Average calibration error across bins (lower is better)\n")
                    f.write("  MCE (Maximum Calibration Error): Worst calibration error in any bin (lower is better)\n")
                    f.write("  Brier Score: Mean squared error of probability predictions (lower is better)\n")
                    f.write("  Log Loss: Negative log-likelihood (lower is better)\n")

            else:
                f.write("No test predictions available for calibration analysis.\n")
                f.write("Run training first to generate cached predictions.\n")

        except FileNotFoundError as e:
            f.write("No cached predictions found for calibration analysis.\n")
            f.write("Run training first to generate predictions.\n")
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
                tuning_results = FileIO.load_json(tuning_results_path, verbose=False)
                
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
        """Write combined dataset overview and data coverage section."""
        f.write("📊 DATASET OVERVIEW & COVERAGE\n")
        f.write("=" * 40 + "\n")

        # Load additional data for coverage analysis
        try:
            data = self.data_loader.load_processed_data(include=['mdf', 'pldf'], verbose=False)
            matches_df = data['mdf']
            players_df = data['pldf']

            # Full dataset statistics
            f.write("Full Dataset:\n")
            f.write(f"  Total Matches:          {len(matches_df):,}\n")
            f.write(f"  Unique Players:         {players_df['player_name'].nunique():,}\n")
            f.write(f"  Player Records:         {len(players_df):,}\n")

            # Year range
            if 'year' in matches_df.columns:
                f.write(f"  Year Range:             {matches_df['year'].min()}-{matches_df['year'].max()}\n")
        except Exception as e:
            f.write(f"Could not load full dataset info: {e}\n")

        # Test/Train split statistics
        try:
            from src.models.prediction_cache import PredictionCache
            prediction_cache = PredictionCache(self.settings)
            all_predictions = prediction_cache.load_cached_predictions()

            test_predictions = all_predictions[all_predictions['split'] == 'test']
            train_predictions = all_predictions[all_predictions['split'] == 'train']

            if not test_predictions.empty:
                y_test = test_predictions['y_true'].values

                f.write(f"\nTrain/Test Split:\n")
                f.write(f"  Training set:           {len(train_predictions):,} matches ({len(train_predictions)/len(all_predictions)*100:.1f}%)\n")
                f.write(f"  Test set:               {len(test_predictions):,} matches ({len(test_predictions)/len(all_predictions)*100:.1f}%)\n")
                f.write(f"  Test home wins:         {y_test.sum():,} ({y_test.mean():.1%})\n")
                f.write(f"  Test away wins:         {len(y_test) - y_test.sum():,} ({1 - y_test.mean():.1%})\n")
            else:
                f.write("\nTest predictions not available.\n")
        except Exception as e:
            f.write(f"\nCould not load test data: {e}\n")

        f.write("\n")

    def _train_simple_model(self):
        """
        Train simple models with bias + single feature for all available features.
        Returns the best model's metrics and feature name.
        """
        try:
            from sklearn.model_selection import train_test_split
            from src.models.logistic_model import LogisticModelL1
            from config import FEATURE_CONTINUOUS, FEATURE_BINARY

            # Load data
            data = self.data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=False)
            xdf = data['xdf']
            ydf = data['ydf']

            # Filter matches (same as training pipeline)
            xdf = xdf[xdf['mid'] > 300].reset_index(drop=True)
            ydf = ydf[ydf['mid'] > 300].reset_index(drop=True)

            y = ydf['home_team_won'].fillna(False).astype(int).values

            # Get all available features (continuous + binary)
            all_features = list(FEATURE_CONTINUOUS) + list(FEATURE_BINARY)

            # Try each feature individually
            results = []
            skipped_features = []

            for feature in all_features:
                if feature not in xdf.columns:
                    continue

                try:
                    # Coerce to numeric so np.exp is never called on object dtype values.
                    feature_series = pd.to_numeric(xdf[feature], errors='coerce').fillna(0.0)
                    X = feature_series.to_numpy(dtype=np.float64).reshape(-1, 1)
                    y_numeric = np.asarray(y, dtype=np.int64)

                    # Split using same random state as main model
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y_numeric, test_size=self.settings.TEST_SIZE,
                        random_state=self.settings.RANDOM_STATE, stratify=y_numeric
                    )

                    # Train simple logistic regression (just intercept + one feature)
                    simple_model = LogisticModelL1(
                        eta=self.settings.LEARNING_RATE,
                        batch_size=self.settings.BATCH_SIZE,
                        tau_max=self.settings.MAX_ITERATIONS,
                        l1=self.settings.L1_REGULARIZATION,
                        l2_intercept=self.settings.L2_INTERCEPT,
                        random_state=self.settings.RANDOM_STATE,
                        confidence_percentile=self.settings.CONFIDENCE_PERCENTILE
                    )

                    simple_model.fit(X_train, y_train)

                    # Evaluate on test set
                    y_pred = simple_model.predict(X_test)
                    y_proba = simple_model.predict_proba(X_test)

                    # Handle both 1D and 2D probability arrays
                    if y_proba.ndim == 1:
                        y_proba_home = y_proba
                    else:
                        y_proba_home = y_proba[:, 1]

                    # Calculate overall accuracy
                    accuracy = (y_pred == y_test).mean()

                    # Calculate top 30% accuracy
                    confidence = np.maximum(y_proba_home, 1 - y_proba_home)
                    top_30_threshold = np.percentile(confidence, 70)
                    top_30_mask = confidence >= top_30_threshold
                    top_30_accuracy = (y_pred[top_30_mask] == y_test[top_30_mask]).mean()

                    results.append({
                        'feature': feature,
                        'accuracy': accuracy,
                        'top_30_accuracy': top_30_accuracy
                    })
                except Exception as feature_error:
                    skipped_features.append((feature, str(feature_error)))
                    continue

            # Find best model by overall accuracy (primary), then top 30% accuracy (secondary)
            if not results:
                if skipped_features:
                    sample = ", ".join(f"{name}: {err}" for name, err in skipped_features[:3])
                    print(f"Warning: No simple baseline features trained successfully. Sample errors: {sample}")
                return None

            if skipped_features:
                print(
                    f"Warning: Skipped {len(skipped_features)} simple baseline feature(s) due to conversion/training errors."
                )

            best_result = max(results, key=lambda x: (x['accuracy'], x['top_30_accuracy']))

            return best_result

        except Exception as e:
            print(f"Warning: Could not train simple models: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _write_baseline_estimators(self, f):
        """Write baseline estimator comparison using test set data."""
        f.write("🎯 NAIVE BASELINE ESTIMATORS (Test Set)\n")
        f.write("=" * 40 + "\n")

        try:
            # Load cached predictions for test set
            from src.models.prediction_cache import PredictionCache
            prediction_cache = PredictionCache(self.settings)
            test_predictions = prediction_cache.load_cached_predictions(split='test')

            if not test_predictions.empty:
                y_test = test_predictions['y_true'].values
                home_win_rate = y_test.mean()

                baselines = {
                    'Always Home Wins': home_win_rate,
                    'Majority Class': max(home_win_rate, 1 - home_win_rate),
                    'Random Prediction': 0.5,
                    'Always Away Wins': 1 - home_win_rate
                }

                # Find best baseline
                best_baseline = max(baselines.items(), key=lambda x: x[1])

                for name, acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
                    marker = "👑" if name == best_baseline[0] else "  "
                    f.write(f"{marker} {name:20s}: {self._format_percentage(acc)}\n")

                # Add simple model benchmark
                f.write("\n")
                simple_model_metrics = self._train_simple_model()
                if simple_model_metrics:
                    best_feature = simple_model_metrics['feature']
                    f.write(f"📊 BEST SIMPLE MODEL (bias + {best_feature} only)\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"   Overall Accuracy : {self._format_percentage(simple_model_metrics['accuracy'])}\n")
                    f.write(f"   Top 30% Accuracy : {self._format_percentage(simple_model_metrics['top_30_accuracy'])}\n")

            else:
                f.write("Test predictions not available.\n")
        except Exception as e:
            f.write(f"Could not load test data: {e}\n")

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

        try:
            # Load cached predictions for test set
            from src.models.prediction_cache import PredictionCache
            prediction_cache = PredictionCache(self.settings)
            test_predictions = prediction_cache.load_cached_predictions(split='test')

            if not test_predictions.empty:
                # Extract data from cached format
                y_true = test_predictions['y_true'].values
                y_prob = test_predictions['y_prob'].values

                # Calculate cumulative accuracy
                accuracy, volumes, predicted_accuracy = self._calculate_cumulative_accuracy(y_true, y_prob)

                f.write("Top %  | Predicted  | Actual   | Lift | Volume  | Chart\n")
                f.write("-------|------------|----------|------|---------|" + "-" * 35 + "\n")

                # Display results
                max_acc = max(accuracy)
                chart_width = 30
                baseline_acc = y_true.mean() * 100

                for i in range(len(accuracy)):
                    percentile = (i + 1) * 10
                    acc = accuracy[i]
                    vol = volumes[i]
                    pred_acc = predicted_accuracy[i]
                    lift = acc / baseline_acc if baseline_acc > 0 else 1.0

                    # Create bar chart
                    bar_length = int((acc - 50) / (max_acc - 50) * chart_width) if max_acc > 50 else 0
                    bar_length = max(0, bar_length)
                    bar = "█" * bar_length

                    # Format accuracy with color coding
                    acc_str = self._format_percentage(acc/100, use_emoji=True)

                    f.write(f"{percentile:4d}%  | {pred_acc:5.1f}% | {acc_str:8s} | {lift:5.2f}x | {vol:7,} | {bar}\n")

                # Baseline reference
                f.write("-------|--------|----------|------|---------|" + "-" * 35 + "\n")
                f.write(f"Baseline (home wins): {baseline_acc:.1f}%\n")
                f.write(f"Overall model accuracy: {accuracy[-1]:.1f}%\n")
                f.write("Lift = actual accuracy / naive home-win baseline\n")
                f.write("NOTE: this lift table uses the TEST set cached predictions.\n")

                # Calculate lift
                if len(accuracy) >= 3:
                    top_10_lift = accuracy[0] / baseline_acc if baseline_acc > 0 else 1.0
                    top_30_lift = accuracy[2] / baseline_acc if baseline_acc > 0 else 1.0

                    f.write(f"\nLift Analysis:\n")
                    f.write(f"Top 10% lift: {top_10_lift:.2f}x over baseline\n")
                    f.write(f"Top 30% lift: {top_30_lift:.2f}x over baseline\n")
            else:
                f.write("No test predictions available. Run training to generate.\n")

        except FileNotFoundError:
            f.write("No cached predictions found. Run training first.\n")
        except Exception as e:
            f.write(f"Could not generate lift chart: {e}\n")
            
        f.write("\n")
        
    def _write_benchmark_summary_section(self, f):
        """Write benchmark summary section."""
        f.write("📋 SUMMARY\n")
        f.write("=" * 40 + "\n")
        
        if self.metrics and 'test_accuracy' in self.metrics:
            model_acc = self.metrics['test_accuracy']

            # Load cached predictions to get test set baseline
            try:
                from src.models.prediction_cache import PredictionCache
                prediction_cache = PredictionCache(self.settings)
                test_predictions = prediction_cache.load_cached_predictions(split='test')

                if not test_predictions.empty:
                    y_test = test_predictions['y_true'].values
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
                    f.write("Test predictions not available for baseline comparison.\n")
            except Exception as e:
                f.write(f"Error loading test data: {e}\n")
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

    def _write_feature_win_rate_analysis(self, f):
        """Write feature value win rate analysis section."""
        f.write("📊 FEATURE WIN RATE ANALYSIS\n")
        f.write("=" * 40 + "\n")
        f.write("Home team win rate by feature value\n\n")

        try:
            # Load data
            import pandas as pd
            import joblib
            xdf_path = self.settings.PROCESSED_VERSION_DIR / 'xdf.parquet'
            ydf_path = self.settings.PROCESSED_VERSION_DIR / 'ydf.parquet'
            imputer_path = self.settings.PROCESSED_VERSION_DIR / 'imputer.pkl'

            if not xdf_path.exists() or not ydf_path.exists():
                f.write("Data files not found. Run data processing first.\n\n")
                return

            xdf = pd.read_parquet(xdf_path)
            ydf = pd.read_parquet(ydf_path)

            # Apply imputation if available (to show data as model sees it)
            # Note: Skip imputation if the feature set has changed (e.g., z-scores added)
            # since the imputer was trained on a different feature set
            if imputer_path.exists():
                from config import FEATURE_BINARY, FEATURE_CONTINUOUS
                imputer = joblib.load(imputer_path)

                # Check if imputer's feature count matches our features
                # Imputer expects number of continuous features it was trained on
                continuous_cols = [col for col in FEATURE_CONTINUOUS if col in xdf.columns]

                # Only apply imputation if feature counts match
                if len(continuous_cols) == imputer.n_features_in_:
                    binary_cols = [col for col in xdf.columns if col in FEATURE_BINARY]
                    other_cols = [col for col in xdf.columns if col not in continuous_cols + binary_cols]

                    # Convert pandas NA to numpy NaN before imputation
                    xdf_continuous = xdf[continuous_cols].copy()
                    # Replace pandas NA with numpy NaN and ensure numeric dtype
                    xdf_continuous = xdf_continuous.apply(pd.to_numeric, errors='coerce')
                    xdf_values = xdf_continuous.astype(float).values
                    xdf_imputed = imputer.transform(xdf_values)
                    xdf_imputed_df = pd.DataFrame(
                        xdf_imputed,
                        columns=continuous_cols,
                        index=xdf.index
                    )
                    # Add back other columns (identifiers, binary, etc)
                    for col in other_cols + binary_cols:
                        xdf_imputed_df[col] = xdf[col]
                    xdf = xdf_imputed_df
                    f.write("Note: Feature values shown after imputation (as model sees them)\n\n")
                else:
                    f.write(f"Note: Imputation skipped - feature set changed (imputer trained on {imputer.n_features_in_} features, xdf has {len(xdf.columns)-2} features)\n\n")

            # Merge on rid and mid
            df = pd.merge(xdf, ydf[['rid', 'mid', 'home_team_won']], on=['rid', 'mid'])

            # Get feature list (excluding identifiers and binary travel)
            continuous_features = self.settings.CONTINUOUS_FEATURES
            binned_features = self.settings.get_binned_features()  # Use dynamic method

            # Analyze continuous features (binned into quartiles for display)
            f.write("CONTINUOUS FEATURES (by quartile)\n")
            f.write("-" * 70 + "\n")

            for feature in continuous_features:
                if feature not in df.columns:
                    continue

                f.write(f"\n{feature}:\n")

                # Skip features with all NaN values or insufficient data
                if df[feature].isna().all():
                    f.write("  Feature has no valid data (all NaN)\n")
                    continue

                non_na_data = df[feature].dropna()
                if len(non_na_data) < 4:
                    f.write(f"  Insufficient data (only {len(non_na_data)} non-NaN values)\n")
                    continue

                # Create quartile bins (dropna to avoid NA quartiles)
                try:
                    quartiles = non_na_data.quantile([0.25, 0.5, 0.75]).values
                    # Check if any quartile values are NaN
                    if any(pd.isna(q) for q in quartiles):
                        f.write("  Unable to calculate quartiles (NaN values)\n")
                        continue
                    bins = [-float('inf')] + [float(q) for q in quartiles] + [float('inf')]
                    labels = ['Q1 (Bottom 25%)', 'Q2', 'Q3', 'Q4 (Top 25%)']
                    df[f'{feature}_quartile'] = pd.cut(df[feature], bins=bins, labels=labels)
                except (ValueError, TypeError) as e:
                    f.write(f"  Unable to create quartiles: {e}\n")
                    continue

                # Calculate win rate for each quartile
                quartile_stats = df.groupby(f'{feature}_quartile', observed=True).agg({
                    'home_team_won': ['sum', 'count', 'mean']
                }).round(3)

                f.write(f"  {'Quartile':<20} | {'Count':>8} | {'Home Wins':>10} | {'Win Rate':>10}\n")
                f.write(f"  {'-'*20}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}\n")

                for quartile in labels:
                    try:
                        row = quartile_stats.loc[quartile]
                        count = int(row[('home_team_won', 'count')])
                        wins = int(row[('home_team_won', 'sum')])
                        win_rate = row[('home_team_won', 'mean')]
                        f.write(f"  {quartile:<20} | {count:>8} | {wins:>10} | {win_rate:>9.1%}\n")
                    except KeyError:
                        continue

            # Analyze binned features
            f.write("\n\nBINNED FEATURES (by bin range)\n")
            f.write("-" * 70 + "\n")

            # Load feature bins if quantile binning is enabled
            feature_bins = None
            if self.settings.BINNING_METHOD == 'quantile':
                import joblib
                bins_path = self.settings.PROCESSED_VERSION_DIR / 'feature_bins.pkl'
                if bins_path.exists():
                    feature_bins = joblib.load(bins_path)
                    f.write(f"\nUsing quantile-based bins (loaded from {bins_path.name})\n")
                else:
                    f.write(f"\n⚠️  Quantile binning enabled but feature_bins.pkl not found, using fixed bins\n")

            for feature in binned_features:
                if feature not in df.columns:
                    continue

                f.write(f"\n{feature}:\n")

                # Skip features with all NaN values
                if df[feature].isna().all():
                    f.write("  Feature has no valid data (all NaN)\n")
                    continue

                try:
                    # Determine which bins to use
                    if feature_bins and feature in feature_bins:
                        # Use feature-specific quantile bins
                        bins = feature_bins[feature]
                        n_bins = len(bins) - 1

                        # Create symmetric labels maintaining spacing from intended N_QUANTILE_BINS
                        # For N_QUANTILE_BINS=5: full labels = [-2, -1, 0, 1, 2]
                        # For 3 actual bins: pick evenly spaced labels = [-2, 0, 2]
                        intended_bins = self.settings.N_QUANTILE_BINS
                        intended_labels = list(range(-(intended_bins//2), (intended_bins//2) + 1))

                        if n_bins == intended_bins:
                            # No duplicates dropped, use full label set
                            labels = intended_labels
                        else:
                            # Duplicates dropped, pick evenly spaced labels from intended set
                            step = (len(intended_labels) - 1) / (n_bins - 1) if n_bins > 1 else 0
                            indices = [int(round(i * step)) for i in range(n_bins)]
                            labels = [intended_labels[idx] for idx in indices]

                        # Format bins, handling NaN values
                        formatted_bins = []
                        for b in bins:
                            if pd.isna(b):
                                formatted_bins.append('NaN')
                            elif isinstance(b, (int, float)):
                                formatted_bins.append(f'{float(b):.2f}')
                            else:
                                formatted_bins.append(str(b))
                        f.write(f"  Bins: {formatted_bins}\n")
                        f.write(f"  Labels: {labels} (ordinal encoding)\n")

                        # Apply binning
                        df[f'{feature}_bin'] = pd.cut(df[feature], bins=bins, labels=labels,
                                                      include_lowest=True)
                    else:
                        # Use fixed bins (legacy)
                        bins = self.settings.CUSTOM_BINS
                        labels = self.settings.BIN_LABELS

                        f.write(f"  Bins: {bins}\n")
                        df[f'{feature}_bin'] = pd.cut(df[feature], bins=bins, labels=labels)

                    # Group by bins and calculate stats
                    bin_stats = df.groupby(f'{feature}_bin', observed=True).agg({
                        'home_team_won': ['sum', 'count', 'mean']
                    }).round(3)
                except (ValueError, TypeError) as e:
                    f.write(f"  Unable to bin feature: {e}\n")
                    continue

                # Sort by bin label
                bin_stats = bin_stats.sort_index()

                f.write(f"  {'Bin':<15} | {'Count':>8} | {'Home Wins':>10} | {'Win Rate':>10}\n")
                f.write(f"  {'-'*15}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}\n")

                for bin_label in bin_stats.index:
                    row = bin_stats.loc[bin_label]
                    count = int(row[('home_team_won', 'count')])
                    wins = int(row[('home_team_won', 'sum')])
                    win_rate = row[('home_team_won', 'mean')]
                    f.write(f"  {str(bin_label):<15} | {count:>8} | {wins:>10} | {win_rate:>9.1%}\n")

            # Away team travel
            f.write("\n\nBINARY FEATURES\n")
            f.write("-" * 70 + "\n")
            f.write(f"\naway_team_travel:\n")

            if 'away_team_travel' in df.columns:
                travel_stats = df.groupby('away_team_travel').agg({
                    'home_team_won': ['sum', 'count', 'mean']
                }).round(3)

                f.write(f"  {'Value':<15} | {'Count':>8} | {'Home Wins':>10} | {'Win Rate':>10}\n")
                f.write(f"  {'-'*15}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}\n")

                for value in [False, True]:
                    if value in travel_stats.index:
                        row = travel_stats.loc[value]
                        count = int(row[('home_team_won', 'count')])
                        wins = int(row[('home_team_won', 'sum')])
                        win_rate = row[('home_team_won', 'mean')]
                        label = "Travel" if value else "No Travel"
                        f.write(f"  {label:<15} | {count:>8} | {wins:>10} | {win_rate:>9.1%}\n")

            f.write("\n")

        except Exception as e:
            f.write(f"Error generating feature win rate analysis: {e}\n\n")