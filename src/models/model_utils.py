"""Model utility functions and evaluation metrics."""

import numpy as np
from sklearn.metrics import accuracy_score, log_loss
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
from scipy import stats
from typing import Dict, List, Tuple, Any, Optional


class ModelEvaluator:
    """Evaluate model performance with various metrics."""
    
    def calculate_cumulative_accuracy(self, 
                                    y_true: np.ndarray, 
                                    y_prob: np.ndarray, 
                                    percentiles: int = 10) -> Tuple[List[float], List[int]]:
        """Calculate cumulative accuracy by confidence percentiles."""
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Sort by predicted probability (descending)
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
    
    def plot_accuracy_chart(self, 
                          y_true: np.ndarray, 
                          y_prob: np.ndarray, 
                          save_path: str = None,
                          percentiles: int = 10) -> None:
        """Plot cumulative accuracy chart with volume."""
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available, skipping chart generation")
            return
            
        accuracy_values, volumes = self.calculate_cumulative_accuracy(y_true, y_prob, percentiles)
        percentiles_range = np.arange(1, percentiles + 1) * (100 / percentiles)
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Line chart for accuracy
        ax1.plot(percentiles_range, accuracy_values, marker='o', linestyle='-', 
                color='blue', label='Accuracy')
        ax1.set_ylabel('Accuracy (%)', color='blue')
        ax1.set_xlabel('Top Percentile (%)')
        ax1.set_ylim(0, 100)
        ax1.grid(True)
        
        # Bar chart for volume
        ax2 = ax1.twinx()
        ax2.bar(percentiles_range, volumes, width=100/percentiles * 0.7, 
               color='gray', alpha=0.3, label='Volume')
        ax2.set_ylabel('Volume', color='gray')
        
        # Combine legends
        lines, labels = ax1.get_legend_handles_labels()
        bars, bar_labels = ax2.get_legend_handles_labels()
        ax1.legend(lines + bars, labels + bar_labels, loc='upper right')
        
        plt.title('Cumulative Accuracy Chart with Volume (Percentiles)')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.close()
    
    def evaluate(self, 
                model: Any, 
                X_test: np.ndarray, 
                y_test: np.ndarray,
                X_train: np.ndarray = None,
                y_train: np.ndarray = None) -> Dict[str, float]:
        """Comprehensive model evaluation."""
        # Test predictions
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)
        
        test_acc = accuracy_score(y_test, y_test_pred)
        test_loss = log_loss(y_test, y_test_proba)
        
        metrics = {
            'test_accuracy': float(test_acc),
            'test_log_loss': float(test_loss),
        }
        
        # Train metrics if provided
        if X_train is not None and y_train is not None:
            y_train_pred = model.predict(X_train)
            y_train_proba = model.predict_proba(X_train)
            
            train_acc = accuracy_score(y_train, y_train_pred)
            train_loss = log_loss(y_train, y_train_proba)
            
            metrics.update({
                'train_accuracy': float(train_acc),
                'train_log_loss': float(train_loss),
            })
        
        # Top percentile accuracies
        accuracies, _ = self.calculate_cumulative_accuracy(y_test, y_test_proba)
        metrics['top_10_percent_accuracy'] = float(accuracies[0])
        metrics['top_30_percent_accuracy'] = float(accuracies[2]) if len(accuracies) > 2 else None
        
        # Print summary
        print(f"\nModel Performance:")
        print(f"Test Accuracy: {test_acc:.4f}")
        print(f"Test Log Loss: {test_loss:.4f}")
        if 'train_accuracy' in metrics:
            print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
            print(f"Train Log Loss: {metrics['train_log_loss']:.4f}")
        print(f"Top 10% Accuracy: {metrics['top_10_percent_accuracy']:.2f}%")
        if metrics['top_30_percent_accuracy']:
            print(f"Top 30% Accuracy: {metrics['top_30_percent_accuracy']:.2f}%")
        
        return metrics
    
    def evaluate_cv_results(self, cv_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate cross-validation results with statistical analysis.
        
        Args:
            cv_results: Results from CrossValidationPipeline
            
        Returns:
            Dictionary with statistical analysis of CV results
        """
        fold_results = cv_results.get('fold_results', [])
        if not fold_results:
            return {}
        
        # Extract metrics for analysis
        metrics = ['val_accuracy', 'val_log_loss', 'top_10_percent_accuracy', 'top_30_percent_accuracy']
        analysis = {}
        
        for metric in metrics:
            scores = [fold[metric] for fold in fold_results if metric in fold]
            if not scores:
                continue
                
            # Basic statistics
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            
            # Statistical tests
            # Test for normality
            _, normality_p = stats.shapiro(scores) if len(scores) >= 3 else (None, None)
            
            # Confidence interval (assuming normal distribution)
            confidence_interval = stats.t.interval(
                0.95, len(scores) - 1, loc=mean_score, scale=stats.sem(scores)
            ) if len(scores) > 1 else (mean_score, mean_score)
            
            analysis[metric] = {
                'mean': float(mean_score),
                'std': float(std_score),
                'cv_coefficient': float(std_score / (mean_score + 1e-10)),
                'min': float(np.min(scores)),
                'max': float(np.max(scores)),
                'range': float(np.max(scores) - np.min(scores)),
                'confidence_interval': [float(ci) for ci in confidence_interval],
                'normality_p_value': float(normality_p) if normality_p else None,
                'is_normal': bool(normality_p > 0.05) if normality_p else None
            }
        
        # Overall model stability
        cv_coefficients = [analysis[m]['cv_coefficient'] for m in analysis.keys()]
        stability_score = 1.0 - np.mean(cv_coefficients)  # Higher = more stable
        
        analysis['overall_stability'] = {
            'stability_score': float(stability_score),
            'mean_cv_coefficient': float(np.mean(cv_coefficients)),
            'interpretation': self._interpret_stability(stability_score)
        }
        
        return analysis
    
    def _interpret_stability(self, stability_score: float) -> str:
        """Interpret stability score into human-readable format."""
        if stability_score >= 0.8:
            return "Very Stable"
        elif stability_score >= 0.6:
            return "Stable"
        elif stability_score >= 0.4:
            return "Moderately Stable"
        elif stability_score >= 0.2:
            return "Unstable"
        else:
            return "Very Unstable"
    
    def compare_cv_vs_single_split(self, cv_results: Dict[str, Any], 
                                  single_split_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare cross-validation results with single train/test split.
        
        Args:
            cv_results: Results from CrossValidationPipeline
            single_split_results: Results from single train/test split
            
        Returns:
            Dictionary with comparison analysis
        """
        comparison = {}
        
        # Metrics to compare
        cv_stats = cv_results.get('cv_statistics', {})
        metrics_map = {
            'test_accuracy': 'val_accuracy',
            'test_log_loss': 'val_log_loss',
            'top_10_percent_accuracy': 'top_10_percent_accuracy',
            'top_30_percent_accuracy': 'top_30_percent_accuracy'
        }
        
        for single_metric, cv_metric in metrics_map.items():
            if single_metric in single_split_results and cv_metric in cv_stats:
                single_value = single_split_results[single_metric]
                cv_mean = cv_stats[cv_metric]['mean']
                cv_std = cv_stats[cv_metric]['std']
                
                # Calculate z-score of single split relative to CV distribution
                z_score = (single_value - cv_mean) / (cv_std + 1e-10)
                
                comparison[single_metric] = {
                    'single_split_value': float(single_value),
                    'cv_mean': float(cv_mean),
                    'cv_std': float(cv_std),
                    'difference': float(single_value - cv_mean),
                    'z_score': float(z_score),
                    'within_1_std': bool(abs(z_score) <= 1.0),
                    'within_2_std': bool(abs(z_score) <= 2.0),
                    'interpretation': self._interpret_z_score(z_score)
                }
        
        return comparison
    
    def _interpret_z_score(self, z_score: float) -> str:
        """Interpret z-score for single split vs CV comparison."""
        abs_z = abs(z_score)
        if abs_z <= 1.0:
            return "Within expected range"
        elif abs_z <= 2.0:
            return "Slightly outside expected range"
        else:
            return "Significantly outside expected range"
    
    def statistical_significance_test(self, scores1: List[float], 
                                    scores2: List[float]) -> Dict[str, Any]:
        """
        Test statistical significance between two sets of scores.
        
        Args:
            scores1: First set of scores
            scores2: Second set of scores
            
        Returns:
            Dictionary with statistical test results
        """
        # Perform t-test
        t_stat, t_p_value = stats.ttest_ind(scores1, scores2)
        
        # Perform Mann-Whitney U test (non-parametric)
        try:
            u_stat, u_p_value = stats.mannwhitneyu(scores1, scores2, alternative='two-sided')
        except ValueError:
            u_stat, u_p_value = None, None
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(scores1) - 1) * np.var(scores1) + 
                             (len(scores2) - 1) * np.var(scores2)) / 
                            (len(scores1) + len(scores2) - 2))
        cohens_d = (np.mean(scores1) - np.mean(scores2)) / pooled_std
        
        return {
            't_statistic': float(t_stat),
            't_p_value': float(t_p_value),
            'u_statistic': float(u_stat) if u_stat else None,
            'u_p_value': float(u_p_value) if u_p_value else None,
            'cohens_d': float(cohens_d),
            'effect_size_interpretation': self._interpret_effect_size(abs(cohens_d)),
            'significant_at_05': bool(t_p_value < 0.05),
            'significant_at_01': bool(t_p_value < 0.01)
        }
    
    def _interpret_effect_size(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        if cohens_d < 0.2:
            return "Negligible"
        elif cohens_d < 0.5:
            return "Small"
        elif cohens_d < 0.8:
            return "Medium"
        else:
            return "Large"
    
    def generate_cv_performance_summary(self, cv_results: Dict[str, Any]) -> str:
        """
        Generate a text summary of CV performance.
        
        Args:
            cv_results: Results from CrossValidationPipeline
            
        Returns:
            String with performance summary
        """
        if not cv_results:
            return "No CV results available"
        
        cv_stats = cv_results.get('cv_statistics', {})
        stability = cv_results.get('feature_stability', {}).get('overall_stability', {})
        
        summary = f"Cross-Validation Summary ({cv_results.get('cv_type', 'unknown')} CV):\n"
        summary += f"Number of folds: {cv_results.get('n_folds', 'unknown')}\n\n"
        
        # Performance metrics
        if 'val_accuracy' in cv_stats:
            acc = cv_stats['val_accuracy']
            summary += f"Validation Accuracy: {acc['mean']:.4f} ± {acc['std']:.4f}\n"
            summary += f"  Range: [{acc['min']:.4f}, {acc['max']:.4f}]\n"
            summary += f"  95% CI: [{acc['confidence_interval_lower']:.4f}, {acc['confidence_interval_upper']:.4f}]\n\n"
        
        if 'val_log_loss' in cv_stats:
            loss = cv_stats['val_log_loss']
            summary += f"Validation Log Loss: {loss['mean']:.4f} ± {loss['std']:.4f}\n"
            summary += f"  Range: [{loss['min']:.4f}, {loss['max']:.4f}]\n\n"
        
        if 'top_10_percent_accuracy' in cv_stats:
            top10 = cv_stats['top_10_percent_accuracy']
            summary += f"Top 10% Accuracy: {top10['mean']:.2f}% ± {top10['std']:.2f}%\n"
        
        # Feature stability
        if stability:
            summary += f"\nFeature Stability: {stability.get('mean_cv_coefficient', 0):.4f}\n"
            summary += f"Stable Features: {stability.get('stable_features', 0)}\n"
            summary += f"Unstable Features: {stability.get('unstable_features', 0)}\n"
        
        return summary