"""Model utility functions and evaluation metrics."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, log_loss
from typing import Dict, List, Tuple, Any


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