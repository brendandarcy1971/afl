"""Utility functions for generating lift charts and accuracy analysis."""

import numpy as np
import pandas as pd


def calculate_cumulative_accuracy(y_true, y_prob, percentiles=10):
    """
    Calculate cumulative accuracy for lift chart.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_prob : array-like
        Predicted probabilities
    percentiles : int
        Number of percentiles to calculate
        
    Returns:
    --------
    accuracy : list
        Cumulative accuracy for each percentile
    volume : list
        Number of samples in each percentile
    avg_probs : list
        Average predicted probabilities for each percentile
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    sorted_indices = np.argsort(y_prob)[::-1]
    sorted_y_true = y_true[sorted_indices]
    sorted_y_prob = y_prob[sorted_indices]

    data_size = len(y_true)
    group_size = data_size // percentiles

    accuracy = []
    volume = []
    avg_probs = []

    for percentile in range(1, percentiles + 1):
        end_index = min(percentile * group_size, data_size)

        y_top = sorted_y_true[:end_index]
        prob_top = sorted_y_prob[:end_index]

        # Convert probs to predictions using 0.5 threshold
        y_pred = (prob_top >= 0.5).astype(int)

        acc = (y_top == y_pred).mean()
        accuracy.append(acc * 100)  # percent
        volume.append(len(y_top))
        
        # Calculate predicted accuracy: for each prediction, use the higher of prob or (1-prob)
        predicted_acc = np.where(prob_top >= 0.5, prob_top, 1 - prob_top).mean() * 100
        avg_probs.append(predicted_acc)

    return accuracy, volume, avg_probs


def generate_ascii_lift_chart(y_true, y_prob, percentiles=10):
    """
    Generate an ASCII lift chart showing cumulative accuracy by confidence percentile.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_prob : array-like
        Predicted probabilities
    percentiles : int
        Number of percentiles to calculate
        
    Returns:
    --------
    chart : str
        ASCII representation of the lift chart
    """
    accuracy, volumes, avg_probs = calculate_cumulative_accuracy(y_true, y_prob, percentiles)
    
    lines = []
    lines.append("\n📊 CUMULATIVE ACCURACY LIFT CHART")
    lines.append("=" * 80)
    lines.append("Top %  | Pr(Y)  | Actual | Lift | Volume  | Chart")
    lines.append("-------|--------|--------|------|---------|" + "-" * 35)
    
    # Calculate chart scale
    max_acc = max(accuracy)
    min_acc = min(accuracy)
    chart_width = 30
    baseline_acc = y_true.mean() * 100  # home win rate
    
    for i in range(percentiles):
        percentile = (i + 1) * (100 // percentiles)
        acc = accuracy[i]
        vol = volumes[i]
        avg_prob = avg_probs[i]
        lift = acc / baseline_acc if baseline_acc > 0 else 1.0
        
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
        
        lines.append(f"{percentile:4d}%  | {avg_prob:5.1f}% | {acc_str} | {lift:5.2f}x | {vol:7,} | {bar}")
    
    # Print baseline reference
    lines.append("-------|--------|--------|------|---------|" + "-" * 35)
    lines.append(f"Baseline (home wins): {baseline_acc:.1f}%")
    lines.append(f"Overall model accuracy: {accuracy[-1]:.1f}%")
    lines.append("Lift = actual accuracy / naive home-win baseline")
    
    # Calculate lift
    if percentiles >= 3:
        top_10_lift = accuracy[0] / baseline_acc if baseline_acc > 0 else 1.0
        top_30_lift = accuracy[2] / baseline_acc if baseline_acc > 0 else 1.0
        
        lines.append(f"\nLift Analysis:")
        lines.append(f"Top 10% lift: {top_10_lift:.2f}x over baseline")
        if percentiles >= 3:
            lines.append(f"Top 30% lift: {top_30_lift:.2f}x over baseline")
    
    return "\n".join(lines)


def calculate_confidence_metrics(y_true, y_prob, confidence_thresholds=[0.1, 0.3]):
    """
    Calculate accuracy metrics for different confidence thresholds.
    
    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_prob : array-like
        Predicted probabilities
    confidence_thresholds : list
        List of confidence thresholds (e.g., [0.1, 0.3] for top 10% and 30%)
        
    Returns:
    --------
    metrics : dict
        Dictionary with accuracy metrics for each threshold
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    
    # Sort by probability (descending)
    sorted_indices = np.argsort(y_prob)[::-1]
    sorted_y_true = y_true[sorted_indices]
    sorted_y_prob = y_prob[sorted_indices]
    
    metrics = {}
    
    for threshold in confidence_thresholds:
        n_samples = int(len(y_true) * threshold)
        if n_samples > 0:
            y_top = sorted_y_true[:n_samples]
            prob_top = sorted_y_prob[:n_samples]
            
            # Calculate accuracy
            y_pred = (prob_top >= 0.5).astype(int)
            accuracy = (y_top == y_pred).mean() * 100
            
            metrics[f'top_{int(threshold*100)}_percent_accuracy'] = accuracy
    
    return metrics