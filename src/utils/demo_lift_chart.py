"""Generate realistic demo data for lift charts that matches actual model performance."""

import numpy as np


def generate_realistic_demo_predictions(n_samples=1000, model_accuracy=0.564, 
                                      baseline_accuracy=0.571, top_10_accuracy=0.618,
                                      seed=42):
    """
    Generate demo predictions that match real model performance metrics.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    model_accuracy : float
        Overall model accuracy (should match actual model)
    baseline_accuracy : float
        Baseline accuracy (home win rate)
    top_10_accuracy : float
        Accuracy on top 10% most confident predictions
    seed : int
        Random seed for reproducibility
        
    Returns:
    --------
    y_true : array
        True binary labels
    y_prob : array
        Predicted probabilities
    """
    np.random.seed(seed)
    
    # Generate true labels based on baseline rate
    y_true = np.random.binomial(1, baseline_accuracy, n_samples)
    
    # Generate realistic probabilities that show:
    # 1. Some correlation with true labels (model has learned something)
    # 2. Varying confidence levels (some predictions more confident than others)
    # 3. Overall accuracy matching the model's performance
    
    # Start with base probabilities
    y_prob = np.zeros(n_samples)
    
    # For a model that's slightly worse than baseline, we need:
    # - Some good predictions (especially in high confidence)
    # - But also systematic errors that hurt overall performance
    
    for i in range(n_samples):
        # Generate confidence level for this prediction
        confidence = np.random.beta(2, 2)  # U-shaped: more extreme predictions
        
        if y_true[i] == 1:
            # True positive cases
            if np.random.random() < model_accuracy + 0.1:  # Slightly better than overall
                # Correct prediction - high probability
                y_prob[i] = 0.5 + confidence * 0.45
            else:
                # Incorrect prediction - low probability
                y_prob[i] = 0.5 - confidence * 0.35
        else:
            # True negative cases
            if np.random.random() < model_accuracy - 0.05:  # Slightly worse than overall
                # Correct prediction - low probability
                y_prob[i] = 0.5 - confidence * 0.45
            else:
                # Incorrect prediction - high probability
                y_prob[i] = 0.5 + confidence * 0.35
    
    # Add realistic noise
    y_prob += np.random.normal(0, 0.05, n_samples)
    y_prob = np.clip(y_prob, 0.01, 0.99)
    
    # Now we need to ensure high-confidence predictions are more accurate
    # Sort by distance from 0.5 (confidence)
    confidence_scores = np.abs(y_prob - 0.5)
    high_conf_indices = np.argsort(confidence_scores)[-int(n_samples * 0.1):]
    
    # Adjust high confidence predictions to be more accurate
    for idx in high_conf_indices:
        if np.random.random() < top_10_accuracy:
            # Make this prediction correct
            if y_true[idx] == 1:
                y_prob[idx] = max(0.55, y_prob[idx])
            else:
                y_prob[idx] = min(0.45, y_prob[idx])
    
    # Final shuffle to make it realistic
    shuffle_idx = np.random.permutation(n_samples)
    y_true = y_true[shuffle_idx]
    y_prob = y_prob[shuffle_idx]
    
    return y_true, y_prob