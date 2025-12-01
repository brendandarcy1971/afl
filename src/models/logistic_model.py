"""Logistic regression model with L1 regularization."""

import numpy as np
from sklearn.metrics import log_loss as skl_log_loss
from typing import Optional

from .base_model import BaseModel


class LogisticModelL1(BaseModel):
    """Logistic regression with L1 regularization and custom training."""
    
    def __init__(self,
                 eta: float = 0.01,
                 batch_size: int = 32,
                 tau_max: int = 1000,
                 random_state: Optional[int] = None,
                 l1: float = 0.0,
                 l2_intercept: float = 0.01,
                 confidence_percentile: float = 0.2):
        self.eta = eta
        self.batch_size = batch_size
        self.tau_max = tau_max
        self.random_state = random_state
        self.l1 = l1
        self.l2_intercept = l2_intercept
        self.confidence_percentile = confidence_percentile
        self.coef_ = None
        self.loss_history_ = []
        self.top30_acc_history_ = []
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model using mini-batch gradient descent with L1 regularization."""
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        
        if self.coef_ is None:
            self.coef_ = np.zeros(n_features)
        
        # Ensure batch size doesn't exceed available samples
        effective_batch_size = min(self.batch_size, n_samples)
        
        self.top30_acc_history_ = []
        self.loss_history_ = []
        
        for t in range(1, self.tau_max + 1):
            # Sample batch
            batch_indices = rng.choice(n_samples, effective_batch_size, replace=False)
            X_batch = X[batch_indices]
            y_batch = y[batch_indices]
            
            # Forward pass
            predictions = self.sigmoid(np.dot(X_batch, self.coef_))
            
            # Select top k% most confident predictions for gradient
            confidence = np.abs(predictions - 0.5)
            top_k = max(1, int(effective_batch_size * self.confidence_percentile))
            top_indices = np.argsort(confidence)[-top_k:]
            
            # Gradient calculation on top-k
            X_top = X_batch[top_indices]
            y_top = y_batch[top_indices]
            pred_top = predictions[top_indices]
            errors = y_top - pred_top
            
            # Update weights
            grad = -np.dot(X_top.T, errors) / top_k

            # Apply L1 regularization to all coefficients EXCEPT intercept
            l1_grad = self.l1 * np.sign(self.coef_)
            l1_grad[0] = 0  # Don't apply L1 to intercept

            # Apply L2 regularization to intercept only (prevents unbounded growth)
            l2_grad = np.zeros_like(self.coef_)
            l2_grad[0] = self.l2_intercept * self.coef_[0]

            self.coef_ -= self.eta * (grad + l1_grad + l2_grad)
            
            # Track metrics
            full_preds = self.sigmoid(np.dot(X, self.coef_))
            clipped_preds = np.clip(full_preds, 1e-15, 1 - 1e-15)
            loss = skl_log_loss(y, clipped_preds)
            self.loss_history_.append(loss)
            
            # Top-k% accuracy on batch  
            confidence = np.abs(predictions - 0.5)
            top_k = max(1, int(effective_batch_size * 0.3))  # Keep 30% for accuracy tracking
            top_indices = np.argsort(confidence)[-top_k:]
            top_preds = (predictions[top_indices] >= 0.5).astype(int)
            top_true = y_batch[top_indices]
            top_acc = np.mean(top_preds == top_true)
            self.top30_acc_history_.append(top_acc)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.sigmoid(np.dot(X, self.coef_))
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make binary predictions."""
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)