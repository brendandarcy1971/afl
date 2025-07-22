"""Base model class for AFL predictions."""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseModel(ABC):
    """Abstract base class for all models."""
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model on data."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        pass
    
    def sigmoid(self, a: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        a = np.clip(a, -500, 500)
        return 1 / (1 + np.exp(-a))