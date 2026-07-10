"""
Confidence-Weighted Ensemble

Combines predictions from multiple models by weighting based on confidence.
The model that's more confident about a prediction gets more weight for that specific prediction.

Example:
    Model A: 80% confidence (distance from 0.5 = 0.30)
    Model B: 60% confidence (distance from 0.5 = 0.10)

    Weight A = 0.30 / (0.30 + 0.10) = 0.75
    Weight B = 0.10 / (0.30 + 0.10) = 0.25

    Final = 0.75 × 0.80 + 0.25 × 0.60 = 0.75
"""

import numpy as np
from typing import Dict, List, Tuple


class ConfidenceWeightedEnsemble:
    """
    Ensemble that weights predictions by confidence.

    For each prediction, the model that's more certain (farther from 0.5)
    gets more weight. This is adaptive - the weighting changes per prediction.
    """

    def __init__(
        self,
        base_models: Dict[str, object],
        min_confidence: float = 0.01,
        confidence_cap: float = 0.45,
        use_log_confidence: bool = False
    ):
        """
        Initialize confidence-weighted ensemble.

        Args:
            base_models: Dict of {model_name: model_object}
            min_confidence: Minimum confidence to avoid division by zero
                           (default: 0.01 means predictions at 0.49-0.51 still get small weight)
            confidence_cap: Maximum confidence value to prevent single model dominance
                          (default: 0.45, so max confidence is 0.45 even for prob=0 or prob=1)
            use_log_confidence: If True, use log-odds based confidence instead of distance from 0.5
        """
        self.base_models = base_models
        self.model_names = list(base_models.keys())
        self.min_confidence = min_confidence
        self.confidence_cap = confidence_cap
        self.use_log_confidence = use_log_confidence

        # Statistics
        self.avg_weights = {name: 0.0 for name in self.model_names}
        self.n_predictions = 0

    def _compute_confidence(self, prob: float) -> float:
        """
        Compute confidence as distance from 0.5, with optional capping.

        Args:
            prob: Probability (0 to 1)

        Returns:
            Confidence (0 to confidence_cap, higher = more confident)
        """
        # Clip probability to avoid log(0) issues
        prob = np.clip(prob, 1e-10, 1 - 1e-10)

        if self.use_log_confidence:
            # Log-odds based confidence: log(p/(1-p))
            # Maps [0, 1] to [-inf, inf], then take absolute value
            log_odds = np.log(prob / (1 - prob))
            # Normalize to [0, 1] using tanh
            confidence = abs(np.tanh(log_odds / 4))  # /4 to smooth it out
        else:
            # Standard distance from 0.5
            confidence = abs(prob - 0.5)

        # Cap confidence to prevent single model dominance
        confidence = min(confidence, self.confidence_cap)

        return confidence

    def _compute_weights(
        self,
        confidences: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute weights based on confidences.

        Args:
            confidences: Dict of {model_name: confidence}

        Returns:
            Dict of {model_name: weight} where weights sum to 1.0
        """
        # Add minimum confidence to avoid division by zero
        adjusted_confidences = {
            name: max(conf, self.min_confidence)
            for name, conf in confidences.items()
        }

        # Normalize to sum to 1.0
        total = sum(adjusted_confidences.values())
        weights = {
            name: conf / total
            for name, conf in adjusted_confidences.items()
        }

        return weights

    def predict_proba(
        self,
        X_test: Dict[str, any],
        return_details: bool = False
    ) -> np.ndarray:
        """
        Predict probabilities using confidence-weighted ensemble.

        Args:
            X_test: Dict of {model_name: model-specific test data}
            return_details: If True, return (predictions, details_dict)

        Returns:
            Ensemble predictions (n_samples,)
            OR (predictions, details) if return_details=True
        """
        # Get predictions from each model
        base_predictions = {}
        for name, model in self.base_models.items():
            X = X_test[name]
            base_predictions[name] = self._predict_model(model, X, name)

        n_samples = len(list(base_predictions.values())[0])
        ensemble_preds = np.zeros(n_samples)

        # Track weights for statistics
        weight_sums = {name: 0.0 for name in self.model_names}

        # Details for each prediction
        if return_details:
            details = {
                'model_predictions': base_predictions,
                'model_confidences': {name: np.zeros(n_samples) for name in self.model_names},
                'model_weights': {name: np.zeros(n_samples) for name in self.model_names}
            }

        # For each sample, compute confidence-weighted prediction
        for i in range(n_samples):
            # Get predictions for this sample
            sample_preds = {name: preds[i] for name, preds in base_predictions.items()}

            # Compute confidences
            confidences = {
                name: self._compute_confidence(pred)
                for name, pred in sample_preds.items()
            }

            # Compute weights based on confidence
            weights = self._compute_weights(confidences)

            # Weighted average
            ensemble_pred = sum(
                weights[name] * sample_preds[name]
                for name in self.model_names
            )

            ensemble_preds[i] = ensemble_pred

            # Update statistics
            for name in self.model_names:
                weight_sums[name] += weights[name]

            # Store details if requested
            if return_details:
                for name in self.model_names:
                    details['model_confidences'][name][i] = confidences[name]
                    details['model_weights'][name][i] = weights[name]

        # Update average weights
        self.n_predictions += n_samples
        for name in self.model_names:
            self.avg_weights[name] = weight_sums[name] / n_samples

        if return_details:
            return ensemble_preds, details
        else:
            return ensemble_preds

    def _predict_model(self, model: object, X: any, model_name: str) -> np.ndarray:
        """Get predictions from a model."""
        import pandas as pd

        if hasattr(model, 'predict_proba_batch'):
            # Feature-Derived BT model
            if isinstance(X, dict):
                return model.predict_proba_batch(X['X_home'], X['X_away'])
            else:
                raise ValueError(f"{model_name} requires dict input")
        elif hasattr(model, 'predict_proba'):
            # Sklearn-style model (Pipeline)
            probs = model.predict_proba(X)
            # Return probability of positive class
            if len(probs.shape) == 2:
                return probs[:, 1] if probs.shape[1] == 2 else probs[:, 0]
            else:
                return probs  # Already 1D
        else:
            raise ValueError(f"Model {model_name} has no predict_proba method")

    def evaluate(
        self,
        X_test: Dict[str, any],
        y_test: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate ensemble and individual models.

        Args:
            X_test: Test data for each model
            y_test: Test labels
            verbose: Print evaluation results

        Returns:
            Dict of metrics
        """
        # Get ensemble predictions with details
        ensemble_probs, details = self.predict_proba(X_test, return_details=True)
        ensemble_preds = (ensemble_probs > 0.5).astype(int)

        # Individual model performance
        individual_results = {}
        for name, preds_proba in details['model_predictions'].items():
            preds = (preds_proba > 0.5).astype(int)

            acc = np.mean(preds == y_test)
            log_loss = -np.mean(
                y_test * np.log(preds_proba + 1e-10) +
                (1 - y_test) * np.log(1 - preds_proba + 1e-10)
            )

            individual_results[name] = {
                'accuracy': acc,
                'log_loss': log_loss,
                'avg_weight': self.avg_weights[name],
                'predictions': preds_proba
            }

        # Ensemble metrics
        ensemble_acc = np.mean(ensemble_preds == y_test)
        ensemble_log_loss = -np.mean(
            y_test * np.log(ensemble_probs + 1e-10) +
            (1 - y_test) * np.log(1 - ensemble_probs + 1e-10)
        )

        # High confidence predictions
        top_10_idx = np.argsort(np.abs(ensemble_probs - 0.5))[-int(0.1*len(y_test)):]
        top_30_idx = np.argsort(np.abs(ensemble_probs - 0.5))[-int(0.3*len(y_test)):]

        top_10_acc = np.mean(ensemble_preds[top_10_idx] == y_test[top_10_idx])
        top_30_acc = np.mean(ensemble_preds[top_30_idx] == y_test[top_30_idx])

        if verbose:
            print(f"\n{'='*60}")
            print(f"CONFIDENCE-WEIGHTED ENSEMBLE EVALUATION")
            print(f"{'='*60}")

            print(f"\nIndividual Model Performance:")
            for name, results in individual_results.items():
                print(f"  {name}:")
                print(f"    Accuracy:    {results['accuracy']:.1%}")
                print(f"    Log Loss:    {results['log_loss']:.4f}")
                print(f"    Avg Weight:  {results['avg_weight']:.1%}")

            print(f"\nConfidence-Weighted Ensemble:")
            print(f"  Accuracy:  {ensemble_acc:.1%}")
            print(f"  Log Loss:  {ensemble_log_loss:.4f}")

            # Find best individual model
            best_model = max(individual_results.items(), key=lambda x: x[1]['accuracy'])
            improvement = ensemble_acc - best_model[1]['accuracy']

            print(f"\nImprovement over Best Individual ({best_model[0]}):")
            print(f"  Accuracy: {improvement*100:+.2f} percentage points")

            print(f"\nHigh Confidence Predictions:")
            print(f"  Top 10% Accuracy: {top_10_acc:.1%}")
            print(f"  Top 30% Accuracy: {top_30_acc:.1%}")

            # Show example of adaptive weighting
            print(f"\nAdaptive Weighting Examples:")
            print(f"  When models agree (both confident):")
            print(f"    Both get ~50% weight")
            print(f"  When models disagree:")
            print(f"    More confident model gets higher weight")

            # Find examples where weights differ significantly
            weight_diffs = np.abs(
                details['model_weights'][self.model_names[0]] -
                details['model_weights'][self.model_names[1]]
            )
            high_diff_idx = np.argsort(weight_diffs)[-3:]

            print(f"\n  Top 3 cases with largest weight difference:")
            for idx in high_diff_idx:
                print(f"    Sample {idx}:")
                for name in self.model_names:
                    pred = details['model_predictions'][name][idx]
                    conf = details['model_confidences'][name][idx]
                    weight = details['model_weights'][name][idx]
                    print(f"      {name:15s}: P={pred:.3f} (conf={conf:.3f}) → weight={weight:.1%}")
                print(f"      Ensemble: P={ensemble_probs[idx]:.3f}")

        return {
            'ensemble_accuracy': ensemble_acc,
            'ensemble_log_loss': ensemble_log_loss,
            'top_10_accuracy': top_10_acc,
            'top_30_accuracy': top_30_acc,
            'individual_results': individual_results,
            'predictions': ensemble_probs,
            'details': details
        }

    def __repr__(self):
        return (
            f"ConfidenceWeightedEnsemble("
            f"models={self.model_names}, "
            f"avg_weights={self.avg_weights})"
        )
