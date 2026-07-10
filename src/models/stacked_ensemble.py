"""
Stacked Ensemble Model

Combines predictions from multiple base models using a meta-learner.
The meta-learner is trained on the base models' predictions to make final predictions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class StackedEnsemble:
    """
    Stacked ensemble that combines multiple models using a meta-learner.

    Architecture:
        Level 0 (Base Models):
            - Current model (differential features)
            - Feature-Derived BT (paired-comparison)

        Level 1 (Meta-Learner):
            - Logistic Regression trained on base model predictions
            - Features: [P_current, P_bt, |P_current - P_bt|, P_current × P_bt]

    The meta-learner learns to weight each model based on when it's reliable.
    """

    def __init__(
        self,
        base_models: Dict[str, object],
        meta_learner_C: float = 1.0,
        cv_folds: int = 5
    ):
        """
        Initialize stacked ensemble.

        Args:
            base_models: Dict of {model_name: model_object}
                        Each model must have predict_proba() method
            meta_learner_C: Regularization strength for meta-learner
            cv_folds: Number of CV folds for generating meta-features
        """
        self.base_models = base_models
        self.model_names = list(base_models.keys())
        self.meta_learner_C = meta_learner_C
        self.cv_folds = cv_folds

        # Meta-learner (LogisticRegression)
        self.meta_learner = LogisticRegression(
            C=meta_learner_C,
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        )

        # Training metadata
        self.meta_feature_names = []
        self.base_model_weights = {}

    def _create_meta_features(
        self,
        base_predictions: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Create meta-features from base model predictions.

        Meta-features capture:
        1. Raw predictions from each model
        2. Agreement/disagreement between models (absolute difference)
        3. Interaction terms (product of predictions)

        Args:
            base_predictions: Dict of {model_name: predictions array}

        Returns:
            Meta-features array of shape (n_samples, n_meta_features)
        """
        meta_features = []
        feature_names = []

        # Raw predictions
        for name, preds in base_predictions.items():
            meta_features.append(preds.reshape(-1, 1))
            feature_names.append(f'{name}_prob')

        # Pairwise differences (disagreement)
        model_list = list(base_predictions.keys())
        for i, name1 in enumerate(model_list):
            for name2 in model_list[i+1:]:
                diff = np.abs(base_predictions[name1] - base_predictions[name2])
                meta_features.append(diff.reshape(-1, 1))
                feature_names.append(f'|{name1}-{name2}|')

        # Pairwise products (interaction)
        for i, name1 in enumerate(model_list):
            for name2 in model_list[i+1:]:
                prod = base_predictions[name1] * base_predictions[name2]
                meta_features.append(prod.reshape(-1, 1))
                feature_names.append(f'{name1}×{name2}')

        self.meta_feature_names = feature_names

        return np.hstack(meta_features)

    def fit(
        self,
        X_train: Dict[str, any],
        y_train: np.ndarray,
        verbose: bool = True
    ):
        """
        Train stacked ensemble using cross-validation.

        CRITICAL: Uses out-of-fold predictions to train meta-learner.
        This prevents overfitting and ensures meta-learner sees predictions
        similar to what it will see at test time.

        Args:
            X_train: Dict of {model_name: model-specific training data}
                    Format depends on each model's input requirements
            y_train: Training labels (n_samples,)
            verbose: Print training progress

        Returns:
            self
        """
        n_samples = len(y_train)

        if verbose:
            print(f"\n{'='*60}")
            print(f"STACKED ENSEMBLE TRAINING")
            print(f"{'='*60}")
            print(f"  Base Models: {', '.join(self.model_names)}")
            print(f"  Training Samples: {n_samples:,}")
            print(f"  CV Folds: {self.cv_folds}")
            print(f"  Meta-Learner: LogisticRegression (C={self.meta_learner_C})")
            print()

        # Generate out-of-fold predictions for meta-learner training
        if verbose:
            print("Generating out-of-fold predictions...")

        oof_predictions = {name: np.zeros(n_samples) for name in self.model_names}

        # Use stratified k-fold to preserve class distribution
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(n_samples), y_train)):
            if verbose:
                print(f"  Fold {fold + 1}/{self.cv_folds}...")

            # For each base model, get predictions on validation fold
            for name, model in self.base_models.items():
                # Get model-specific validation data
                X_val = self._get_model_data(X_train[name], val_idx)

                # Predict on validation fold
                preds = self._predict_model(model, X_val, name)
                oof_predictions[name][val_idx] = preds

        # Create meta-features from out-of-fold predictions
        if verbose:
            print("\nCreating meta-features...")

        meta_X = self._create_meta_features(oof_predictions)

        if verbose:
            print(f"  Meta-features shape: {meta_X.shape}")
            print(f"  Features: {', '.join(self.meta_feature_names)}")

        # Train meta-learner
        if verbose:
            print("\nTraining meta-learner...")

        self.meta_learner.fit(meta_X, y_train)

        # Extract feature importance from meta-learner
        self.base_model_weights = {
            name: coef for name, coef in
            zip(self.meta_feature_names, self.meta_learner.coef_[0])
        }

        if verbose:
            print("\nMeta-Learner Feature Importance:")
            sorted_weights = sorted(
                self.base_model_weights.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )
            for feat, weight in sorted_weights:
                print(f"  {feat:<30} {weight:>10.4f}")

        return self

    def _get_model_data(self, X: any, indices: np.ndarray) -> any:
        """Extract subset of data by indices (handles different data formats)."""
        import pandas as pd

        if isinstance(X, dict):
            # X is dict of arrays (e.g., {'X_home': ..., 'X_away': ...})
            return {key: val[indices] for key, val in X.items()}
        elif isinstance(X, np.ndarray):
            return X[indices]
        elif isinstance(X, pd.DataFrame):
            return X.iloc[indices]
        else:
            raise ValueError(f"Unsupported data type: {type(X)}")

    def _predict_model(self, model: object, X: any, model_name: str) -> np.ndarray:
        """
        Get predictions from a model (handles different model interfaces).

        Args:
            model: Model object
            X: Input data (format depends on model)
            model_name: Name of model (for debugging)

        Returns:
            Predictions array
        """
        if hasattr(model, 'predict_proba_batch'):
            # Feature-Derived BT model
            if isinstance(X, dict):
                return model.predict_proba_batch(X['X_home'], X['X_away'])
            else:
                raise ValueError(f"{model_name} requires dict input")
        elif hasattr(model, 'predict_proba'):
            # Sklearn-style model
            probs = model.predict_proba(X)
            # Return probability of positive class
            if len(probs.shape) == 2:
                return probs[:, 1] if probs.shape[1] == 2 else probs[:, 0]
            else:
                return probs  # Already 1D
        else:
            raise ValueError(f"Model {model_name} has no predict_proba method")

    def predict_proba(
        self,
        X_test: Dict[str, any]
    ) -> np.ndarray:
        """
        Predict probabilities using stacked ensemble.

        Args:
            X_test: Dict of {model_name: model-specific test data}

        Returns:
            Ensemble predictions (n_samples,)
        """
        # Get predictions from each base model
        base_predictions = {}
        for name, model in self.base_models.items():
            X = X_test[name]
            base_predictions[name] = self._predict_model(model, X, name)

        # Create meta-features
        meta_X = self._create_meta_features(base_predictions)

        # Predict with meta-learner
        ensemble_probs = self.meta_learner.predict_proba(meta_X)
        return ensemble_probs[:, 1]  # Probability of positive class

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
        # Ensemble predictions
        ensemble_probs = self.predict_proba(X_test)
        ensemble_preds = (ensemble_probs > 0.5).astype(int)

        # Individual model predictions
        individual_results = {}
        for name, model in self.base_models.items():
            X = X_test[name]
            preds_proba = self._predict_model(model, X, name)
            preds = (preds_proba > 0.5).astype(int)

            acc = np.mean(preds == y_test)
            log_loss = -np.mean(
                y_test * np.log(preds_proba + 1e-10) +
                (1 - y_test) * np.log(1 - preds_proba + 1e-10)
            )

            individual_results[name] = {
                'accuracy': acc,
                'log_loss': log_loss,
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
            print(f"ENSEMBLE EVALUATION")
            print(f"{'='*60}")

            print(f"\nIndividual Model Performance:")
            for name, results in individual_results.items():
                print(f"  {name}:")
                print(f"    Accuracy:  {results['accuracy']:.1%}")
                print(f"    Log Loss:  {results['log_loss']:.4f}")

            print(f"\nStacked Ensemble Performance:")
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

        return {
            'ensemble_accuracy': ensemble_acc,
            'ensemble_log_loss': ensemble_log_loss,
            'top_10_accuracy': top_10_acc,
            'top_30_accuracy': top_30_acc,
            'individual_results': individual_results,
            'predictions': ensemble_probs
        }

    def __repr__(self):
        return (
            f"StackedEnsemble("
            f"base_models={self.model_names}, "
            f"cv_folds={self.cv_folds})"
        )
