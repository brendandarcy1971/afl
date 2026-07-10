"""
Feature-Derived Bradley-Terry Model

Bradley-Terry model where team strength is explicitly derived from observable features.
This solves the identification problem by making team strength = f(features).
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class FeatureDerivedBT:
    """
    Bradley-Terry model with feature-derived team strengths.

    Model Structure:
        s_i = w·x_i + b  (team strength from features)
        P(home wins) = sigmoid(s_home - s_away + H)

    This enforces that features consistently measure team quality across all teams.
    """

    def __init__(
        self,
        feature_names: List[str],
        learning_rate: float = 0.01,
        l2_regularization: float = 0.01,
        max_iterations: int = 1000,
        batch_size: int = 128,
        convergence_threshold: float = 1e-4,
        patience: int = 10
    ):
        """
        Initialize Feature-Derived Bradley-Terry model.

        Args:
            feature_names: Names of features used to compute team strength
                          (e.g., ['fantasy6', 'disposal6', 'team_won', ...])
            learning_rate: Gradient descent step size
            l2_regularization: L2 penalty strength for regularization
            max_iterations: Maximum training iterations
            batch_size: Mini-batch size for gradient descent
            convergence_threshold: Stop if loss improvement < threshold
            patience: Number of iterations to wait before early stopping
        """
        self.feature_names = feature_names
        self.n_features = len(feature_names)

        # Learnable parameters
        self.feature_weights = np.zeros(self.n_features)  # w: maps features → strength
        self.bias = 0.0  # b: intercept term
        self.home_advantage = 0.15  # H: home advantage parameter

        # Training hyperparameters
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization
        self.max_iterations = max_iterations
        self.batch_size = batch_size
        self.convergence_threshold = convergence_threshold
        self.patience = patience

        # Training history
        self.loss_history = []
        self.accuracy_history = []
        self.best_loss = float('inf')
        self.best_weights = None
        self.best_iteration = 0

    def compute_team_strength(self, team_features: np.ndarray) -> float:
        """
        Compute team strength from features.

        Args:
            team_features: Feature vector [fantasy6, disposal6, ...]
                          Shape: (n_features,)

        Returns:
            Team strength (scalar)

        Example:
            features = [1847.5, 412.8, 6.8, ...]  # Collingwood
            strength = 1.856
        """
        s = np.dot(self.feature_weights, team_features) + self.bias
        return s

    def compute_strength_contribution(
        self,
        team_features: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute per-feature contribution to team strength.

        Args:
            team_features: Feature vector

        Returns:
            Dict mapping feature names to their strength contributions

        Example:
            {
                'fantasy6': +2.217,
                'disposal6': +0.206,
                'team_won': +0.128,
                ...
            }
        """
        contributions = {}
        for i, name in enumerate(self.feature_names):
            contribution = self.feature_weights[i] * team_features[i]
            contributions[name] = contribution
        contributions['bias'] = self.bias
        return contributions

    def predict_proba(
        self,
        home_features: np.ndarray,
        away_features: np.ndarray
    ) -> float:
        """
        Predict P(home team wins).

        Args:
            home_features: Home team feature vector
            away_features: Away team feature vector

        Returns:
            Probability of home win

        Example:
            home = [1847.5, 412.8, ...]  # Collingwood
            away = [1592.3, 395.2, ...]  # Carlton
            prob = 0.682  # 68.2% chance Collingwood wins
        """
        # Compute team strengths
        s_home = self.compute_team_strength(home_features)
        s_away = self.compute_team_strength(away_features)

        # Bradley-Terry logit
        logit = (s_home - s_away) + self.home_advantage

        # Convert to probability
        prob = self._sigmoid(logit)
        return prob

    def predict_proba_batch(
        self,
        X_home: np.ndarray,
        X_away: np.ndarray
    ) -> np.ndarray:
        """
        Batch prediction for efficiency.

        Args:
            X_home: Home team features, shape (n_samples, n_features)
            X_away: Away team features, shape (n_samples, n_features)

        Returns:
            Probabilities, shape (n_samples,)
        """
        # Compute strengths for all samples
        s_home = np.dot(X_home, self.feature_weights) + self.bias
        s_away = np.dot(X_away, self.feature_weights) + self.bias

        # Bradley-Terry logits
        logits = (s_home - s_away) + self.home_advantage

        # Convert to probabilities
        probs = self._sigmoid(logits)
        return probs

    def fit(
        self,
        X_home: np.ndarray,
        X_away: np.ndarray,
        y: np.ndarray,
        verbose: bool = True
    ):
        """
        Train model via mini-batch gradient descent.

        Args:
            X_home: Home team features, shape (n_samples, n_features)
            X_away: Away team features, shape (n_samples, n_features)
            y: Binary outcomes (1=home win, 0=away win), shape (n_samples,)
            verbose: Print training progress

        Returns:
            self (for method chaining)
        """
        n_samples = len(y)

        if verbose:
            print(f"\n{'='*60}")
            print(f"TRAINING FEATURE-DERIVED BRADLEY-TERRY MODEL")
            print(f"{'='*60}")
            print(f"  Samples: {n_samples:,}")
            print(f"  Features: {self.n_features}")
            print(f"  Learning Rate: {self.learning_rate}")
            print(f"  Batch Size: {self.batch_size}")
            print(f"  Max Iterations: {self.max_iterations:,}")
            print(f"  L2 Regularization: {self.l2_regularization}")
            print()

        patience_counter = 0

        for iteration in range(self.max_iterations):
            # Sample mini-batch
            batch_indices = np.random.choice(
                n_samples,
                size=min(self.batch_size, n_samples),
                replace=False
            )

            X_home_batch = X_home[batch_indices]
            X_away_batch = X_away[batch_indices]
            y_batch = y[batch_indices]

            # Compute predictions
            probs = self.predict_proba_batch(X_home_batch, X_away_batch)

            # Compute error: (prediction - truth)
            errors = probs - y_batch

            # Compute gradients
            # ∂L/∂w = mean[(p - y) × (x_home - x_away)] + λ·w
            feature_gradient = np.mean(
                errors[:, None] * (X_home_batch - X_away_batch),
                axis=0
            )
            feature_gradient += self.l2_regularization * self.feature_weights

            # ∂L/∂b = mean[(p - y)]
            bias_gradient = np.mean(errors)

            # ∂L/∂H = mean[(p - y)]
            home_advantage_gradient = np.mean(errors)

            # Update parameters
            self.feature_weights -= self.learning_rate * feature_gradient
            self.bias -= self.learning_rate * bias_gradient
            self.home_advantage -= self.learning_rate * home_advantage_gradient

            # Compute loss for monitoring
            if iteration % 100 == 0 or iteration == self.max_iterations - 1:
                loss = self._compute_loss(X_home, X_away, y)
                train_probs = self.predict_proba_batch(X_home, X_away)
                train_accuracy = np.mean((train_probs > 0.5) == y)

                self.loss_history.append(loss)
                self.accuracy_history.append(train_accuracy)

                # Early stopping check
                if loss < self.best_loss - self.convergence_threshold:
                    self.best_loss = loss
                    self.best_weights = {
                        'feature_weights': self.feature_weights.copy(),
                        'bias': self.bias,
                        'home_advantage': self.home_advantage
                    }
                    self.best_iteration = iteration
                    patience_counter = 0
                else:
                    patience_counter += 1

                if verbose:
                    status = "🟢" if patience_counter == 0 else "🟡"
                    print(f"  Iter {iteration:5,d} | Loss: {loss:.6f} | "
                          f"Acc: {train_accuracy:.1%} | {status}")

                # Early stopping
                if patience_counter >= self.patience:
                    if verbose:
                        print(f"\n  Early stopping at iteration {iteration}")
                        print(f"  Best loss: {self.best_loss:.6f} at iteration {self.best_iteration}")
                    break

        # Restore best weights
        if self.best_weights is not None:
            self.feature_weights = self.best_weights['feature_weights']
            self.bias = self.best_weights['bias']
            self.home_advantage = self.best_weights['home_advantage']

        if verbose:
            print(f"\n{'='*60}")
            print(f"TRAINING COMPLETE")
            print(f"{'='*60}")
            print(f"  Final Loss: {self.best_loss:.6f}")
            print(f"  Best Iteration: {self.best_iteration:,}")
            print(f"  Home Advantage: {self.home_advantage:+.4f}")
            print()

        return self

    def _compute_loss(
        self,
        X_home: np.ndarray,
        X_away: np.ndarray,
        y: np.ndarray
    ) -> float:
        """Compute cross-entropy loss with L2 regularization."""
        probs = self.predict_proba_batch(X_home, X_away)

        # Cross-entropy
        loss = -np.mean(
            y * np.log(probs + 1e-10) +
            (1 - y) * np.log(1 - probs + 1e-10)
        )

        # Add L2 regularization
        loss += 0.5 * self.l2_regularization * np.sum(self.feature_weights**2)

        return loss

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance (weight magnitudes).

        Returns:
            Dict mapping feature names to weights

        Example:
            {
                'fantasy6': +0.0012,
                'disposal6': +0.0005,
                'team_won': +0.0189,
                ...
            }
        """
        importance = {
            name: weight
            for name, weight in zip(self.feature_names, self.feature_weights)
        }
        importance['bias'] = self.bias
        importance['home_advantage'] = self.home_advantage
        return importance

    def compute_all_team_strengths(
        self,
        team_features_dict: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute strengths for all teams.

        Args:
            team_features_dict: Dict mapping team names to feature vectors
                Example: {'Collingwood': [1847.5, ...], 'Carlton': [1592.3, ...]}

        Returns:
            Dict mapping team names to strengths
                Example: {'Collingwood': 1.856, 'Carlton': 1.234, ...}
        """
        strengths = {}
        for team, features in team_features_dict.items():
            strengths[team] = self.compute_team_strength(features)
        return strengths

    def get_team_rankings(
        self,
        team_features_dict: Dict[str, np.ndarray]
    ) -> List[Tuple[int, str, float]]:
        """
        Get team rankings sorted by strength.

        Args:
            team_features_dict: Dict mapping team names to features

        Returns:
            List of (rank, team_name, strength) tuples sorted by strength

        Example:
            [
                (1, 'Melbourne', 2.456),
                (2, 'Brisbane', 2.123),
                (3, 'Collingwood', 1.856),
                ...
            ]
        """
        strengths = self.compute_all_team_strengths(team_features_dict)
        rankings = sorted(strengths.items(), key=lambda x: x[1], reverse=True)
        return [(i+1, team, strength) for i, (team, strength) in enumerate(rankings)]

    @staticmethod
    def _sigmoid(x):
        """Numerically stable sigmoid."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def __repr__(self):
        return (
            f"FeatureDerivedBT("
            f"n_features={self.n_features}, "
            f"home_advantage={self.home_advantage:.4f})"
        )
