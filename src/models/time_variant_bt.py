"""
Time-Variant Feature-Derived Bradley-Terry Model

Extends the feature-derived BT model with time-varying team strengths.
Team strengths evolve over time using exponential decay weighting.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from src.models.feature_derived_bt import FeatureDerivedBT


class TimeVariantBT(FeatureDerivedBT):
    """
    Time-Variant Bradley-Terry model with exponentially decaying team strengths.

    Model Structure:
        s_i(t) = w·x_i(t) + b + δ_i(t)  (time-varying strength)
        δ_i(t) = exponentially weighted residuals from recent matches
        P(home wins) = sigmoid(s_home(t) - s_away(t) + H)

    The time-variant component captures recent form that isn't explained by features.
    """

    def __init__(
        self,
        feature_names: List[str],
        learning_rate: float = 0.01,
        l2_regularization: float = 0.01,
        max_iterations: int = 1000,
        batch_size: int = 128,
        convergence_threshold: float = 1e-4,
        patience: int = 10,
        decay_factor: float = 0.9,  # NEW: exponential decay for time-variance
        lookback_window: int = 10   # NEW: number of recent matches to consider
    ):
        """
        Initialize Time-Variant Bradley-Terry model.

        Args:
            feature_names: Names of features for base strength
            decay_factor: Exponential decay rate (0.9 = gentle decay, 0.5 = aggressive)
            lookback_window: Number of recent matches for time-variance calculation
            ... (other args same as FeatureDerivedBT)
        """
        super().__init__(
            feature_names=feature_names,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
            max_iterations=max_iterations,
            batch_size=batch_size,
            convergence_threshold=convergence_threshold,
            patience=patience
        )

        self.decay_factor = decay_factor
        self.lookback_window = lookback_window

        # Time-variant adjustments per team
        # Will be computed during fit() based on recent performance
        self.team_adjustments = {}  # {team_id: δ(t)}
        self.match_history = []  # Store recent matches for adjustment calculation

    def compute_time_variant_adjustment(
        self,
        team_id: str,
        recent_matches: List[Dict]
    ) -> float:
        """
        Compute time-variant adjustment based on recent performance.

        The adjustment captures recent form that isn't explained by features:
        δ_i(t) = Σ λ^k × residual_k

        where:
        - λ = decay_factor (0 < λ < 1)
        - k = match age (0 = most recent)
        - residual = actual outcome - predicted outcome

        Args:
            team_id: Team identifier
            recent_matches: List of recent matches for this team
                           Each match: {'outcome': 0/1, 'prediction': prob, 'age': k}

        Returns:
            Adjustment value (positive = better than features predict)
        """
        if len(recent_matches) == 0:
            return 0.0

        adjustment = 0.0
        total_weight = 0.0

        for match in recent_matches[:self.lookback_window]:
            age = match['age']
            weight = self.decay_factor ** age
            residual = match['outcome'] - match['prediction']

            adjustment += weight * residual
            total_weight += weight

        # Normalize by total weight
        if total_weight > 0:
            adjustment /= total_weight

        return adjustment

    def fit_with_time_variance(
        self,
        X_home: np.ndarray,
        X_away: np.ndarray,
        y: np.ndarray,
        match_dates: np.ndarray,  # NEW: match dates or indices for temporal ordering
        team_ids_home: np.ndarray,  # NEW: home team identifiers
        team_ids_away: np.ndarray,  # NEW: away team identifiers
        verbose: bool = True
    ):
        """
        Train model with time-variant adjustments.

        Two-stage process:
        1. Train base model (feature weights) using standard fit()
        2. Compute time-variant adjustments from residuals

        Args:
            X_home: Home team features (n_samples, n_features)
            X_away: Away team features (n_samples, n_features)
            y: Binary outcomes (n_samples,)
            match_dates: Temporal ordering (n_samples,)
            team_ids_home: Home team IDs (n_samples,)
            team_ids_away: Away team IDs (n_samples,)
            verbose: Print progress

        Returns:
            self
        """
        n_samples = len(y)

        if verbose:
            print(f"\n{'='*60}")
            print(f"TIME-VARIANT BRADLEY-TERRY MODEL TRAINING")
            print(f"{'='*60}")
            print(f"  Samples: {n_samples:,}")
            print(f"  Features: {self.n_features}")
            print(f"  Decay Factor: {self.decay_factor}")
            print(f"  Lookback Window: {self.lookback_window}")
            print()

        # Stage 1: Train base model (feature weights)
        if verbose:
            print("Stage 1: Training base feature weights...")

        super().fit(X_home, X_away, y, verbose=verbose)

        # Stage 2: Compute time-variant adjustments
        if verbose:
            print(f"\n{'='*60}")
            print("Stage 2: Computing time-variant adjustments...")
            print(f"{'='*60}")

        # Get base predictions (without time-variance)
        base_predictions = self.predict_proba_batch(X_home, X_away)

        # Build match history per team
        team_match_history = {}  # {team_id: [matches]}

        # Sort by match date to process chronologically
        sorted_indices = np.argsort(match_dates)

        for idx in sorted_indices:
            home_id = team_ids_home[idx]
            away_id = team_ids_away[idx]
            outcome = y[idx]
            pred = base_predictions[idx]

            # Store match for home team
            if home_id not in team_match_history:
                team_match_history[home_id] = []

            team_match_history[home_id].append({
                'outcome': outcome,
                'prediction': pred,
                'age': 0  # Will be updated as new matches arrive
            })

            # Age existing matches for home team
            for match in team_match_history[home_id][:-1]:
                match['age'] += 1

            # Store match for away team
            if away_id not in team_match_history:
                team_match_history[away_id] = []

            team_match_history[away_id].append({
                'outcome': 1 - outcome,  # Away team perspective
                'prediction': 1 - pred,
                'age': 0
            })

            # Age existing matches for away team
            for match in team_match_history[away_id][:-1]:
                match['age'] += 1

        # Compute final adjustments for each team
        for team_id, matches in team_match_history.items():
            adjustment = self.compute_time_variant_adjustment(team_id, matches)
            self.team_adjustments[team_id] = adjustment

        if verbose:
            print(f"  Computed adjustments for {len(self.team_adjustments)} teams")

            # Show top/bottom teams by adjustment
            sorted_teams = sorted(
                self.team_adjustments.items(),
                key=lambda x: x[1],
                reverse=True
            )

            print(f"\n  Top 5 teams (better than features predict):")
            for team, adj in sorted_teams[:5]:
                print(f"    {team}: {adj:+.4f}")

            print(f"\n  Bottom 5 teams (worse than features predict):")
            for team, adj in sorted_teams[-5:]:
                print(f"    {team}: {adj:+.4f}")

        return self

    def predict_proba_with_adjustment(
        self,
        home_features: np.ndarray,
        away_features: np.ndarray,
        home_team_id: str,
        away_team_id: str
    ) -> float:
        """
        Predict with time-variant adjustments.

        P(home wins) = sigmoid(s_home + δ_home - s_away - δ_away + H)

        Args:
            home_features: Home team feature vector
            away_features: Away team feature vector
            home_team_id: Home team identifier
            away_team_id: Away team identifier

        Returns:
            Probability of home win
        """
        # Base strengths from features
        s_home = self.compute_team_strength(home_features)
        s_away = self.compute_team_strength(away_features)

        # Add time-variant adjustments
        adj_home = self.team_adjustments.get(home_team_id, 0.0)
        adj_away = self.team_adjustments.get(away_team_id, 0.0)

        # Bradley-Terry with adjustments
        logit = (s_home + adj_home) - (s_away + adj_away) + self.home_advantage
        prob = self._sigmoid(logit)

        return prob

    def predict_proba_batch_with_adjustment(
        self,
        X_home: np.ndarray,
        X_away: np.ndarray,
        team_ids_home: np.ndarray,
        team_ids_away: np.ndarray
    ) -> np.ndarray:
        """
        Batch prediction with time-variant adjustments.

        Args:
            X_home: Home features (n_samples, n_features)
            X_away: Away features (n_samples, n_features)
            team_ids_home: Home team IDs (n_samples,)
            team_ids_away: Away team IDs (n_samples,)

        Returns:
            Probabilities (n_samples,)
        """
        n_samples = len(X_home)
        probs = np.zeros(n_samples)

        for i in range(n_samples):
            probs[i] = self.predict_proba_with_adjustment(
                X_home[i],
                X_away[i],
                team_ids_home[i],
                team_ids_away[i]
            )

        return probs

    def get_team_strength_with_adjustment(
        self,
        team_features: np.ndarray,
        team_id: str
    ) -> Tuple[float, float, float]:
        """
        Get decomposed team strength.

        Returns:
            Tuple of (base_strength, time_adjustment, total_strength)
        """
        base_strength = self.compute_team_strength(team_features)
        adjustment = self.team_adjustments.get(team_id, 0.0)
        total_strength = base_strength + adjustment

        return base_strength, adjustment, total_strength

    def __repr__(self):
        return (
            f"TimeVariantBT("
            f"n_features={self.n_features}, "
            f"home_advantage={self.home_advantage:.4f}, "
            f"decay_factor={self.decay_factor}, "
            f"lookback={self.lookback_window})"
        )
