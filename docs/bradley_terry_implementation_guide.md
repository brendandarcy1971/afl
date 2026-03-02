# Bradley-Terry Implementation Guide: Critical Gaps

**Date**: December 7, 2025
**Focus**: Implementing the two critical gaps from Option 2 (Hybrid Enhancement)

---

## Executive Summary

This document provides a detailed, step-by-step implementation guide for addressing the two **critical gaps** identified in the Bradley-Terry gap analysis:

1. **Paired-Comparison Structure** (Gap 1) - ~2-3% accuracy improvement
2. **Time-Variant Team Strengths** (Gap 2) - ~1-2% accuracy improvement

**Target**: Move from 67.4% current accuracy toward 71.5% Bradley-Terry benchmark through structural model improvements while preserving existing player-level features.

---

## Table of Contents

1. [Gap 1: Paired-Comparison Structure](#gap-1-paired-comparison-structure)
   - [Current vs Target Architecture](#current-vs-target-architecture)
   - [Implementation Approach](#implementation-approach-gap-1)
   - [Code Changes Required](#code-changes-required-gap-1)
   - [Testing & Validation](#testing--validation-gap-1)

2. [Gap 2: Time-Variant Team Strengths](#gap-2-time-variant-team-strengths)
   - [Current vs Target Architecture](#current-vs-target-architecture-gap-2)
   - [Implementation Approach](#implementation-approach-gap-2)
   - [Code Changes Required](#code-changes-required-gap-2)
   - [Testing & Validation](#testing--validation-gap-2)

3. [Integration Strategy](#integration-strategy)
4. [Timeline & Milestones](#timeline--milestones)

---

## Gap 1: Paired-Comparison Structure

### Problem Statement

**Current System**: Treats AFL prediction as generic feature-based classification
```python
# Current approach (pseudocode)
X = [net_fantasy6, net_disposal6, net_win_rate20, ...]  # Feature vector
y = home_team_win
model = LogisticRegression(X, y)
```

**Bradley-Terry Approach**: Models the fundamental paired-comparison structure
```python
# Bradley-Terry approach
P(team_i beats team_j) = sigmoid(s_i - s_j + H)

where:
- s_i, s_j = intrinsic team strength parameters (learned)
- H = home advantage parameter
```

### Why This Matters

**Fundamental Insight**: AFL matches are inherently about comparing two teams, not about absolute feature values.

**Example**:
- **Wrong**: "Team with net_fantasy6=15 has 70% win probability"
- **Right**: "Team with strength 2.3 vs team with strength 1.8 has 68% win probability"

**Key Benefits**:
1. **Interpretable Team Rankings**: Direct output is team strength ratings (like AFL ladder)
2. **Efficient Learning**: 18 team parameters vs 40+ feature parameters
3. **Structural Inductive Bias**: Model knows matches are team_i vs team_j comparisons
4. **Transitive Reasoning**: If A beats B and B beats C, model naturally favors A over C

---

### Current vs Target Architecture

#### Current Architecture
```
Input: [home_features, away_features] → [differential_features]
                                              ↓
                                    [Binning + One-Hot Encoding]
                                              ↓
                                     [Feature Coefficients β]
                                              ↓
                                  P(home_win) = sigmoid(β·X)
```

#### Target Architecture (Bradley-Terry Hybrid)
```
Input: [home_team_id, away_team_id, venue, player_features]
                                              ↓
        ┌─────────────────────────────────────┴─────────────────────────────────┐
        │                                                                         │
   [Team Embeddings]                                              [Feature Processing]
   s_home, s_away (learned)                              [Binning + One-Hot → β·X_features]
        │                                                                         │
        └─────────────────────────────────────┬─────────────────────────────────┘
                                              ↓
                        P(home_win) = sigmoid(s_home - s_away + H + β·X_features)
```

**Key Difference**: Model output is **constrained** to respect team strength differences.

---

### Implementation Approach (Gap 1)

We'll implement this in **three phases**:

#### Phase 1: Add Team Embedding Layer
Add learnable team strength parameters alongside existing features.

#### Phase 2: Constrain Model Architecture
Structure model to respect paired-comparison logic.

#### Phase 3: Joint Training
Train team strengths and feature weights simultaneously.

---

### Code Changes Required (Gap 1)

#### Step 1: Create Team Embeddings Module

**New File**: `src/models/team_embeddings.py`

```python
"""
Team strength embeddings for Bradley-Terry paired-comparison structure.
"""

import numpy as np
from typing import Dict, List


class TeamEmbeddings:
    """
    Learnable team strength parameters for Bradley-Terry model.

    Each team has a scalar strength s_i that represents intrinsic quality.
    Teams are compared via s_home - s_away.
    """

    def __init__(self, team_names: List[str], initial_strength: float = 0.0):
        """
        Initialize team embeddings.

        Args:
            team_names: List of team names (e.g., ['Adelaide', 'Brisbane', ...])
            initial_strength: Initial value for all team strengths (default: 0.0)
        """
        self.team_names = sorted(team_names)  # Consistent ordering
        self.team_to_idx = {team: i for i, team in enumerate(self.team_names)}
        self.n_teams = len(self.team_names)

        # Initialize strengths
        self.strengths = np.full(self.n_teams, initial_strength, dtype=np.float64)

        # Constraint: Sum of strengths = 0 (identifiability)
        self.strengths -= self.strengths.mean()

    def get_strength(self, team_name: str) -> float:
        """Get current strength for a team."""
        idx = self.team_to_idx[team_name]
        return self.strengths[idx]

    def get_strength_difference(self, home_team: str, away_team: str) -> float:
        """
        Get strength difference: s_home - s_away.

        This is the core of Bradley-Terry: matches are decided by relative strength.
        """
        s_home = self.get_strength(home_team)
        s_away = self.get_strength(away_team)
        return s_home - s_away

    def update_strengths(self, gradients: np.ndarray, learning_rate: float):
        """
        Update team strengths via gradient descent.

        Args:
            gradients: Gradient for each team (shape: n_teams)
            learning_rate: Step size
        """
        self.strengths -= learning_rate * gradients

        # Re-center to maintain identifiability constraint
        self.strengths -= self.strengths.mean()

    def get_rankings(self) -> List[tuple]:
        """
        Get team rankings sorted by strength.

        Returns:
            List of (rank, team_name, strength) tuples
        """
        rankings = [(name, self.strengths[self.team_to_idx[name]])
                   for name in self.team_names]
        rankings.sort(key=lambda x: x[1], reverse=True)
        return [(i+1, name, strength) for i, (name, strength) in enumerate(rankings)]

    def to_dict(self) -> Dict[str, float]:
        """Export strengths as dictionary."""
        return {team: self.get_strength(team) for team in self.team_names}

    def from_dict(self, strength_dict: Dict[str, float]):
        """Load strengths from dictionary."""
        for team, strength in strength_dict.items():
            if team in self.team_to_idx:
                idx = self.team_to_idx[team]
                self.strengths[idx] = strength
        # Re-center
        self.strengths -= self.strengths.mean()
```

**Purpose**: This module manages learnable team strength parameters that capture intrinsic team quality independent of features.

---

#### Step 2: Modify Logistic Model for Bradley-Terry Structure

**File to Modify**: `src/models/logistic_model.py`

**Current Model**:
```python
# Current: Generic feature-based logistic regression
logits = np.dot(X, self.weights)
probabilities = sigmoid(logits)
```

**Target Model**:
```python
# New: Bradley-Terry constrained logistic regression
team_component = s_home - s_away + H  # Paired comparison
feature_component = np.dot(X_features, self.feature_weights)
logits = team_component + feature_component  # Hybrid model
probabilities = sigmoid(logits)
```

**Detailed Changes**:

```python
# Add to CustomLogisticRegression.__init__():

def __init__(self, ...):
    # Existing initialization
    self.weights = None
    self.bias = None

    # NEW: Add Bradley-Terry components
    self.team_embeddings = None  # Will be initialized in fit()
    self.home_advantage = 0.0    # Learnable H parameter
    self.use_bradley_terry = True  # Toggle for A/B testing

    # NEW: Separate feature weights from team strengths
    self.feature_weights = None  # For player/contextual features
```

```python
# Modify fit() method to initialize team embeddings:

def fit(self, X, y, team_ids_home=None, team_ids_away=None):
    """
    Fit hybrid Bradley-Terry + feature model.

    Args:
        X: Feature matrix (n_samples, n_features) - player/contextual features
        y: Binary outcomes (n_samples,) - 1=home win, 0=away win
        team_ids_home: Array of home team names/IDs (n_samples,)
        team_ids_away: Array of away team names/IDs (n_samples,)
    """
    n_samples, n_features = X.shape

    # Initialize team embeddings if using Bradley-Terry
    if self.use_bradley_terry:
        if team_ids_home is None or team_ids_away is None:
            raise ValueError("team_ids_home and team_ids_away required for Bradley-Terry")

        # Get unique teams
        all_teams = set(team_ids_home) | set(team_ids_away)
        self.team_embeddings = TeamEmbeddings(list(all_teams), initial_strength=0.0)

        # Initialize home advantage
        self.home_advantage = 0.15  # Standard AFL home advantage starting point

    # Initialize feature weights (existing logic)
    self.feature_weights = np.zeros(n_features)
    self.bias = 0.0

    # Training loop (modified below)
    for iteration in range(self.max_iterations):
        # ... existing training code with modifications
        pass
```

```python
# Modify prediction logic:

def _compute_logits(self, X, team_ids_home=None, team_ids_away=None):
    """
    Compute logits using hybrid Bradley-Terry + feature model.

    logit = (s_home - s_away + H) + β·X_features
           \_____________________/   \__________/
            Team comparison         Feature adjustment
    """
    # Feature component (existing)
    feature_logits = np.dot(X, self.feature_weights) + self.bias

    # Bradley-Terry team component (new)
    if self.use_bradley_terry and self.team_embeddings is not None:
        if team_ids_home is None or team_ids_away is None:
            raise ValueError("team_ids required when using Bradley-Terry")

        n_samples = len(team_ids_home)
        team_logits = np.zeros(n_samples)

        for i in range(n_samples):
            s_diff = self.team_embeddings.get_strength_difference(
                team_ids_home[i], team_ids_away[i]
            )
            team_logits[i] = s_diff + self.home_advantage

        # Combine components
        total_logits = team_logits + feature_logits
    else:
        # Fallback to feature-only model
        total_logits = feature_logits

    return total_logits

def predict_proba(self, X, team_ids_home=None, team_ids_away=None):
    """Predict probabilities with Bradley-Terry structure."""
    logits = self._compute_logits(X, team_ids_home, team_ids_away)
    return self._sigmoid(logits)
```

---

#### Step 3: Modify Training Loop for Joint Optimization

**Key Challenge**: Need to compute gradients for BOTH team strengths and feature weights.

```python
def fit(self, X, y, team_ids_home=None, team_ids_away=None):
    """Training with joint gradient descent on teams + features."""

    # [Initialization code from Step 2]

    for iteration in range(self.max_iterations):
        # Sample mini-batch
        batch_indices = self._sample_batch(n_samples)
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        if self.use_bradley_terry:
            team_home_batch = team_ids_home[batch_indices]
            team_away_batch = team_ids_away[batch_indices]

        # Forward pass
        logits = self._compute_logits(X_batch, team_home_batch, team_away_batch)
        probs = self._sigmoid(logits)

        # Compute error
        errors = probs - y_batch  # Shape: (batch_size,)

        # ===== Gradient Computation =====

        # 1. Feature weight gradients (existing)
        feature_gradients = np.dot(X_batch.T, errors) / len(batch_indices)
        feature_gradients += self.l1_regularization * np.sign(self.feature_weights)

        # 2. Home advantage gradient (new)
        home_advantage_gradient = np.mean(errors)

        # 3. Team strength gradients (new)
        team_gradients = np.zeros(self.team_embeddings.n_teams)
        for i, (home, away) in enumerate(zip(team_home_batch, team_away_batch)):
            error = errors[i]

            # Gradient for home team (positive contribution)
            home_idx = self.team_embeddings.team_to_idx[home]
            team_gradients[home_idx] += error

            # Gradient for away team (negative contribution)
            away_idx = self.team_embeddings.team_to_idx[away]
            team_gradients[away_idx] -= error

        team_gradients /= len(batch_indices)

        # ===== Parameter Updates =====

        # Update feature weights
        self.feature_weights -= self.learning_rate * feature_gradients

        # Update home advantage
        self.home_advantage -= self.learning_rate * home_advantage_gradient

        # Update team strengths
        self.team_embeddings.update_strengths(team_gradients, self.learning_rate)

        # [Convergence check, logging, etc.]
```

**Mathematical Derivation**:

For Bradley-Terry component: `logit = s_home - s_away + H`

Loss: `L = -[y·log(p) + (1-y)·log(1-p)]` where `p = sigmoid(logit)`

Gradient: `∂L/∂logit = p - y`

Chain rule:
- `∂L/∂s_home = (p - y) × ∂logit/∂s_home = (p - y) × 1`
- `∂L/∂s_away = (p - y) × ∂logit/∂s_away = (p - y) × (-1)`
- `∂L/∂H = (p - y) × ∂logit/∂H = (p - y) × 1`

---

#### Step 4: Update Training Pipeline

**File to Modify**: `pipelines/training_pipeline.py`

```python
def train_model():
    """Modified training pipeline with team IDs."""

    # Load processed data (existing)
    xdf = pd.read_parquet(PROCESSED_DIR / "xdf.parquet")
    ydf = pd.read_parquet(PROCESSED_DIR / "ydf.parquet")

    # NEW: Load team IDs
    # Assume these are stored in processed data or can be reconstructed
    # Option A: Add to xdf during feature engineering
    team_ids_home = xdf['home_team'].values
    team_ids_away = xdf['away_team'].values

    # Option B: Load from separate file
    # team_mapping = pd.read_parquet(PROCESSED_DIR / "team_mapping.parquet")

    # Prepare features (existing)
    X_train, X_test, y_train, y_test = train_test_split(...)

    # NEW: Split team IDs accordingly
    team_home_train, team_home_test = train_test_split(team_ids_home, ...)
    team_away_train, team_away_test = train_test_split(team_ids_away, ...)

    # Train model (modified call)
    model = CustomLogisticRegression(use_bradley_terry=True)
    model.fit(
        X_train, y_train,
        team_ids_home=team_home_train,
        team_ids_away=team_away_train
    )

    # Evaluate (modified call)
    y_pred_proba = model.predict_proba(
        X_test,
        team_ids_home=team_home_test,
        team_ids_away=team_away_test
    )

    # NEW: Log team rankings
    rankings = model.team_embeddings.get_rankings()
    print("\n=== Team Strength Rankings ===")
    for rank, team, strength in rankings:
        print(f"{rank:2d}. {team:20s} | Strength: {strength:+.3f}")

    # Save model with team embeddings
    model_artifacts = {
        'feature_weights': model.feature_weights,
        'home_advantage': model.home_advantage,
        'team_strengths': model.team_embeddings.to_dict(),
        'team_names': model.team_embeddings.team_names,
        # ... other artifacts
    }
    joblib.dump(model_artifacts, MODELS_DIR / "model.pkl")
```

---

#### Step 5: Update Feature Engineering to Include Team IDs

**File to Modify**: `src/data_processing/feature_engineering/team_features.py`

```python
def create_features_dataframe(...):
    """Create feature dataframe with team identifiers."""

    features = []

    for match in matches:
        # [Existing feature calculation]

        feature_dict = {
            # NEW: Add team identifiers (critical for Bradley-Terry)
            'home_team': match['home_team'],
            'away_team': match['away_team'],
            'venue': match['venue'],

            # Existing features
            'net_fantasy6': home_fantasy6 - away_fantasy6,
            'net_disposal6': home_disposal6 - away_disposal6,
            # ... other features
        }

        features.append(feature_dict)

    xdf = pd.DataFrame(features)

    # Save with team IDs preserved
    xdf.to_parquet(output_path)

    return xdf
```

**Important**: Ensure team IDs are preserved through entire pipeline (feature engineering → training → prediction).

---

### Testing & Validation (Gap 1)

#### Unit Tests

**New File**: `tests/unit/test_team_embeddings.py`

```python
import pytest
import numpy as np
from src.models.team_embeddings import TeamEmbeddings


def test_initialization():
    """Test team embeddings initialization."""
    teams = ['Adelaide', 'Brisbane', 'Carlton']
    embeddings = TeamEmbeddings(teams, initial_strength=0.0)

    assert embeddings.n_teams == 3
    assert np.isclose(embeddings.strengths.mean(), 0.0)  # Centered


def test_strength_difference():
    """Test paired-comparison calculation."""
    teams = ['Adelaide', 'Brisbane']
    embeddings = TeamEmbeddings(teams)

    # Manually set strengths
    embeddings.strengths = np.array([0.5, -0.5])

    diff = embeddings.get_strength_difference('Adelaide', 'Brisbane')
    assert np.isclose(diff, 1.0)  # 0.5 - (-0.5) = 1.0


def test_identifiability_constraint():
    """Test that sum of strengths remains 0 after updates."""
    teams = ['Team1', 'Team2', 'Team3']
    embeddings = TeamEmbeddings(teams)

    # Random gradient update
    gradients = np.array([0.5, -0.3, 0.2])
    embeddings.update_strengths(gradients, learning_rate=0.1)

    # Check constraint: sum = 0
    assert np.isclose(embeddings.strengths.sum(), 0.0, atol=1e-10)


def test_rankings():
    """Test team ranking output."""
    teams = ['Weak', 'Strong', 'Medium']
    embeddings = TeamEmbeddings(teams)
    embeddings.strengths = np.array([-1.0, 2.0, 0.5])
    embeddings.strengths -= embeddings.strengths.mean()  # Re-center

    rankings = embeddings.get_rankings()

    assert rankings[0][1] == 'Strong'  # Rank 1
    assert rankings[1][1] == 'Medium'  # Rank 2
    assert rankings[2][1] == 'Weak'    # Rank 3
```

#### Integration Tests

**New File**: `tests/integration/test_bradley_terry_training.py`

```python
import pytest
import numpy as np
import pandas as pd
from src.models.logistic_model import CustomLogisticRegression


def test_bradley_terry_fit():
    """Test that model trains with Bradley-Terry structure."""
    # Synthetic data: 3 teams, 100 matches
    np.random.seed(42)

    teams = ['Strong', 'Medium', 'Weak']
    true_strengths = {'Strong': 1.0, 'Medium': 0.0, 'Weak': -1.0}

    # Generate matches
    n_matches = 100
    X = np.random.randn(n_matches, 5)  # Random features
    team_home = np.random.choice(teams, n_matches)
    team_away = np.random.choice(teams, n_matches)

    # Generate outcomes based on true strengths
    y = np.zeros(n_matches)
    for i in range(n_matches):
        s_home = true_strengths[team_home[i]]
        s_away = true_strengths[team_away[i]]
        p_home_win = 1 / (1 + np.exp(-(s_home - s_away + 0.15)))
        y[i] = np.random.rand() < p_home_win

    # Train model
    model = CustomLogisticRegression(use_bradley_terry=True, max_iterations=500)
    model.fit(X, y, team_ids_home=team_home, team_ids_away=team_away)

    # Check that learned strengths correlate with true strengths
    learned = model.team_embeddings.to_dict()

    assert learned['Strong'] > learned['Medium'] > learned['Weak']
    assert abs(model.home_advantage - 0.15) < 0.2  # Approximately correct


def test_bradley_terry_prediction():
    """Test predictions respect paired-comparison structure."""
    # Create model with known strengths
    model = CustomLogisticRegression(use_bradley_terry=True)
    model.team_embeddings = TeamEmbeddings(['A', 'B', 'C'])
    model.team_embeddings.strengths = np.array([1.0, 0.0, -1.0])
    model.home_advantage = 0.15
    model.feature_weights = np.zeros(3)
    model.bias = 0.0

    # Predict: Strong (home) vs Weak (away)
    X = np.zeros((1, 3))
    team_home = np.array(['A'])
    team_away = np.array(['C'])

    prob = model.predict_proba(X, team_home, team_away)

    # Expected: sigmoid(1.0 - (-1.0) + 0.15) = sigmoid(2.15) ≈ 0.895
    assert 0.85 < prob[0] < 0.95


def test_transitivity():
    """Test that model learns transitive relationships."""
    # If A beats B, and B beats C, then A should beat C
    # This is implicit in Bradley-Terry structure

    model = CustomLogisticRegression(use_bradley_terry=True)
    model.team_embeddings = TeamEmbeddings(['A', 'B', 'C'])
    model.team_embeddings.strengths = np.array([0.5, 0.0, -0.5])
    model.home_advantage = 0.0
    model.feature_weights = np.zeros(2)
    model.bias = 0.0

    X = np.zeros((1, 2))

    # A vs B (home advantage removed for clarity)
    p_A_beats_B = model.predict_proba(X, ['A'], ['B'])[0]

    # B vs C
    p_B_beats_C = model.predict_proba(X, ['B'], ['C'])[0]

    # A vs C
    p_A_beats_C = model.predict_proba(X, ['A'], ['C'])[0]

    # Transitivity: P(A>C) should be higher than P(A>B) and P(B>C)
    assert p_A_beats_C > p_A_beats_B
    assert p_A_beats_C > p_B_beats_C
```

#### Validation Metrics

After implementation, compare:

1. **Accuracy**: Does Bradley-Terry structure improve test accuracy?
2. **Team Rankings**: Do learned strengths correlate with AFL ladder?
3. **Interpretability**: Can we explain predictions using team strengths?

```python
# In training_pipeline.py
def validate_bradley_terry_model(model, test_data):
    """Validation checks for Bradley-Terry model."""

    # 1. Check identifiability constraint
    team_strengths = model.team_embeddings.strengths
    assert np.isclose(team_strengths.sum(), 0.0, atol=1e-6), \
        "Team strengths not properly centered"

    # 2. Compare learned rankings to actual AFL ladder
    rankings = model.team_embeddings.get_rankings()
    actual_ladder = load_afl_ladder()  # From external source

    rank_correlation = spearmanr(
        [r[0] for r in rankings],
        [actual_ladder[r[1]] for r in rankings]
    )
    print(f"Spearman rank correlation with AFL ladder: {rank_correlation:.3f}")

    # 3. Check home advantage reasonableness
    assert 0.0 < model.home_advantage < 0.5, \
        f"Home advantage {model.home_advantage} outside reasonable range"

    # 4. Decompose predictions
    sample_match = test_data.iloc[0]
    team_component = model.team_embeddings.get_strength_difference(
        sample_match['home_team'], sample_match['away_team']
    ) + model.home_advantage

    feature_component = np.dot(
        sample_match[feature_columns],
        model.feature_weights
    )

    print(f"\nPrediction Decomposition:")
    print(f"  Team strength component: {team_component:.3f}")
    print(f"  Feature component: {feature_component:.3f}")
    print(f"  Total logit: {team_component + feature_component:.3f}")
```

---

## Gap 2: Time-Variant Team Strengths

### Problem Statement

**Current System**: Uses rolling windows with discrete updates
```python
# Current approach
team_stats = calculate_rolling_stats(games, window=20)
# Problem: Abrupt changes when games enter/exit window
```

**Bradley-Terry Approach**: Continuous evolution via state-space model
```python
# Bradley-Terry approach
s_{i,t} = s_{i,t-1} + ε_{i,t}  # Smooth transitions
# Update after each match with Kalman filter
```

### Why This Matters

**Key Insight**: AFL teams change gradually throughout a season (injuries, form, fatigue), not in discrete jumps.

**Example Problem with Rolling Windows**:
```
Round 1-5: Team wins 4/5 games
Round 6-10: Team wins 2/5 games (key player injured Round 6)

Rolling Window (20 games):
- Round 10: win_rate = 0.60 (includes both periods equally)
- Round 15: Suddenly drops when old wins exit window (discontinuity)

Kalman Filter:
- Round 6: s_t starts declining gradually as losses accumulate
- Round 10: s_t reflects recent form smoothly
- Round 15: s_t continues smooth trajectory
```

**Benefits**:
1. **Smooth Transitions**: No artificial discontinuities
2. **Uncertainty Quantification**: Kalman filter tracks confidence
3. **Early Season Handling**: Uses prior information naturally
4. **Real-Time Updates**: Sequential processing (no recomputation)

---

### Current vs Target Architecture (Gap 2)

#### Current Temporal Model
```
For each match at time t:
  1. Look back 20 games
  2. Calculate statistics (mean, sum, etc.)
  3. Apply exponential decay (λ^k)
  4. Use as static feature for match t

Problem: Team strength at t depends on arbitrary window boundary
```

#### Target Temporal Model (Kalman Filter)
```
Initialize: s_{i,0} ~ N(μ_prior, σ²_prior) for all teams

For each match at time t:

  # Prediction Step (before match)
  s_{i,t|t-1} = s_{i,t-1|t-1}               [Team strength evolves]
  P_{i,t|t-1} = P_{i,t-1|t-1} + σ²_evolution [Uncertainty grows]

  # Update Step (after observing result)
  Innovation = y_observed - y_predicted
  Kalman Gain = P_{i,t|t-1} / (P_{i,t|t-1} + σ²_observation)

  s_{i,t|t} = s_{i,t|t-1} + K × Innovation   [Bayesian update]
  P_{i,t|t} = (1 - K) × P_{i,t|t-1}          [Reduce uncertainty]

Result: Smooth, continuous team strength trajectory
```

---

### Implementation Approach (Gap 2)

We'll implement two methods:

1. **Method A: Kalman Filter** (Optimal, more complex)
2. **Method B: Exponential Decay Weighting** (Simpler, good approximation)

Start with **Method B** for quick wins, then optionally upgrade to **Method A** for full performance.

---

### Code Changes Required (Gap 2)

#### Method B: Exponential Decay Weighting (Recommended First)

This is easier to implement and provides most of the benefit.

**Idea**: Instead of fixed 20-game window, weight ALL historical matches with exponential decay.

##### Step 1: Modify Loss Function to Use Time Weighting

**File to Modify**: `src/models/logistic_model.py`

```python
class CustomLogisticRegression:

    def __init__(self, ..., decay_factor=0.95, use_temporal_weighting=True):
        """
        Args:
            decay_factor: Exponential decay per match (λ).
                         0.95 = recent match worth 0.95^k times an old match
            use_temporal_weighting: Enable time-varying strength modeling
        """
        self.decay_factor = decay_factor
        self.use_temporal_weighting = use_temporal_weighting
        # ... existing params

    def fit(self, X, y, team_ids_home=None, team_ids_away=None,
            match_dates=None):
        """
        Fit model with temporal weighting.

        Args:
            match_dates: Array of match dates (or sequential match numbers)
                        Used to compute time decay weights
        """
        if self.use_temporal_weighting and match_dates is None:
            raise ValueError("match_dates required for temporal weighting")

        # Sort data by time (oldest first)
        if match_dates is not None:
            sort_idx = np.argsort(match_dates)
            X = X[sort_idx]
            y = y[sort_idx]
            team_ids_home = team_ids_home[sort_idx]
            team_ids_away = team_ids_away[sort_idx]
            match_dates = match_dates[sort_idx]

        n_samples = len(y)

        # Compute decay weights
        if self.use_temporal_weighting:
            # Most recent match = weight 1.0
            # k matches ago = weight λ^k
            matches_ago = np.arange(n_samples-1, -1, -1)  # [n-1, n-2, ..., 0]
            sample_weights = self.decay_factor ** matches_ago

            # Normalize so weights sum to n_samples (maintains effective sample size)
            sample_weights *= n_samples / sample_weights.sum()
        else:
            sample_weights = np.ones(n_samples)

        # Training loop (modified for weighted samples)
        for iteration in range(self.max_iterations):
            # Sample mini-batch with probability proportional to weights
            batch_indices = self._sample_weighted_batch(
                n_samples, sample_weights
            )

            # [Rest of training loop same as before]
            # Gradients are naturally weighted by sample_weights

        return self

    def _sample_weighted_batch(self, n_samples, weights):
        """Sample mini-batch with probability proportional to weights."""
        probabilities = weights / weights.sum()
        batch_indices = np.random.choice(
            n_samples,
            size=self.batch_size,
            replace=False,
            p=probabilities
        )
        return batch_indices
```

**Key Concept**: Recent matches get higher weight in loss function, so model prioritizes fitting recent form.

##### Step 2: Update Training Pipeline with Match Dates

**File to Modify**: `pipelines/training_pipeline.py`

```python
def train_model():
    """Training pipeline with temporal information."""

    # Load data
    xdf = pd.read_parquet(PROCESSED_DIR / "xdf.parquet")
    ydf = pd.read_parquet(PROCESSED_DIR / "ydf.parquet")

    # NEW: Extract temporal information
    # Option A: Use MID (match ID) as proxy for time
    match_dates = xdf['mid'].values  # Higher MID = more recent

    # Option B: Parse actual dates if available
    # match_dates = pd.to_datetime(xdf['date']).astype(int) // 10**9

    # Sort by time (critical for proper decay weighting)
    sort_idx = np.argsort(match_dates)
    xdf = xdf.iloc[sort_idx].reset_index(drop=True)
    ydf = ydf.iloc[sort_idx].reset_index(drop=True)
    match_dates = match_dates[sort_idx]

    # Train-test split (TEMPORAL SPLIT - critical!)
    # Don't use random split - must test on future data
    split_idx = int(0.8 * len(xdf))

    X_train = xdf.iloc[:split_idx][feature_columns].values
    X_test = xdf.iloc[split_idx:][feature_columns].values
    y_train = ydf.iloc[:split_idx].values
    y_test = ydf.iloc[split_idx:].values

    team_home_train = xdf.iloc[:split_idx]['home_team'].values
    team_home_test = xdf.iloc[split_idx:]['home_team'].values
    team_away_train = xdf.iloc[:split_idx]['away_team'].values
    team_away_test = xdf.iloc[split_idx:]['away_team'].values

    match_dates_train = match_dates[:split_idx]
    match_dates_test = match_dates[split_idx:]

    # Train model with temporal weighting
    model = CustomLogisticRegression(
        use_bradley_terry=True,
        use_temporal_weighting=True,
        decay_factor=0.95  # Tune this hyperparameter
    )

    model.fit(
        X_train, y_train,
        team_ids_home=team_home_train,
        team_ids_away=team_away_train,
        match_dates=match_dates_train
    )

    # Evaluate
    y_pred_proba = model.predict_proba(
        X_test,
        team_ids_home=team_home_test,
        team_ids_away=team_away_test
    )

    accuracy = np.mean((y_pred_proba > 0.5) == y_test)
    print(f"Test Accuracy (Temporal Split): {accuracy:.1%}")
```

**Critical Change**: Must use **temporal train-test split** (train on past, test on future) instead of random split.

---

#### Method A: Kalman Filter (Advanced)

For maximum performance, implement full state-space model.

##### Step 1: Create Kalman Filter Module

**New File**: `src/models/kalman_team_strengths.py`

```python
"""
Kalman Filter for time-variant team strengths in Bradley-Terry model.

State equation: s_{i,t} = s_{i,t-1} + ε_t  where ε_t ~ N(0, σ²_evolution)
Observation equation: y_{i,j,t} ~ Bernoulli(sigmoid(s_{i,t} - s_{j,t} + H))
"""

import numpy as np
from typing import Dict, Tuple


class KalmanTeamStrengths:
    """
    Time-variant team strengths using Kalman filtering.

    Each team's strength evolves over time via a random walk:
        s_{i,t} = s_{i,t-1} + ε_{i,t}

    where ε_{i,t} ~ N(0, σ²_evolution)

    After observing match outcomes, strengths are updated via Bayesian inference.
    """

    def __init__(
        self,
        team_names: list,
        sigma_evolution: float = 0.1,
        sigma_observation: float = 1.0,
        initial_strength_mean: float = 0.0,
        initial_strength_std: float = 0.5
    ):
        """
        Initialize Kalman filter for team strengths.

        Args:
            team_names: List of team identifiers
            sigma_evolution: Standard deviation of strength evolution per match
                            (controls how fast teams can change)
            sigma_observation: Standard deviation of match outcome noise
                              (controls how much we trust single match results)
            initial_strength_mean: Prior mean for all teams
            initial_strength_std: Prior uncertainty for all teams
        """
        self.team_names = sorted(team_names)
        self.team_to_idx = {team: i for i, team in enumerate(self.team_names)}
        self.n_teams = len(self.team_names)

        # Hyperparameters
        self.sigma_evolution = sigma_evolution
        self.sigma_observation = sigma_observation

        # State: Current strength estimates (posterior mean)
        self.strengths = np.full(
            self.n_teams,
            initial_strength_mean,
            dtype=np.float64
        )

        # State covariance: Uncertainty in strength estimates
        self.covariances = np.full(
            self.n_teams,
            initial_strength_std**2,
            dtype=np.float64
        )

        # Track history for analysis
        self.strength_history = []  # List of (time, team, strength, std)
        self.home_advantage = 0.15  # Will be estimated

    def predict_step(self):
        """
        Prediction step: Evolve strengths forward in time.

        Before observing a match, team strengths remain unchanged
        but uncertainty increases due to potential changes.
        """
        # Strengths don't change (random walk has zero drift)
        # s_{t|t-1} = s_{t-1|t-1}

        # Uncertainty increases
        # P_{t|t-1} = P_{t-1|t-1} + σ²_evolution
        self.covariances += self.sigma_evolution**2

        # Maintain identifiability: center strengths
        self.strengths -= self.strengths.mean()

    def update_step(
        self,
        home_team: str,
        away_team: str,
        home_won: bool,
        venue: str = None
    ):
        """
        Update step: Incorporate match outcome to refine strength estimates.

        Args:
            home_team: Home team identifier
            away_team: Away team identifier
            home_won: True if home team won, False otherwise
            venue: Venue name (for venue-specific home advantage)

        This uses Extended Kalman Filter (EKF) because observation model
        is nonlinear (sigmoid function).
        """
        # Get team indices
        i = self.team_to_idx[home_team]
        j = self.team_to_idx[away_team]

        # Current strength estimates (prior)
        s_i = self.strengths[i]
        s_j = self.strengths[j]

        # Predicted match outcome
        logit = s_i - s_j + self.home_advantage
        p_home_win = self._sigmoid(logit)

        # Observed outcome (1=home win, 0=away win)
        y_observed = 1.0 if home_won else 0.0

        # Innovation (prediction error)
        innovation = y_observed - p_home_win

        # Linearization of observation function (EKF approximation)
        # ∂sigmoid(s_i - s_j + H)/∂s_i = sigmoid(·) × (1 - sigmoid(·))
        grad = p_home_win * (1 - p_home_win)

        # Observation variance (combines model uncertainty + observation noise)
        obs_variance = (
            self.covariances[i] * grad**2 +  # Uncertainty in s_i
            self.covariances[j] * grad**2 +  # Uncertainty in s_j
            self.sigma_observation**2         # Match outcome noise
        )

        # Kalman gain (how much to trust this observation)
        K_i = (self.covariances[i] * grad) / obs_variance
        K_j = (self.covariances[j] * grad) / obs_variance

        # Update strength estimates
        self.strengths[i] += K_i * innovation   # Home team
        self.strengths[j] -= K_j * innovation   # Away team (opposite direction)

        # Update uncertainties (reduce after observing data)
        self.covariances[i] *= (1 - K_i * grad)
        self.covariances[j] *= (1 - K_j * grad)

        # Maintain identifiability
        self.strengths -= self.strengths.mean()

    def process_match(self, home_team: str, away_team: str, home_won: bool):
        """
        Process a single match: predict, then update.

        This is the main interface for sequential updates.
        """
        # 1. Prediction step (time evolves)
        self.predict_step()

        # 2. Update step (observe match outcome)
        self.update_step(home_team, away_team, home_won)

    def process_season(self, matches_df):
        """
        Process an entire season of matches sequentially.

        Args:
            matches_df: DataFrame with columns [home_team, away_team, home_won, date]
                       Must be sorted chronologically
        """
        for idx, match in matches_df.iterrows():
            self.process_match(
                match['home_team'],
                match['away_team'],
                match['home_won']
            )

            # Save history snapshot
            if idx % 10 == 0:  # Sample every 10 matches
                for team in self.team_names:
                    team_idx = self.team_to_idx[team]
                    self.strength_history.append({
                        'match_id': idx,
                        'team': team,
                        'strength': self.strengths[team_idx],
                        'std': np.sqrt(self.covariances[team_idx])
                    })

    def predict_match(
        self,
        home_team: str,
        away_team: str
    ) -> Tuple[float, float]:
        """
        Predict outcome of a future match.

        Returns:
            (probability_home_win, uncertainty)
        """
        i = self.team_to_idx[home_team]
        j = self.team_to_idx[away_team]

        # Point estimate
        s_diff = self.strengths[i] - self.strengths[j]
        p_home_win = self._sigmoid(s_diff + self.home_advantage)

        # Uncertainty (propagate through sigmoid - approximate)
        var_diff = self.covariances[i] + self.covariances[j]
        uncertainty = np.sqrt(var_diff)

        return p_home_win, uncertainty

    def get_rankings(self) -> list:
        """Get current team rankings with uncertainty bands."""
        rankings = []
        for team in self.team_names:
            idx = self.team_to_idx[team]
            strength = self.strengths[idx]
            std = np.sqrt(self.covariances[idx])
            rankings.append((team, strength, std))

        rankings.sort(key=lambda x: x[1], reverse=True)
        return [(i+1, team, s, std) for i, (team, s, std) in enumerate(rankings)]

    @staticmethod
    def _sigmoid(x):
        """Numerically stable sigmoid."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
```

##### Step 2: Integrate Kalman Filter into Model

**File to Modify**: `src/models/logistic_model.py`

```python
class CustomLogisticRegression:

    def __init__(self, ..., use_kalman_filter=False):
        """
        Args:
            use_kalman_filter: Use Kalman filter for time-varying strengths
                              (alternative to exponential decay weighting)
        """
        self.use_kalman_filter = use_kalman_filter
        self.kalman_filter = None
        # ... existing params

    def fit(self, X, y, team_ids_home=None, team_ids_away=None,
            match_dates=None):
        """Fit with optional Kalman filter for team strengths."""

        if self.use_kalman_filter:
            # Initialize Kalman filter
            all_teams = set(team_ids_home) | set(team_ids_away)
            self.kalman_filter = KalmanTeamStrengths(
                list(all_teams),
                sigma_evolution=0.1,    # Tune these hyperparameters
                sigma_observation=1.0
            )

            # Process matches sequentially to update team strengths
            # This gives us time-varying strength estimates
            for i in range(len(y)):
                self.kalman_filter.process_match(
                    team_ids_home[i],
                    team_ids_away[i],
                    bool(y[i])
                )

            # Use Kalman-estimated strengths as initialization
            # Then continue with standard training for feature weights
            self.team_embeddings = TeamEmbeddings(
                self.kalman_filter.team_names,
                initial_strength=0.0
            )

            # Copy Kalman estimates to embeddings
            for team in self.kalman_filter.team_names:
                idx_kalman = self.kalman_filter.team_to_idx[team]
                idx_embed = self.team_embeddings.team_to_idx[team]
                self.team_embeddings.strengths[idx_embed] = \
                    self.kalman_filter.strengths[idx_kalman]

        # Continue with standard gradient descent for feature weights
        # (using Kalman-initialized team strengths as starting point)
        # ... existing training loop
```

**Key Insight**: Kalman filter provides smart initialization for team strengths based on sequential processing of matches. Then standard gradient descent fine-tunes these along with feature weights.

---

### Testing & Validation (Gap 2)

#### Unit Tests

**New File**: `tests/unit/test_kalman_filter.py`

```python
import pytest
import numpy as np
import pandas as pd
from src.models.kalman_team_strengths import KalmanTeamStrengths


def test_initialization():
    """Test Kalman filter initialization."""
    teams = ['A', 'B', 'C']
    kf = KalmanTeamStrengths(teams)

    # Initial strengths should be centered
    assert np.isclose(kf.strengths.sum(), 0.0)

    # Should have uncertainty
    assert np.all(kf.covariances > 0)


def test_predict_step():
    """Test that prediction step increases uncertainty."""
    teams = ['A', 'B']
    kf = KalmanTeamStrengths(teams, sigma_evolution=0.1)

    initial_covariances = kf.covariances.copy()
    kf.predict_step()

    # Uncertainty should increase
    assert np.all(kf.covariances > initial_covariances)


def test_update_step_winner():
    """Test that winning increases strength."""
    teams = ['Winner', 'Loser']
    kf = KalmanTeamStrengths(teams)
    kf.strengths = np.array([0.0, 0.0])  # Start equal

    # Process match: Winner wins
    kf.update_step('Winner', 'Loser', home_won=True)

    # Winner strength should increase, Loser should decrease
    assert kf.strengths[kf.team_to_idx['Winner']] > 0
    assert kf.strengths[kf.team_to_idx['Loser']] < 0


def test_sequential_consistency():
    """Test that repeated wins strengthen a team."""
    teams = ['Strong', 'Weak']
    kf = KalmanTeamStrengths(teams, sigma_evolution=0.05)

    # Process 10 matches: Strong wins every time
    for _ in range(10):
        kf.process_match('Strong', 'Weak', home_won=True)

    # Strong should have much higher strength
    s_strong = kf.strengths[kf.team_to_idx['Strong']]
    s_weak = kf.strengths[kf.team_to_idx['Weak']]

    assert s_strong - s_weak > 1.0  # Significant difference


def test_uncertainty_reduction():
    """Test that observations reduce uncertainty."""
    teams = ['A', 'B', 'C']
    kf = KalmanTeamStrengths(teams)

    initial_variance = kf.covariances[0]

    # Process several matches involving team A
    for _ in range(5):
        kf.process_match('A', 'B', home_won=True)

    # Uncertainty about A should decrease
    final_variance = kf.covariances[kf.team_to_idx['A']]
    assert final_variance < initial_variance


def test_smooth_evolution():
    """Test that strengths evolve smoothly over time."""
    teams = ['Team']
    kf = KalmanTeamStrengths(teams, sigma_evolution=0.05)

    # Simulate team getting progressively weaker
    history = []
    opponents = ['Opponent']
    kf.team_names.extend(opponents)
    kf.team_to_idx['Opponent'] = 1
    kf.strengths = np.array([0.0, 0.0])
    kf.covariances = np.array([0.25, 0.25])

    for i in range(20):
        # Team loses increasingly often
        home_won = (np.random.rand() > i/20.0)
        kf.process_match('Team', 'Opponent', home_won)
        history.append(kf.strengths[0])

    # Strength should decline smoothly (no jumps)
    differences = np.diff(history)
    assert np.all(np.abs(differences) < 0.3)  # No huge jumps
```

#### Integration Test: Compare Rolling Window vs Kalman Filter

```python
def test_kalman_vs_rolling_window():
    """Compare prediction accuracy: Kalman filter vs rolling window."""

    # Load historical match data
    matches = load_test_matches()  # Chronologically sorted

    # Split: Train on first 80%, test on last 20%
    split_idx = int(0.8 * len(matches))
    train_matches = matches[:split_idx]
    test_matches = matches[split_idx:]

    # Method 1: Rolling window (current system)
    rolling_predictions = []
    for match in test_matches:
        # Calculate features using 20-game rolling window
        features = calculate_rolling_features(train_matches + test_matches[:match.index])
        pred = rolling_window_model.predict(features)
        rolling_predictions.append(pred)

    # Method 2: Kalman filter
    kf = KalmanTeamStrengths(list(set(matches['home_team']) | set(matches['away_team'])))

    # Process training matches
    for _, match in train_matches.iterrows():
        kf.process_match(match['home_team'], match['away_team'], match['home_won'])

    # Predict test matches
    kalman_predictions = []
    for _, match in test_matches.iterrows():
        p_home_win, _ = kf.predict_match(match['home_team'], match['away_team'])
        kalman_predictions.append(p_home_win)

        # Update filter with actual result (online learning)
        kf.process_match(match['home_team'], match['away_team'], match['home_won'])

    # Compare accuracy
    rolling_accuracy = np.mean((np.array(rolling_predictions) > 0.5) == test_matches['home_won'])
    kalman_accuracy = np.mean((np.array(kalman_predictions) > 0.5) == test_matches['home_won'])

    print(f"Rolling Window Accuracy: {rolling_accuracy:.1%}")
    print(f"Kalman Filter Accuracy: {kalman_accuracy:.1%}")

    # Kalman should be equal or better
    assert kalman_accuracy >= rolling_accuracy - 0.02  # Allow 2% margin
```

---

## Integration Strategy

### Phase 1: Implement Gap 1 (Paired-Comparison Structure)

**Week 1**:
1. Implement `TeamEmbeddings` class
2. Modify `CustomLogisticRegression` to accept team IDs
3. Update training pipeline to pass team identifiers
4. Run unit tests
5. **Validation**: Check team rankings correlate with AFL ladder

**Success Criteria**:
- Model trains without errors
- Team strength rankings make intuitive sense
- Accuracy ≥ baseline (67.4%)

---

### Phase 2: Implement Gap 2 (Time-Variant Strengths)

**Week 2**:

**Option A (Quick Win)**: Exponential Decay Weighting
1. Add `match_dates` parameter to training
2. Implement weighted sampling in mini-batch selection
3. Switch to temporal train-test split
4. **Validation**: Check CV/test gap closes

**Option B (Full Implementation)**: Kalman Filter
1. Implement `KalmanTeamStrengths` class
2. Integrate with training pipeline
3. Visualize strength evolution over time
4. **Validation**: Compare vs rolling window on held-out season

**Success Criteria**:
- CV accuracy improves (should be closer to test accuracy)
- Team strengths evolve smoothly throughout season
- Accuracy improvement: +1-2%

---

### Phase 3: Hyperparameter Tuning

**Week 3**:

Tune key parameters:
- `decay_factor` (λ): Try [0.90, 0.93, 0.95, 0.97, 0.99]
- `sigma_evolution` (Kalman): Try [0.05, 0.1, 0.15, 0.2]
- `sigma_observation` (Kalman): Try [0.5, 1.0, 1.5]
- Feature weight regularization: Adjust L1 strength

Use cross-validation on temporal folds (e.g., train on 2019-2021, validate on 2022, test on 2023).

---

### Phase 4: Validation & Deployment

**Week 4**:

1. **Benchmark**: Run on full 2015-2023 dataset, compare to 71.5% target
2. **Ablation study**: Test model with/without Bradley-Terry structure
3. **Interpretability**: Generate team strength reports for stakeholders
4. **Documentation**: Update CLAUDE.md with new architecture
5. **Deploy**: Update prediction pipeline to use new model

---

## Timeline & Milestones

### Week 1: Paired-Comparison Structure
- [ ] Day 1-2: Implement `TeamEmbeddings` class + unit tests
- [ ] Day 3-4: Modify `CustomLogisticRegression` for hybrid architecture
- [ ] Day 5-6: Update training pipeline with team IDs
- [ ] Day 7: Validation - check team rankings

**Milestone 1**: Model produces interpretable team strength rankings

---

### Week 2: Time-Variant Strengths
- [ ] Day 1-2: Implement exponential decay weighting (Method B)
- [ ] Day 3-4: Switch to temporal train-test splits
- [ ] Day 5-6: Implement Kalman filter (Method A) - optional
- [ ] Day 7: Compare methods, select best

**Milestone 2**: Temporal modeling reduces CV/test gap

---

### Week 3: Optimization
- [ ] Day 1-3: Hyperparameter grid search
- [ ] Day 4-5: Feature selection (which features still matter?)
- [ ] Day 6-7: Ablation studies

**Milestone 3**: Model achieves target accuracy (71%+)

---

### Week 4: Deployment
- [ ] Day 1-2: Full validation on historical data
- [ ] Day 3-4: Update prediction scripts
- [ ] Day 5: Documentation
- [ ] Day 6-7: Deploy to production

**Milestone 4**: New model live in production

---

## Expected Outcomes

### Accuracy Improvements

**Conservative Estimate**:
- Gap 1 (Paired-Comparison): +1.5%
- Gap 2 (Time-Variant): +1.0%
- Total: 67.4% → 69.9%

**Optimistic Estimate**:
- Gap 1: +2.5%
- Gap 2: +1.5%
- Total: 67.4% → 71.4% (matches benchmark)

### Interpretability Gains

**Before**:
```
Prediction: 65% home team win
Reason: net_fantasy6 bin=2 contributes +0.43 logits...
```

**After**:
```
Prediction: 68% Collingwood win over Carlton
Breakdown:
  - Collingwood strength: 2.3 (rank #3)
  - Carlton strength: 1.8 (rank #9)
  - Strength difference: +0.5
  - Home advantage: +0.15
  - Feature adjustment: +0.05 (recent form)
  - Total logit: 0.70 → 68% win probability
```

### Operational Benefits

1. **Simpler predictions**: Only need team IDs + minimal features
2. **Real-time updates**: Kalman filter processes matches sequentially
3. **Stakeholder communication**: Team ratings directly interpretable
4. **Reduced maintenance**: Fewer feature engineering dependencies

---

## Risk Mitigation

### Risk 1: Implementation Complexity

**Mitigation**:
- Start with Method B (exponential decay) before Kalman filter
- Implement in phases with validation at each step
- Keep existing model running in parallel (A/B test)

### Risk 2: Accuracy May Not Reach 71.5%

**Mitigation**:
- 71.5% benchmark may not be reproducible on your data
- Set minimum acceptable improvement: +2% (67.4% → 69.4%)
- Focus on interpretability gains even if accuracy similar

### Risk 3: Breaking Existing Pipeline

**Mitigation**:
- Create new branch for Bradley-Terry implementation
- Run integration tests comparing old vs new
- Gradual rollout: dev → staging → production

### Risk 4: Team IDs Not Available in Data

**Mitigation**:
- Audit processed data for team identifier preservation
- If missing, regenerate from raw data (matches.csv has team names)
- Add validation checks to prevent future data loss

---

## Success Metrics

### Primary Metrics

1. **Test Accuracy**: Target 69-71% (from 67.4%)
2. **CV-Test Gap**: Target <3% (from 10.6%)
3. **Rank Correlation**: Spearman ρ > 0.7 with AFL ladder

### Secondary Metrics

4. **Calibration**: Maintain ECE ≈ 0
5. **Interpretability**: Stakeholder survey (can they explain predictions?)
6. **Maintenance Cost**: Reduce feature engineering complexity

---

## Conclusion

This implementation guide provides a detailed, step-by-step approach to addressing the two critical gaps:

1. **Paired-Comparison Structure**: Add explicit team strength parameters to model the fundamental team-vs-team nature of AFL matches
2. **Time-Variant Strengths**: Replace discrete rolling windows with continuous evolution via exponential decay or Kalman filtering

**Expected Impact**:
- **Accuracy**: +2-4 percentage points
- **Interpretability**: Team strength rankings directly usable
- **Robustness**: Smoother predictions across temporal splits

**Implementation Effort**: 3-4 weeks for full deployment

**Next Step**: Begin with Phase 1 (Paired-Comparison Structure) to validate approach before investing in Kalman filter implementation.
