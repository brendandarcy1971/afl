# Solution 2: Feature-Derived Team Strengths - Detailed Implementation

**Date**: December 7, 2025
**Approach**: Derive team strengths from observable features instead of learning them independently

---

## Overview

This solution addresses the identification problem by making team strength an **explicit function of features**:

```python
s_home = g(home_team_features)  # Strength derived from features
s_away = g(away_team_features)

P(home_win) = sigmoid((s_home - s_away) + H + β·contextual_features)
```

**Key Difference from Hybrid Model**:
- **Hybrid**: `s_i` and features are independent → identification problem
- **Feature-Derived**: `s_i = f(features)` → no identification problem

---

## Conceptual Framework

### What Are We Modeling?

**Team Strength is a Latent Variable**:
- You can't directly observe "team quality"
- But you CAN observe proxies: player skills, recent performance, experience

**Traditional Bradley-Terry**:
```
Latent s_i → P(win | s_i, s_j)
Estimate s_i from match outcomes
```

**Feature-Derived Bradley-Terry**:
```
Observable features → s_i = g(features) → P(win | s_i, s_j)
Estimate g(·) from match outcomes
```

### Advantages

1. **No Identification Problem**: Team strength explicitly determined by features
2. **Interpretability**: Can explain WHY team is strong (good players, form, etc.)
3. **Generalization**: New teams/seasons can be predicted from features
4. **Injury Modeling**: Strength automatically adjusts when key players out
5. **Preserves Player Insights**: Can analyze individual player contributions

### Disadvantages

1. **More Complex**: Need to design g(·) function
2. **Data Dependency**: Requires player-level data at prediction time
3. **Potentially Lower Accuracy**: More parameters to estimate
4. **Not Pure Bradley-Terry**: Deviates from 71.5% benchmark approach

---

## Architecture Design

### Two Components

#### 1. Team Strength Function `g(·)`

**Input**: Team features at time t
```python
team_features = {
    'avg_player_fantasy': 85.2,      # Average player quality
    'total_experience': 1240,         # Games played by squad
    'recent_win_rate': 0.65,          # Form (last 5 games)
    'injury_count': 2,                # Missing players
    'avg_player_age': 26.3,           # Squad age profile
    ...
}
```

**Output**: Team strength scalar `s_i`
```python
s_i = g(team_features) = scalar value (e.g., 2.3)
```

#### 2. Contextual Adjustment

**Input**: Match-specific factors
```python
contextual_features = {
    'travel_distance': 2800,          # km
    'days_rest_diff': 2,              # Fatigue advantage
    'venue_advantage': 0.15,          # Fortress effect
    'weather_impact': -0.05,          # Rain penalty
    ...
}
```

**Output**: Contextual adjustment to win probability

---

## Implementation Options

### Option A: Linear Projection (Simplest)

Team strength is a weighted sum of features.

#### Mathematical Form

```
s_i = w_1·fantasy_i + w_2·experience_i + w_3·win_rate_i + ... + bias
```

Where weights `w_j` are learned from data.

#### Code Implementation

```python
class LinearTeamStrength:
    """
    Linear mapping from team features to strength.

    s_i = W·x_i + b

    where x_i = [fantasy, disposals, experience, ...]
    """

    def __init__(self, feature_names):
        """
        Args:
            feature_names: List of feature names used to compute strength
        """
        self.feature_names = feature_names
        self.n_features = len(feature_names)

        # Learnable parameters
        self.weights = np.zeros(self.n_features)
        self.bias = 0.0

    def compute_strength(self, team_features):
        """
        Compute team strength from features.

        Args:
            team_features: Dict or array of feature values

        Returns:
            Team strength (scalar)
        """
        if isinstance(team_features, dict):
            x = np.array([team_features[name] for name in self.feature_names])
        else:
            x = team_features

        s = np.dot(self.weights, x) + self.bias
        return s

    def get_strength_difference(self, home_features, away_features):
        """
        Compute s_home - s_away for Bradley-Terry model.
        """
        s_home = self.compute_strength(home_features)
        s_away = self.compute_strength(away_features)
        return s_home - s_away


class FeatureDerivedBradleyTerry:
    """
    Bradley-Terry model with feature-derived team strengths.
    """

    def __init__(
        self,
        team_feature_names,
        contextual_feature_names,
        learning_rate=0.01,
        l2_regularization=0.01
    ):
        """
        Args:
            team_feature_names: Features that determine team strength
            contextual_feature_names: Match-specific features
            learning_rate: Gradient descent step size
            l2_regularization: Regularization strength
        """
        self.team_strength_model = LinearTeamStrength(team_feature_names)
        self.contextual_feature_names = contextual_feature_names
        self.n_contextual = len(contextual_feature_names)

        # Contextual feature weights
        self.contextual_weights = np.zeros(self.n_contextual)

        # Home advantage
        self.home_advantage = 0.15

        # Training hyperparameters
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization

    def predict_proba(self, home_features, away_features, contextual_features):
        """
        Predict P(home team wins).

        Args:
            home_features: Home team features (dict or array)
            away_features: Away team features (dict or array)
            contextual_features: Match context features (dict or array)

        Returns:
            Probability of home team winning
        """
        # Team strength component
        s_diff = self.team_strength_model.get_strength_difference(
            home_features, away_features
        )

        # Contextual component
        if isinstance(contextual_features, dict):
            x_context = np.array([
                contextual_features[name]
                for name in self.contextual_feature_names
            ])
        else:
            x_context = contextual_features

        contextual_logit = np.dot(self.contextual_weights, x_context)

        # Combined logit
        logit = s_diff + self.home_advantage + contextual_logit

        # Probability
        prob = self._sigmoid(logit)
        return prob

    def fit(self, data, max_iterations=1000, batch_size=128):
        """
        Train model via gradient descent.

        Args:
            data: List of dicts with keys:
                  ['home_features', 'away_features', 'contextual_features', 'outcome']
            max_iterations: Training iterations
            batch_size: Mini-batch size
        """
        n_samples = len(data)

        for iteration in range(max_iterations):
            # Sample mini-batch
            batch_indices = np.random.choice(n_samples, batch_size, replace=False)
            batch = [data[i] for i in batch_indices]

            # Compute gradients
            gradients = self._compute_gradients(batch)

            # Update parameters
            self.team_strength_model.weights -= (
                self.learning_rate * gradients['team_weights']
            )
            self.team_strength_model.bias -= (
                self.learning_rate * gradients['team_bias']
            )
            self.contextual_weights -= (
                self.learning_rate * gradients['contextual_weights']
            )
            self.home_advantage -= (
                self.learning_rate * gradients['home_advantage']
            )

            # Logging
            if iteration % 100 == 0:
                loss = self._compute_loss(data)
                print(f"Iteration {iteration}: Loss = {loss:.4f}")

    def _compute_gradients(self, batch):
        """
        Compute gradients for all parameters.

        Returns:
            Dict with gradients for each parameter
        """
        n = len(batch)

        # Initialize gradient accumulator
        grad_team_weights = np.zeros_like(self.team_strength_model.weights)
        grad_team_bias = 0.0
        grad_contextual = np.zeros_like(self.contextual_weights)
        grad_home_advantage = 0.0

        for sample in batch:
            # Forward pass
            prob = self.predict_proba(
                sample['home_features'],
                sample['away_features'],
                sample['contextual_features']
            )

            # Error term: (prediction - truth)
            error = prob - sample['outcome']

            # Extract feature arrays
            home_x = self._to_array(sample['home_features'])
            away_x = self._to_array(sample['away_features'])
            context_x = self._to_array(sample['contextual_features'])

            # Gradient w.r.t team weights
            # ∂L/∂w = error × (x_home - x_away)
            grad_team_weights += error * (home_x - away_x)

            # Gradient w.r.t bias
            grad_team_bias += error

            # Gradient w.r.t contextual weights
            grad_contextual += error * context_x

            # Gradient w.r.t home advantage
            grad_home_advantage += error

        # Average over batch
        grad_team_weights /= n
        grad_team_bias /= n
        grad_contextual /= n
        grad_home_advantage /= n

        # Add L2 regularization
        grad_team_weights += self.l2_regularization * self.team_strength_model.weights
        grad_contextual += self.l2_regularization * self.contextual_weights

        return {
            'team_weights': grad_team_weights,
            'team_bias': grad_team_bias,
            'contextual_weights': grad_contextual,
            'home_advantage': grad_home_advantage
        }

    def _compute_loss(self, data):
        """Compute cross-entropy loss on dataset."""
        loss = 0.0
        for sample in data:
            prob = self.predict_proba(
                sample['home_features'],
                sample['away_features'],
                sample['contextual_features']
            )
            y = sample['outcome']

            # Cross-entropy
            loss -= y * np.log(prob + 1e-10) + (1-y) * np.log(1-prob + 1e-10)

        loss /= len(data)

        # Add regularization
        loss += 0.5 * self.l2_regularization * (
            np.sum(self.team_strength_model.weights**2) +
            np.sum(self.contextual_weights**2)
        )

        return loss

    def _to_array(self, features):
        """Convert dict to array if needed."""
        if isinstance(features, dict):
            # Assume features dict has same keys as feature_names
            return np.array(list(features.values()))
        return features

    @staticmethod
    def _sigmoid(x):
        """Numerically stable sigmoid."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def get_team_strength_interpretation(self):
        """
        Get interpretation of what drives team strength.

        Returns:
            Dict mapping feature names to weights
        """
        return {
            name: weight
            for name, weight in zip(
                self.team_strength_model.feature_names,
                self.team_strength_model.weights
            )
        }
```

---

### Option B: Nonlinear Projection (Neural Network)

For capturing complex interactions between features.

#### Mathematical Form

```
s_i = NN(x_i) = W_2·ReLU(W_1·x_i + b_1) + b_2
```

Two-layer neural network with learned weights.

#### Code Implementation

```python
class NeuralTeamStrength:
    """
    Neural network mapping from team features to strength.

    Architecture:
        Input → Dense(hidden_dim, ReLU) → Dense(1) → Output
    """

    def __init__(self, feature_dim, hidden_dim=32):
        """
        Args:
            feature_dim: Number of input features
            hidden_dim: Hidden layer size
        """
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        # Layer 1: input → hidden
        self.W1 = np.random.randn(hidden_dim, feature_dim) * 0.1
        self.b1 = np.zeros(hidden_dim)

        # Layer 2: hidden → output
        self.W2 = np.random.randn(1, hidden_dim) * 0.1
        self.b2 = 0.0

    def compute_strength(self, team_features):
        """
        Forward pass through neural network.

        Args:
            team_features: Array of shape (feature_dim,)

        Returns:
            Team strength (scalar)
        """
        x = team_features

        # Layer 1 with ReLU activation
        h = np.dot(self.W1, x) + self.b1
        h = np.maximum(0, h)  # ReLU

        # Layer 2 (linear output)
        s = np.dot(self.W2, h) + self.b2
        return s[0]  # Return scalar

    def get_strength_difference(self, home_features, away_features):
        """Compute s_home - s_away."""
        s_home = self.compute_strength(home_features)
        s_away = self.compute_strength(away_features)
        return s_home - s_away

    def backward(self, home_features, away_features, error, learning_rate):
        """
        Backpropagation to update weights.

        Args:
            home_features: Home team input
            away_features: Away team input
            error: Prediction error (p - y)
            learning_rate: Step size
        """
        # Forward pass for home team
        h_home = np.maximum(0, np.dot(self.W1, home_features) + self.b1)

        # Forward pass for away team
        h_away = np.maximum(0, np.dot(self.W1, away_features) + self.b1)

        # Gradient of loss w.r.t. s_diff
        # error = p - y where p = sigmoid(s_diff + ...)
        d_loss_d_s = error

        # Gradient w.r.t. W2 and b2
        # s_home contributes +d_loss_d_s, s_away contributes -d_loss_d_s
        grad_W2 = d_loss_d_s * (h_home - h_away).reshape(-1, 1).T
        grad_b2 = d_loss_d_s

        # Backprop through ReLU for home team
        grad_h_home = d_loss_d_s * self.W2.flatten()
        grad_h_home[h_home == 0] = 0  # ReLU derivative

        # Backprop through ReLU for away team
        grad_h_away = -d_loss_d_s * self.W2.flatten()
        grad_h_away[h_away == 0] = 0

        # Gradient w.r.t. W1 and b1
        grad_W1 = (
            np.outer(grad_h_home, home_features) +
            np.outer(grad_h_away, away_features)
        )
        grad_b1 = grad_h_home + grad_h_away

        # Update parameters
        self.W2 -= learning_rate * grad_W2
        self.b2 -= learning_rate * grad_b2
        self.W1 -= learning_rate * grad_W1
        self.b1 -= learning_rate * grad_b1
```

**Pros of Neural Network**:
- Can learn nonlinear relationships (e.g., young + inexperienced = weak, but old + experienced = strong)
- Automatic feature interaction detection

**Cons**:
- More parameters to estimate
- Harder to interpret
- Risk of overfitting with limited AFL data

---

### Option C: Hybrid Linear + Nonlinear

Best of both worlds: linear baseline + nonlinear adjustments.

```python
class HybridTeamStrength:
    """
    Team strength = Linear component + Nonlinear adjustment

    s_i = w·x_i + NN(x_i)
    """

    def __init__(self, feature_dim, hidden_dim=16, alpha=0.7):
        """
        Args:
            alpha: Weight on linear vs nonlinear
                   0.7 = 70% linear, 30% nonlinear
        """
        self.linear = LinearTeamStrength(feature_dim)
        self.nonlinear = NeuralTeamStrength(feature_dim, hidden_dim)
        self.alpha = alpha

    def compute_strength(self, team_features):
        """Combine linear and nonlinear components."""
        s_linear = self.linear.compute_strength(team_features)
        s_nonlinear = self.nonlinear.compute_strength(team_features)

        s = self.alpha * s_linear + (1 - self.alpha) * s_nonlinear
        return s
```

---

## Feature Engineering for Solution 2

### Team-Level Features (Determine Strength)

These features define team quality and are used to compute `s_i`.

```python
def compute_team_strength_features(team, matches, players, current_date):
    """
    Compute features that determine team strength.

    Returns dict suitable for g(·) function.
    """
    features = {}

    # 1. Player Quality (Aggregate)
    team_players = get_current_roster(team, current_date)

    features['avg_fantasy_score'] = np.mean([
        player.rolling_avg_fantasy(n=6) for player in team_players
    ])

    features['total_disposals'] = np.sum([
        player.rolling_avg_disposals(n=6) for player in team_players
    ])

    features['total_experience'] = np.sum([
        player.games_played for player in team_players
    ])

    features['avg_age'] = np.mean([
        player.age for player in team_players
    ])

    # 2. Recent Form
    recent_matches = get_team_matches(team, last_n=10, before=current_date)

    features['win_rate_10'] = np.mean([m.win for m in recent_matches])
    features['avg_margin_10'] = np.mean([m.margin for m in recent_matches])
    features['avg_score_10'] = np.mean([m.score for m in recent_matches])
    features['avg_conceded_10'] = np.mean([m.opponent_score for m in recent_matches])

    # 3. Squad Depth
    features['squad_size'] = len(team_players)
    features['top_players_pct'] = percentage_of_elite_players(team_players)

    # 4. Coaching/Strategy (if available)
    features['coach_experience'] = team.coach.years_experience
    features['coaching_stability'] = team.coach.years_with_club

    return features
```

**Key Principle**: These features should capture **persistent team quality**, not match-specific circumstances.

---

### Contextual Features (Independent of Strength)

These are still used as additive adjustments.

```python
def compute_contextual_features(home_team, away_team, venue, match_date):
    """
    Compute match-specific contextual features.

    These are ORTHOGONAL to team strength.
    """
    features = {}

    # Travel & Logistics
    features['travel_distance'] = calculate_distance(away_team.city, venue.city)
    features['interstate_travel'] = int(away_team.state != venue.state)

    # Rest & Fatigue
    features['days_rest_diff'] = (
        days_since_last_match(home_team, match_date) -
        days_since_last_match(away_team, match_date)
    )

    # Venue-Specific
    features['venue_familiarity_home'] = (
        count_matches_at_venue(home_team, venue, last_n=20)
    )
    features['venue_familiarity_away'] = (
        count_matches_at_venue(away_team, venue, last_n=20)
    )

    # Injuries (count, not quality)
    features['home_outs'] = count_unavailable(home_team, match_date)
    features['away_outs'] = count_unavailable(away_team, match_date)

    return features
```

---

## Training Pipeline

### Data Preparation

```python
def prepare_training_data(matches_df, players_df):
    """
    Convert raw data to format for feature-derived model.

    Returns:
        List of training samples
    """
    training_data = []

    for _, match in matches_df.iterrows():
        # Compute team strength features
        home_features = compute_team_strength_features(
            match['home_team'],
            matches_df,
            players_df,
            match['date']
        )

        away_features = compute_team_strength_features(
            match['away_team'],
            matches_df,
            players_df,
            match['date']
        )

        # Compute contextual features
        contextual_features = compute_contextual_features(
            match['home_team'],
            match['away_team'],
            match['venue'],
            match['date']
        )

        # Outcome (1 = home win, 0 = away win)
        outcome = 1 if match['home_score'] > match['away_score'] else 0

        # Create training sample
        sample = {
            'home_features': home_features,
            'away_features': away_features,
            'contextual_features': contextual_features,
            'outcome': outcome,
            'match_id': match['mid'],
            'date': match['date']
        }

        training_data.append(sample)

    return training_data
```

### Training Script

```python
def train_feature_derived_model():
    """
    Complete training pipeline for feature-derived Bradley-Terry.
    """
    # Load raw data
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    players = pd.read_parquet(PROCESSED_DIR / "players.parquet")

    # Prepare training data
    print("Preparing training data...")
    training_data = prepare_training_data(matches, players)

    # Sort by date (temporal order)
    training_data.sort(key=lambda x: x['date'])

    # Temporal split: train on past, test on future
    split_idx = int(0.8 * len(training_data))
    train_data = training_data[:split_idx]
    test_data = training_data[split_idx:]

    print(f"Train samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")

    # Get feature dimensions
    sample = train_data[0]
    team_feature_names = list(sample['home_features'].keys())
    contextual_feature_names = list(sample['contextual_features'].keys())

    print(f"Team features: {len(team_feature_names)}")
    print(f"Contextual features: {len(contextual_feature_names)}")

    # Initialize model
    model = FeatureDerivedBradleyTerry(
        team_feature_names=team_feature_names,
        contextual_feature_names=contextual_feature_names,
        learning_rate=0.01,
        l2_regularization=0.01
    )

    # Train
    print("\nTraining model...")
    model.fit(train_data, max_iterations=1000, batch_size=128)

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_predictions = []
    test_actuals = []

    for sample in test_data:
        prob = model.predict_proba(
            sample['home_features'],
            sample['away_features'],
            sample['contextual_features']
        )
        test_predictions.append(prob)
        test_actuals.append(sample['outcome'])

    test_predictions = np.array(test_predictions)
    test_actuals = np.array(test_actuals)

    # Metrics
    accuracy = np.mean((test_predictions > 0.5) == test_actuals)
    log_loss = -np.mean(
        test_actuals * np.log(test_predictions + 1e-10) +
        (1 - test_actuals) * np.log(1 - test_predictions + 1e-10)
    )

    print(f"\nTest Accuracy: {accuracy:.1%}")
    print(f"Test Log Loss: {log_loss:.4f}")

    # Interpretation
    print("\nTeam Strength Drivers:")
    interpretation = model.get_team_strength_interpretation()
    for feature, weight in sorted(
        interpretation.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    ):
        print(f"  {feature:30s}: {weight:+.4f}")

    # Save model
    model_path = MODELS_DIR / "feature_derived_bt_model.pkl"
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")

    return model, test_predictions, test_actuals
```

---

## Making Predictions

### Prediction Interface

```python
def predict_match(model, home_team, away_team, venue, match_date):
    """
    Predict match outcome using feature-derived model.

    Args:
        model: Trained FeatureDerivedBradleyTerry instance
        home_team: Home team name
        away_team: Away team name
        venue: Venue name
        match_date: Date of match

    Returns:
        Dict with prediction and interpretation
    """
    # Load historical data
    matches = load_matches_data()
    players = load_players_data()

    # Compute team strength features
    home_features = compute_team_strength_features(
        home_team, matches, players, match_date
    )
    away_features = compute_team_strength_features(
        away_team, matches, players, match_date
    )

    # Compute contextual features
    contextual_features = compute_contextual_features(
        home_team, away_team, venue, match_date
    )

    # Predict
    prob_home_win = model.predict_proba(
        home_features, away_features, contextual_features
    )

    # Compute team strengths for interpretation
    s_home = model.team_strength_model.compute_strength(home_features)
    s_away = model.team_strength_model.compute_strength(away_features)

    # Contextual adjustment
    contextual_x = np.array([
        contextual_features[name]
        for name in model.contextual_feature_names
    ])
    contextual_logit = np.dot(model.contextual_weights, contextual_x)

    # Build detailed prediction
    result = {
        'home_team': home_team,
        'away_team': away_team,
        'venue': venue,
        'prob_home_win': prob_home_win,
        'prob_away_win': 1 - prob_home_win,

        # Interpretation
        'home_strength': s_home,
        'away_strength': s_away,
        'strength_advantage': s_home - s_away,
        'home_advantage': model.home_advantage,
        'contextual_adjustment': contextual_logit,

        # Feature breakdown
        'home_features': home_features,
        'away_features': away_features,
        'contextual_features': contextual_features
    }

    return result


def print_prediction_breakdown(result):
    """Pretty print prediction with full breakdown."""

    print(f"\n{'='*60}")
    print(f"MATCH PREDICTION: {result['home_team']} vs {result['away_team']}")
    print(f"Venue: {result['venue']}")
    print(f"{'='*60}")

    print(f"\nPREDICTION:")
    print(f"  Home Win: {result['prob_home_win']:.1%}")
    print(f"  Away Win: {result['prob_away_win']:.1%}")

    print(f"\nSTRENGTH BREAKDOWN:")
    print(f"  {result['home_team']} Strength: {result['home_strength']:+.3f}")
    print(f"  {result['away_team']} Strength: {result['away_strength']:+.3f}")
    print(f"  Strength Advantage: {result['strength_advantage']:+.3f}")

    print(f"\nADJUSTMENTS:")
    print(f"  Home Advantage: {result['home_advantage']:+.3f}")
    print(f"  Contextual: {result['contextual_adjustment']:+.3f}")

    print(f"\nHOME TEAM QUALITY DRIVERS:")
    for feature, value in result['home_features'].items():
        print(f"  {feature:30s}: {value:.2f}")

    print(f"\nAWAY TEAM QUALITY DRIVERS:")
    for feature, value in result['away_features'].items():
        print(f"  {feature:30s}: {value:.2f}")

    print(f"\nMATCH CONTEXT:")
    for feature, value in result['contextual_features'].items():
        print(f"  {feature:30s}: {value:.2f}")
```

---

## Example Usage

```python
# Train model
model, test_preds, test_actuals = train_feature_derived_model()

# Make prediction for Round 5, 2024
prediction = predict_match(
    model=model,
    home_team='Collingwood',
    away_team='Carlton',
    venue='M.C.G.',
    match_date='2024-04-15'
)

# Print detailed breakdown
print_prediction_breakdown(prediction)
```

**Example Output**:
```
============================================================
MATCH PREDICTION: Collingwood vs Carlton
Venue: M.C.G.
============================================================

PREDICTION:
  Home Win: 64.2%
  Away Win: 35.8%

STRENGTH BREAKDOWN:
  Collingwood Strength: +1.856
  Carlton Strength: +1.234
  Strength Advantage: +0.622

ADJUSTMENTS:
  Home Advantage: +0.150
  Contextual: -0.025

HOME TEAM QUALITY DRIVERS:
  avg_fantasy_score             : 92.30
  total_disposals               : 412.50
  total_experience              : 1847.00
  avg_age                       : 26.80
  win_rate_10                   : 0.70
  avg_margin_10                 : +15.20

AWAY TEAM QUALITY DRIVERS:
  avg_fantasy_score             : 88.50
  total_disposals               : 395.20
  total_experience              : 1592.00
  avg_age                       : 25.40
  win_rate_10                   : 0.60
  avg_margin_10                 : +8.50

MATCH CONTEXT:
  travel_distance               : 0.00 km
  interstate_travel             : 0.00
  days_rest_diff                : 0.00
  venue_familiarity_home        : 8.00
  venue_familiarity_away        : 7.00
  home_outs                     : 1.00
  away_outs                     : 2.00
```

---

## Advantages of This Approach

### 1. Interpretability at Multiple Levels

**Team Level**:
```python
# Which teams are strongest?
rankings = [
    (team, model.compute_strength(team_features))
    for team, team_features in all_teams.items()
]
rankings.sort(key=lambda x: x[1], reverse=True)
```

**Feature Level**:
```python
# What makes teams strong?
weights = model.get_team_strength_interpretation()
# → "avg_fantasy_score" has weight +0.15
# → "total_experience" has weight +0.08
```

**Player Level**:
```python
# How does losing Player X affect strength?
original_strength = model.compute_strength(team_features)
team_features_without_X = recompute_without_player(X)
reduced_strength = model.compute_strength(team_features_without_X)

impact = reduced_strength - original_strength
# → "Losing Player X reduces team strength by 0.3"
```

### 2. Automatic Injury Adjustment

When key players are injured, team strength automatically decreases:

```python
# Before injury
home_features = {'avg_fantasy_score': 92.0, ...}
s_home = 1.85

# After injury (star player out)
home_features = {'avg_fantasy_score': 87.5, ...}
s_home = 1.62  # Automatically lower

# Prediction updates automatically
```

### 3. Generalization to New Teams

Can predict for teams with no historical match data:

```python
# New expansion team
new_team_features = compute_team_strength_features(
    'Tasmania Devils',  # No match history
    players=expansion_draft_players
)

s_new = model.compute_strength(new_team_features)
# → Can predict without historical outcomes
```

### 4. Season-Long Evolution

Team strength evolves naturally as features change:

```python
# Plot Collingwood strength over 2024 season
strengths = []
for round_num in range(1, 24):
    features = compute_team_strength_features(
        'Collingwood',
        current_round=round_num
    )
    s = model.compute_strength(features)
    strengths.append(s)

plt.plot(strengths, label='Collingwood')
# Shows smooth evolution as form/injuries change
```

---

## Comparison: Feature-Derived vs Pure Bradley-Terry

| Aspect | Pure BT | Feature-Derived BT |
|--------|---------|-------------------|
| **Parameters** | 18 (one s_i per team) | ~50 (weights for g(·)) |
| **Team Strength** | Learned from outcomes | Computed from features |
| **Player Data** | Not used | Essential |
| **Injury Modeling** | Implicit | Explicit |
| **New Teams** | Can't predict | Can predict |
| **Interpretability** | Team rankings | Teams + features + players |
| **Training Complexity** | Low | Medium |
| **Prediction Complexity** | Low (just team IDs) | High (needs feature computation) |
| **Expected Accuracy** | Higher (71.5% benchmark) | Potentially lower (more parameters) |

---

## Implementation Timeline

### Week 1: Core Implementation
- [ ] Day 1-2: Implement `LinearTeamStrength` class
- [ ] Day 3-4: Implement `FeatureDerivedBradleyTerry` class
- [ ] Day 5: Create `compute_team_strength_features()` function
- [ ] Day 6-7: Write unit tests

### Week 2: Integration & Training
- [ ] Day 1-2: Build `prepare_training_data()` pipeline
- [ ] Day 3-4: Implement training loop with temporal splits
- [ ] Day 5-6: Train on full dataset
- [ ] Day 7: Evaluate and compare to baseline

### Week 3: Enhancement (Optional)
- [ ] Day 1-3: Implement neural network version (Option B)
- [ ] Day 4-5: Hyperparameter tuning
- [ ] Day 6-7: Feature selection / ablation studies

### Week 4: Deployment
- [ ] Day 1-2: Create prediction interface
- [ ] Day 3-4: Integration with existing pipeline
- [ ] Day 5-6: Documentation
- [ ] Day 7: Deploy to production

---

## Expected Outcomes

### Conservative Estimate
- **Accuracy**: 68-69% (slight improvement over 67.4%)
- **Reason**: More parameters to fit with limited data
- **Benefit**: Rich interpretability at player level

### Optimistic Estimate
- **Accuracy**: 70-71% (close to benchmark)
- **Reason**: Nonlinear interactions capture complex relationships
- **Benefit**: Both accuracy AND interpretability

### Most Likely
- **Accuracy**: 68.5% (+1.1 percentage points)
- **Reason**: Moderate complexity increase
- **Benefit**: Strong player-level insights justify small accuracy gain

---

## Recommendation

### When to Use Feature-Derived Approach

✅ **Use this if**:
- Player-level insights are critical to stakeholders
- Need to model injury impacts explicitly
- Want to explain WHY teams are strong/weak
- Have reliable player-level data pipeline
- Can accept slightly lower accuracy for interpretability

❌ **Don't use this if**:
- Maximizing accuracy is the only goal → Use Pure BT
- Player data quality is poor → Use Pure BT
- Want simplest possible model → Use Pure BT

### My Recommendation

**Start with Pure Bradley-Terry** (Solution 1), then:
1. If accuracy reaches 70%+ → Stay with Pure BT (simplest)
2. If accuracy plateaus at 68% → Try Feature-Derived BT to see if player features help
3. Compare both on YOUR data before deciding

**Rationale**: The 71.5% benchmark uses Pure BT, so that's most likely to reach target accuracy. Feature-Derived BT is valuable if player insights are worth ~1-2% accuracy tradeoff.

---

## Summary

Solution 2 (Feature-Derived Team Strengths) addresses the identification problem by making team strength an **explicit function of observable features**:

- `s_i = g(fantasy, disposals, experience, ...)` instead of independent parameters
- No redundancy: features → strength → prediction (clean causal chain)
- Preserves player-level interpretability
- Enables injury modeling and new team predictions
- Trade-off: More complex, potentially lower accuracy

**Next Steps**: Implement linear version first (simplest), validate on your data, then decide whether to keep or switch to Pure BT based on empirical results.
