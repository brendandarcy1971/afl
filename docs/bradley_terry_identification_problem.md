# Bradley-Terry Hybrid Model: Identification Problem

**Date**: December 7, 2025
**Issue**: Feature-Team Strength Correlation in Hybrid Architecture

---

## The Problem You've Identified

### The Core Issue

In the hybrid model:
```
P(home_win) = sigmoid(s_home - s_away + H + β·X_features)
```

**Problem**: The features (fantasy scores, win rates, etc.) are **derived from team performance**, so they're inherently correlated with team strength!

**Example**:
- Collingwood has high `s_home = 2.3` (strong team)
- Collingwood also has high `net_fantasy6` (because strong teams have good players)
- The model might "double count" Collingwood's strength

### Mathematical Identification Problem

**Redundancy**:
```
Good teams have:
  - High s_i (team embedding)
  - High feature values (fantasy scores, win rates)

Bad teams have:
  - Low s_i
  - Low feature values

Result: s_i and features are COLLINEAR
```

This causes:
1. **Non-identifiability**: Infinite parameter combinations give same predictions
2. **Unstable training**: Gradients fight each other
3. **Unclear interpretation**: Is prediction due to s_i or features?

### Concrete Example

**Match**: Collingwood (home) vs North Melbourne (away)

**Scenario 1**: Model relies on team strengths
```
s_Collingwood = 2.5
s_NorthMelbourne = -1.0
Feature component ≈ 0
→ logit = 2.5 - (-1.0) + 0.15 + 0 = 3.65
```

**Scenario 2**: Model relies on features
```
s_Collingwood = 0.0
s_NorthMelbourne = 0.0
net_fantasy6 = 2.5 (Collingwood much better)
→ logit = 0 - 0 + 0.15 + 2.5 = 2.65
```

**Problem**: Both are valid! Model can't decide which explanation is "correct".

---

## Why This Happens

### Feature-Strength Coupling

Your current features are **team quality proxies**:

```python
# Current features
net_fantasy6 = home_team_fantasy - away_team_fantasy
net_disposal6 = home_team_disposals - away_team_disposals
net_win_rate20 = home_team_wins - away_team_wins
```

These are **alternative representations of team strength**, not independent information!

**Analogy**:
```
It's like trying to predict:
  P(A > B) = f(height_A - height_B, weight_A - weight_B, strength_A - strength_B)

All three features measure "size", so they're redundant.
```

---

## Three Solutions

### Solution 1: Pure Bradley-Terry (Recommended for Maximum Accuracy) ⭐

**Idea**: Remove feature redundancy by using ONLY team strengths + contextual features.

#### Architecture
```
P(home_win) = sigmoid(s_home - s_away + H_venue + contextual_features)

where contextual_features = things that AREN'T team quality:
  - Travel distance
  - Days since last match (fatigue)
  - Weather conditions
  - Time of day (night games)
  - Playoff round indicators
  - Injuries (number of outs, not quality)
```

#### What to Remove
❌ **Remove** (team quality proxies):
- `net_fantasy6` - This is just s_home - s_away in disguise
- `net_disposal6` - Correlated with team strength
- `net_win_rate20` - Directly measures team quality
- `net_scoring_shots` - Team strength proxy

✅ **Keep** (contextual/orthogonal):
- `away_team_travel` → Upgrade to travel distance
- `days_rest` - Fatigue independent of team strength
- `venue_specific_advantage` - Geelong at Kardinia Park
- `player_outs` - Count of missing players (not quality-weighted)
- `recent_form_deviation` - Is team over/underperforming expectation?

#### Code Changes

**File**: `src/data_processing/feature_engineering/team_features.py`

```python
def create_contextual_features(home_team, away_team, venue, match_date):
    """
    Create features that are ORTHOGONAL to team strength.

    These capture match-specific conditions, not team quality.
    """
    features = {}

    # 1. Travel & Logistics
    features['travel_distance_km'] = calculate_travel_distance(
        away_team.home_city, venue.city
    )
    features['interstate_travel'] = int(
        away_team.state != venue.state
    )
    features['timezone_change'] = calculate_timezone_diff(
        away_team.home_city, venue.city
    )

    # 2. Rest & Fatigue
    features['home_days_rest'] = days_since_last_match(home_team, match_date)
    features['away_days_rest'] = days_since_last_match(away_team, match_date)
    features['days_rest_differential'] = (
        features['home_days_rest'] - features['away_days_rest']
    )

    # 3. Venue-Specific
    features['home_team_at_fortress'] = int(
        home_team == venue.primary_tenant and venue.is_fortress
    )
    # Example: Geelong at Kardinia Park

    features['dome_stadium'] = int(venue.roof_type == 'dome')
    features['high_altitude'] = int(venue.elevation > 500)

    # 4. Match Context
    features['finals_match'] = int(match_date.round_type == 'finals')
    features['round_number'] = match_date.round  # Early vs late season
    features['night_game'] = int(match_date.time.hour >= 19)

    # 5. Squad Availability (NOT quality-weighted)
    features['home_players_out'] = count_unavailable_players(home_team, match_date)
    features['away_players_out'] = count_unavailable_players(away_team, match_date)
    features['net_players_out'] = (
        features['home_players_out'] - features['away_players_out']
    )

    # 6. Recent Form DEVIATION (not absolute)
    # This captures "are they over/underperforming their strength?"
    home_expected_wins = calculate_expected_wins(home_team, last_n=5)
    home_actual_wins = count_actual_wins(home_team, last_n=5)
    features['home_form_deviation'] = home_actual_wins - home_expected_wins

    away_expected_wins = calculate_expected_wins(away_team, last_n=5)
    away_actual_wins = count_actual_wins(away_team, last_n=5)
    features['away_form_deviation'] = away_actual_wins - away_expected_wins

    return features
```

**Key Principle**: Features should answer "What makes THIS match different?" not "Which team is better?"

#### Why This Works

**Team strengths (s_i)** answer: "Who is the better team?"
**Contextual features** answer: "What match-specific factors matter?"

These are **orthogonal** - they don't overlap.

**Example**:
```
Collingwood vs Carlton at MCG, 6-day break for both, no travel

s_Collingwood = 2.3 (strong team)
s_Carlton = 1.8 (good team)
H_MCG = 0.08 (slight home advantage at MCG)
travel_distance = 0 km (both Melbourne teams)
days_rest_diff = 0 (equal rest)

logit = 2.3 - 1.8 + 0.08 + 0·β_travel + 0·β_rest
     = 0.5 + 0.08
     = 0.58

P(Collingwood win) = sigmoid(0.58) = 64%

Interpretation: Collingwood favored due to TEAM STRENGTH,
not travel or fatigue.
```

---

### Solution 2: Feature-Derived Team Strengths (Your Suggestion)

**Idea**: Make team strengths a **function of features** instead of independent parameters.

#### Architecture
```
s_home = g(home_team_features)  # Neural network or linear function
s_away = g(away_team_features)

P(home_win) = sigmoid(s_home - s_away + H + contextual_features)
```

#### Implementation

**Option A: Linear Projection**
```python
# Team strength is weighted sum of player stats
s_i = w_fantasy · team_fantasy + w_disposal · team_disposal + w_experience · team_experience
```

**Option B: Neural Network**
```python
# Learn nonlinear mapping from features to strength
s_i = NN(team_fantasy, team_disposal, team_experience, ...)
```

#### Code Example

```python
class FeatureDerivedTeamStrength:
    """Derive team strength from observable features."""

    def __init__(self, feature_dim):
        # Weights for linear projection
        self.feature_weights = np.zeros(feature_dim)

    def compute_strength(self, team_features):
        """
        Compute team strength from features.

        Args:
            team_features: [fantasy_score, disposals, experience, ...]

        Returns:
            Team strength (scalar)
        """
        return np.dot(team_features, self.feature_weights)

    def predict_match(self, home_features, away_features, venue_features):
        """
        Predict match outcome using feature-derived strengths.
        """
        s_home = self.compute_strength(home_features)
        s_away = self.compute_strength(away_features)

        # Contextual adjustment (travel, fatigue, etc.)
        contextual_logit = np.dot(venue_features, self.contextual_weights)

        logit = s_home - s_away + self.home_advantage + contextual_logit
        return sigmoid(logit)
```

#### Pros
✅ No identification problem (strengths determined by features)
✅ Keeps player-level data in model
✅ Explicitly models s_i = f(features)

#### Cons
❌ More complex than pure Bradley-Terry
❌ Loses interpretability (can't rank teams independently)
❌ Requires player data at prediction time
❌ May not reach 71.5% accuracy (introduces complexity)

---

### Solution 3: Hierarchical Model with Regularization

**Idea**: Allow BOTH team strengths and features, but **regularize** to prevent redundancy.

#### Architecture
```
P(home_win) = sigmoid(α·(s_home - s_away + H) + (1-α)·(β·X_features))

where α controls team-vs-feature reliance:
  α = 1.0 → Pure Bradley-Terry
  α = 0.0 → Pure feature-based
  α = 0.7 → Mostly team strengths, some feature adjustment
```

#### Implementation

```python
class HierarchicalBradleyTerry:
    """Hybrid model with explicit mixing parameter."""

    def __init__(self, alpha=0.8):
        """
        Args:
            alpha: Weight on team strength component (0-1)
                   Higher α = more reliance on s_i, less on features
        """
        self.alpha = alpha
        self.team_embeddings = None
        self.feature_weights = None

    def compute_logit(self, home_team, away_team, features):
        """
        Weighted combination of team and feature components.
        """
        # Team component
        team_logit = (
            self.team_embeddings.get_strength(home_team) -
            self.team_embeddings.get_strength(away_team) +
            self.home_advantage
        )

        # Feature component
        feature_logit = np.dot(features, self.feature_weights)

        # Hierarchical combination
        total_logit = self.alpha * team_logit + (1 - self.alpha) * feature_logit

        return total_logit, team_logit, feature_logit  # Return breakdown
```

#### Training Strategy

**Stage 1**: Train team strengths with α=1.0 (pure BT)
```python
# Learn baseline team strengths from match outcomes only
model.alpha = 1.0
model.fit(team_ids, outcomes)
```

**Stage 2**: Freeze team strengths, train features with α=0.2
```python
# Learn what features add beyond team quality
model.alpha = 0.2
model.team_embeddings.freeze()  # Don't update s_i
model.fit(team_ids, features, outcomes)
```

**Stage 3**: Joint fine-tuning with α=0.7
```python
# Allow both to adjust slightly
model.alpha = 0.7
model.team_embeddings.unfreeze()
model.fit(team_ids, features, outcomes)
```

#### Why This Works

**Regularization via α**:
- α=0.8 forces model to use team strengths as **primary signal**
- Features can only contribute if they add **unique information**
- Prevents features from "stealing" predictive power from s_i

**Interpretability**:
```python
# For any prediction, you can decompose:
total_logit = 0.58
  = 0.8 × 0.65 (team strength component)
  + 0.2 × 0.25 (feature adjustment)

"Collingwood wins 64% due mostly to team quality (80%),
 with small boost from recent form (20%)"
```

---

## Recommendation: Which Solution?

### For Maximum Accuracy → Solution 1 (Pure BT) ⭐⭐⭐

**Why**:
- **Occam's Razor**: Simpler models generalize better with limited data
- **Bradley-Terry benchmark (71.5%) uses this approach**
- No identification issues
- Most interpretable

**When to use**:
- Goal is maximizing win/loss accuracy
- Want interpretable team rankings
- Willing to lose player-level insights

**Tradeoff**: Lose granular player analysis

---

### For Player Insights → Solution 2 (Feature-Derived) ⭐⭐

**Why**:
- Keeps player data in model
- No identification problem (s_i explicitly derived)
- Can still analyze player contributions

**When to use**:
- Need to explain "which players drove the win?"
- Want to model injury impacts explicitly
- Stakeholders value player-level insights

**Tradeoff**: More complex, may not hit 71.5% accuracy

---

### For Best of Both → Solution 3 (Hierarchical) ⭐⭐

**Why**:
- Balances team strengths and features
- α parameter controls tradeoff
- Can validate importance of features empirically

**When to use**:
- Uncertain which approach is best
- Want to measure feature contribution
- Have time for multi-stage training

**Tradeoff**: More complex training procedure

---

## Empirical Test: Which Features Add Value?

### Experiment Design

Train three models on your data:

**Model A: Pure Bradley-Terry**
```python
logit = s_home - s_away + H_venue + β·contextual_features
# Only non-team-quality features
```

**Model B: Feature-Derived Strengths**
```python
s_home = f(home_features)
logit = s_home - s_away + H_venue + β·contextual_features
```

**Model C: Hybrid with α=0.8**
```python
logit = 0.8·(s_home - s_away + H) + 0.2·(β·all_features)
```

**Compare**:
1. Test accuracy
2. Calibration (ECE)
3. Interpretability (Spearman rank correlation with AFL ladder)
4. Prediction decomposition (what % due to s_i vs features?)

### Hypothesis

**Prediction**:
- Model A (Pure BT) will have **highest accuracy** (closest to 71.5% benchmark)
- Model B (Feature-Derived) will have **moderate accuracy** but **best player insights**
- Model C (Hybrid) will **land in between**, with most **flexibility**

**Why**: AFL has limited sample size (~200 games/season), so simpler models (fewer parameters) generalize better.

---

## Practical Recommendation

### Phase 1: Start with Pure Bradley-Terry (Solution 1)

**Week 1-2**: Implement pure BT model
```python
features = [
    'travel_distance_km',
    'days_rest_differential',
    'venue_specific_advantage',
    'players_out_differential',
    'form_deviation'
]

logit = s_home - s_away + H_venue + β·features
```

**Validate**: Does this reach 69-71% accuracy?

---

### Phase 2: Ablation Study

**Week 3**: Test whether player features help
```python
# A. Pure BT (no player features)
logit_A = s_home - s_away + H

# B. BT + contextual
logit_B = s_home - s_away + H + β·contextual

# C. BT + contextual + player features (hierarchical, α=0.8)
logit_C = 0.8·(s_home - s_away + H) + 0.2·(β·player_features)
```

**Compare accuracy**: Is C better than B? If yes, keep player features. If no, drop them.

---

### Phase 3: Decision Point

**If Model C > Model B**:
- Player features add value beyond team strength
- Keep hierarchical model
- Tune α for optimal balance

**If Model C ≈ Model B**:
- Player features redundant with s_i
- Use pure BT (simpler is better)
- Focus on contextual features only

---

## Code Example: Contextual Features vs Team Features

### Current Features (CORRELATED with s_i) ❌
```python
# These measure "which team is better?" - redundant with s_i
features = {
    'net_fantasy6': home_fantasy - away_fantasy,  # Team quality proxy
    'net_disposal6': home_disposal - away_disposal,  # Quality proxy
    'net_win_rate20': home_wins - away_wins,  # Direct quality measure
    'net_scoring_shots': home_scoring - away_scoring,  # Quality proxy
}
```

### Contextual Features (ORTHOGONAL to s_i) ✅
```python
# These measure "what makes THIS match unique?" - independent of s_i
features = {
    # Logistics
    'travel_distance': calculate_distance(away_team_city, venue_city),
    'timezone_change': abs(away_tz - venue_tz),
    'interstate': int(away_state != venue_state),

    # Fatigue
    'days_rest_diff': home_days_rest - away_days_rest,
    'back_to_back': int(min(home_days_rest, away_days_rest) <= 5),

    # Venue
    'fortress_advantage': int(home_team in venue.dominant_teams),
    'dome_stadium': int(venue.roof == 'dome'),
    'surface_type': venue.grass_type,  # Fast vs slow ground

    # Context
    'finals_match': int(round_type == 'finals'),
    'elimination_pressure': int(both_teams_need_win_for_finals),
    'rivalry_match': int((home_team, away_team) in historic_rivalries),

    # Squad (count, not quality)
    'home_outs': len(home_unavailable_players),
    'away_outs': len(away_unavailable_players),
    'net_outs': home_outs - away_outs,

    # Weather (if available)
    'rain_expected': int(forecast.rain > 50),
    'temperature': weather.temp_celsius,
    'wind_speed': weather.wind_kph,
}
```

**Key Difference**: Contextual features don't tell you "who is better overall" - they tell you "what situational factors matter for THIS specific matchup."

---

## Summary

### Your Intuition is Correct! ✅

Yes, current features (fantasy scores, disposals, win rates) are **highly correlated** with team strength. This creates:
1. Identification problems
2. Unstable training
3. Unclear interpretation

### The Solution

**Option 1 (Recommended)**: Use Pure Bradley-Terry with ONLY contextual features
- Remove team quality proxies (fantasy, disposals, win rate)
- Keep match-specific factors (travel, fatigue, venue)
- Maximize accuracy + interpretability

**Option 2**: Make team strengths a function of features
- s_i = f(fantasy, disposals, experience)
- Keeps player insights
- More complex

**Option 3**: Hierarchical model with mixing parameter α
- Balance team strengths and features
- Regularization prevents redundancy
- Empirically test feature value

### Next Steps

1. **Implement Solution 1 first** (pure BT + contextual features)
2. **Measure accuracy** on temporal test split
3. **If it reaches 69-71%**, you're done
4. **If not**, try Solution 3 (hierarchical) to see if player features help

The pure Bradley-Terry approach (Solution 1) is most likely to reach the 71.5% benchmark, because that's what the published models use!
