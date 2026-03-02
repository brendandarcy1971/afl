# How `net_fantasy6` Works: Current vs Feature-Derived Model

**Date**: December 7, 2025

---

## The Key Question

**How is `net_fantasy6` treated differently in the old model vs the new feature-derived model?**

---

## Example Match: Collingwood vs Carlton

### Raw Data (After Feature Engineering)

```python
# From your feature engineering pipeline:
fantasy6_home = 1847.5  # Collingwood's aggregated fantasy scores
fantasy6_away = 1592.3  # Carlton's aggregated fantasy scores

# Your current code computes:
net_fantasy6 = fantasy6_home - fantasy6_away
             = 1847.5 - 1592.3
             = 255.2
```

---

## Current Model (Custom Logistic Regression)

### What the Model Learns

**Training sees**:
```python
X = [
    net_fantasy6 = 255.2,    # Differential
    net_disposal6 = 17.6,     # Differential
    net_team_won = 1.6,       # Differential
    ...
]
y = 1  # Home team won
```

**Model learns**:
```python
# Train to find coefficients β that maximize:
# P(y=1) = sigmoid(β₁·net_fantasy6 + β₂·net_disposal6 + ...)

# After training, might get:
β₁ = 0.0023  # Coefficient for net_fantasy6
```

### Prediction for New Match

```python
# For Collingwood vs Carlton
net_fantasy6 = 255.2

# Contribution to logit:
logit_contribution = β₁ × net_fantasy6
                   = 0.0023 × 255.2
                   = 0.587

# Total logit (simplified):
logit = 0.587 + (other features...)
P(home_win) = sigmoid(logit)
```

### Interpretation

**What does β₁ = 0.0023 mean?**
- "For each unit increase in `net_fantasy6`, the log-odds of home winning increases by 0.0023"
- But what is a "unit" of `net_fantasy6`? It's arbitrary!
- **No direct team strength interpretation**

**Problem**:
- Can't say "Collingwood is X strong, Carlton is Y strong"
- Only know "Collingwood is 255.2 units better in fantasy6"
- The coefficient β₁ applies to the *differential*, not to team quality directly

---

## Feature-Derived Model

### What the Model Learns

**Training sees**:
```python
home_features = [
    fantasy6_home = 1847.5,
    disposal6_home = 412.8,
    team_won_home = 6.8,
    ...
]

away_features = [
    fantasy6_away = 1592.3,
    disposal6_away = 395.2,
    team_won_away = 5.2,
    ...
]

y = 1  # Home team won
```

**Model learns**:
```python
# Train to find weights w that maximize:
# s_home = w₁·fantasy6_home + w₂·disposal6_home + ...
# s_away = w₁·fantasy6_away + w₂·disposal6_away + ...  (SAME weights!)
# P(y=1) = sigmoid(s_home - s_away + H)

# After training, might get:
w₁ = 0.0012  # Weight for fantasy6 (applies to BOTH teams)
```

### Prediction for New Match

```python
# For Collingwood (home)
s_home = w₁ × fantasy6_home + w₂ × disposal6_home + ...
       = 0.0012 × 1847.5 + 0.0005 × 412.8 + ...
       = 2.217 + 0.206 + ...
       = 1.856  # Collingwood's total strength

# For Carlton (away)
s_away = w₁ × fantasy6_away + w₂ × disposal6_away + ...
       = 0.0012 × 1592.3 + 0.0005 × 395.2 + ...
       = 1.911 + 0.198 + ...
       = 1.234  # Carlton's total strength

# Bradley-Terry structure
s_diff = s_home - s_away
       = 1.856 - 1.234
       = 0.622

# Contribution from fantasy6 specifically:
fantasy6_contribution = w₁ × (fantasy6_home - fantasy6_away)
                      = 0.0012 × (1847.5 - 1592.3)
                      = 0.0012 × 255.2
                      = 0.306

# Total logit:
logit = s_diff + H
      = 0.622 + 0.152
      = 0.774

P(home_win) = sigmoid(0.774) = 68.4%
```

### Interpretation

**What does w₁ = 0.0012 mean?**
- "Each unit of `fantasy6` contributes 0.0012 to team strength"
- Collingwood gets +2.217 strength from fantasy6
- Carlton gets +1.911 strength from fantasy6
- **Direct team strength values!**

**Benefits**:
- Can say "Collingwood strength = 1.856, Carlton strength = 1.234"
- Can rank all 18 teams by strength
- Can trace back: "Collingwood's strength comes from fantasy6 (+2.217), disposals (+0.206), etc."

---

## Side-by-Side Comparison

### Same Match, Different Treatments

| Aspect | Current Model | Feature-Derived Model |
|--------|---------------|----------------------|
| **Input** | `net_fantasy6 = 255.2` | `fantasy6_home = 1847.5`<br>`fantasy6_away = 1592.3` |
| **Parameter** | `β₁ = 0.0023` (coefficient on differential) | `w₁ = 0.0012` (weight for fantasy6) |
| **Computation** | `0.0023 × 255.2 = 0.587` | Home: `0.0012 × 1847.5 = 2.217`<br>Away: `0.0012 × 1592.3 = 1.911`<br>Diff: `2.217 - 1.911 = 0.306` |
| **Output** | Contribution to logit | Team strengths → difference |
| **Interpretation** | Opaque coefficient | Team quality in comparable units |

---

## Mathematical Relationship

### Are They Equivalent?

**At prediction time, mathematically they CAN be equivalent:**

**Current Model**:
```
logit = β₁·(fantasy6_home - fantasy6_away) + ...
      = β₁·fantasy6_home - β₁·fantasy6_away + ...
```

**Feature-Derived Model**:
```
logit = (w₁·fantasy6_home + ...) - (w₁·fantasy6_away + ...) + H
      = w₁·fantasy6_home - w₁·fantasy6_away + ... + H
```

**They look similar!** Both compute `(home_component - away_component)`

### Key Difference: The Constraint

**Current Model**:
- β₁ for `net_fantasy6` is INDEPENDENT of β₂ for `net_disposal6`, etc.
- No constraint that "these all measure team quality"
- Model can assign ANY coefficient to each differential

**Feature-Derived Model**:
- w₁ for `fantasy6` is THE SAME for both home and away
- w₂ for `disposal6` is THE SAME for both home and away
- **Constraint**: All features contribute to a unified "team strength"
- This constraint forces interpretability

---

## Concrete Example: Why Constraint Matters

### Scenario: Two Matches

**Match A**: Strong Home (1800 fantasy) vs Weak Away (1200 fantasy)
- `net_fantasy6 = +600`

**Match B**: Weak Home (1200 fantasy) vs Strong Away (1800 fantasy)
- `net_fantasy6 = -600`

### Current Model Behavior

```python
# Model might learn:
β₁ = 0.0023

# Match A
logit_A = 0.0023 × 600 = 1.38  → P(home_win) = 79.9%

# Match B
logit_B = 0.0023 × (-600) = -1.38  → P(home_win) = 20.1%
```

**Looks reasonable!** But the coefficient doesn't tell us:
- Is 1800 fantasy "strong" or "average"?
- Is 1200 fantasy "weak" or "moderate"?

### Feature-Derived Model Behavior

```python
# Model learns:
w₁ = 0.0012

# Match A
s_home_A = 0.0012 × 1800 = 2.16  # Strong team
s_away_A = 0.0012 × 1200 = 1.44  # Weak team
logit_A = 2.16 - 1.44 + 0.15 = 0.87  → P(home_win) = 70.5%

# Match B
s_home_B = 0.0012 × 1200 = 1.44  # Weak team
s_away_B = 0.0012 × 1800 = 2.16  # Strong team
logit_B = 1.44 - 2.16 + 0.15 = -0.57  → P(home_win) = 36.1%
```

**Now we can interpret**:
- 1800 fantasy → strength of 2.16 (strong)
- 1200 fantasy → strength of 1.44 (weak)
- These values are **consistent across matches**

---

## The Identification Problem (Why It Matters)

### Current Model: No Constraint

**The model could learn**:

**Option 1**:
```python
β_fantasy = 0.0023  # High coefficient
β_disposal = 0.0001  # Low coefficient
# Model says: "Fantasy matters a lot, disposals don't"
```

**Option 2**:
```python
β_fantasy = 0.0001  # Low coefficient
β_disposal = 0.0023  # High coefficient
# Model says: "Disposals matter a lot, fantasy doesn't"
```

**Both could give similar predictions!** But they tell contradictory stories.

### Feature-Derived Model: Enforces Consistency

**The model must learn**:
```python
w_fantasy = 0.0012  # Weight on fantasy6
w_disposal = 0.0005  # Weight on disposal6

# These apply to BOTH teams consistently
# If fantasy6=1800 gives strength +2.16 for Collingwood,
# then fantasy6=1800 MUST give strength +2.16 for Carlton too
```

**No ambiguity**: Each feature has a single, interpretable contribution to team strength.

---

## Practical Example: Explaining a Prediction

### Match: Collingwood (1847.5 fantasy) vs Carlton (1592.3 fantasy)

#### Current Model Explanation

```
Prediction: Collingwood 65% win probability

Why?
- net_fantasy6 = 255.2 (coefficient: 0.0023) → contributes 0.587 to logit
- net_disposal6 = 17.6 (coefficient: 0.0015) → contributes 0.026 to logit
- net_team_won = 1.6 (coefficient: 0.0891) → contributes 0.143 to logit
...
Total logit = 0.587 + 0.026 + 0.143 + ... = 0.625
P(home_win) = sigmoid(0.625) = 65%
```

**Question from stakeholder**: "How strong is Collingwood?"
**Answer**: "Uh... they have 255.2 more fantasy units than Carlton? 🤷"

#### Feature-Derived Model Explanation

```
Prediction: Collingwood 68% win probability

Why?
Collingwood Strength: 1.856
  - fantasy6 (1847.5): +2.217
  - disposal6 (412.8): +0.206
  - team_won (6.8): +0.128
  - ... [other features]

Carlton Strength: 1.234
  - fantasy6 (1592.3): +1.911
  - disposal6 (395.2): +0.198
  - team_won (5.2): +0.098
  - ... [other features]

Advantage: 1.856 - 1.234 = 0.622
Home Advantage: +0.152
Total: 0.622 + 0.152 = 0.774
P(home_win) = sigmoid(0.774) = 68%
```

**Question from stakeholder**: "How strong is Collingwood?"
**Answer**: "Strength rating of 1.856, which ranks them 3rd in the league. Their strength comes mainly from high player fantasy scores (1847.5 contributing +2.217) and recent win rate."

**Much clearer!** ✅

---

## Summary Table

| Question | Current Model | Feature-Derived Model |
|----------|---------------|----------------------|
| **What's the coefficient?** | β₁ = 0.0023 on `net_fantasy6` | w₁ = 0.0012 on `fantasy6` |
| **How's it used?** | 0.0023 × (home - away) | 0.0012 × home, 0.0012 × away separately |
| **Team strength for Collingwood?** | ❌ Can't compute | ✅ 1.856 |
| **Team strength for Carlton?** | ❌ Can't compute | ✅ 1.234 |
| **Which team is stronger?** | ✅ Collingwood (via differential) | ✅ Collingwood (via direct comparison) |
| **By how much?** | ⚠️ "255.2 fantasy units" (unclear) | ✅ "0.622 strength units" (clear) |
| **Can rank all 18 teams?** | ❌ No team-specific ratings | ✅ Yes, by strength values |
| **Consistent across matches?** | ⚠️ Only differentials matter | ✅ Absolute strengths consistent |
| **Interpretability** | Low (opaque coefficients) | High (team strength ratings) |

---

## The Real Difference

### Current Model Thinks:

"I need to predict if home team wins. Let me see... `net_fantasy6 = 255.2` is positive and large, so home team probably wins. The coefficient 0.0023 tells me how much to weight this differential."

**Strengths**: Flexible, can fit any pattern
**Weakness**: No interpretable team quality measure

### Feature-Derived Model Thinks:

"I need to predict if home team wins. First, let me figure out how strong each team is based on their features:
- Home team: fantasy=1847.5 → +2.217 strength
- Away team: fantasy=1592.3 → +1.911 strength
- Home is stronger by 0.306 (just from fantasy)
Now compare total strengths: home 1.856 vs away 1.234 → home favored."

**Strengths**: Interpretable team ratings, consistent measure
**Weakness**: More constrained (forces features to contribute to unified strength)

---

## Bottom Line

### Same Data, Different Structure

**Both models use the same `net_fantasy6 = 255.2`** (same match, same features)

**Current Model**:
- Learns coefficient on the **differential**: β₁ = 0.0023
- Computes: `0.0023 × 255.2 = 0.587`
- Interpretation: "This differential contributes 0.587 to log-odds"

**Feature-Derived Model**:
- Learns weight on the **raw feature**: w₁ = 0.0012
- Computes strengths: `s_home = 2.217`, `s_away = 1.911`
- Difference: `2.217 - 1.911 = 0.306`
- Interpretation: "Collingwood is stronger (1.856 vs 1.234), with fantasy contributing +0.306 advantage"

**The key**: Feature-derived model gives you **interpretable team strength values** that are consistent across all matches. Current model only gives you **relative comparisons** (differentials) without absolute team quality measures.

---

## Why This Matters for Your Project

Given your 71.5% Bradley-Terry benchmark uses **team strength parameters**, the feature-derived approach:
- ✅ Gives you team strength ratings (like pure BT)
- ✅ Uses your existing features (preserves player insights)
- ✅ Solves identification problem (features → strength, no redundancy)
- ✅ More interpretable to stakeholders

It's a **middle ground** between:
- Pure Bradley-Terry (high accuracy, no player features)
- Current model (player features, no team strengths)
