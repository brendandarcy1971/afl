# Options for Interpretable Non-Linear Prediction

## Problem Statement

The current logistic regression is interpretable — the site can explain predictions in terms of feature contributions. But it cannot capture non-linear effects or interactions between domains.

A deep neural network would capture those effects but is a black box — you cannot tell a reader "Brisbane won the Territory phase by X, which contributed Y% to the predicted win probability."

This document outlines architectures that give you both: non-linear predictive power and domain-level interpretability. All options assume the five-phase domain feature set from `domain_framework_plan.md` is in place.

---

## Option 1: Phase-Structured Neural Network (Recommended)

### Concept

Instead of feeding all 17 features into a single model, build separate sub-networks for each phase, then combine their outputs. Each phase sub-network produces a single **phase score** — a learned, non-linear summary of that phase's features. The five phase scores then feed a final combination layer.

```
Accumulation features  →  [Sub-net A]  →  accumulation_score
Territory features     →  [Sub-net B]  →  territory_score
Chance features        →  [Sub-net C]  →  chance_score
Conversion features    →  [Sub-net D]  →  conversion_score
Momentum features      →  [Sub-net E]  →  momentum_score
                                               ↓
                                    [Combination layer]
                                               ↓
                                       win_probability
```

Each sub-network is tiny (2–3 features in, 1–2 hidden units, 1 scalar output). The combination layer is a single linear layer or shallow MLP over the five phase scores.

### Why this gives interpretability

- The **phase score** for each domain is a single number per match — you can directly compare home vs away phase scores and show which team "won" each phase
- The **combination layer weights** tell you which phases matter most to win probability (equivalent to logistic regression coefficients, but operating on learned phase scores)
- The phase sub-networks capture non-linearity *within* each phase without obscuring cross-phase structure

### What you can show on the site

- "Brisbane led in Accumulation (+0.8) and Territory (+1.2) but were behind in Conversion (-0.3)"
- A five-bar chart per match showing phase-level advantage
- Post-match: which phase most "caused" the result

### Non-linearity captured

- Within-phase: e.g. the interaction between contested possessions and clearances in Accumulation
- Cross-phase via combination layer: e.g. strong Territory amplifies weak Conversion (getting more shots compensates for missing them)

### Limitations

- Cross-phase interactions are still linear at the top level unless the combination layer is also a small MLP (which reduces interpretability slightly)
- Requires enough training data per phase sub-network — with only 17 features across 5 phases the networks are very small (low overfitting risk)

### Implementation complexity: Medium

PyTorch or TensorFlow. Each sub-network is 2–3 dense layers. Can be trained end-to-end with binary cross-entropy. Total parameter count is in the hundreds — not thousands.

---

## Option 2: SHAP on a Gradient Boosted Tree

### Concept

Train an XGBoost or LightGBM model on all domain features. Use SHAP (SHapley Additive exPlanations) to compute per-prediction, per-feature contribution values after the fact.

SHAP decomposes any prediction into additive feature contributions: `P(win) = base_rate + SHAP(accumulation) + SHAP(territory) + ... + SHAP(momentum)`. These are mathematically guaranteed to sum to the prediction.

### Why this gives interpretability

- SHAP values are exact, not approximate — they satisfy consistency and efficiency axioms
- Per-prediction: every match gets its own contribution breakdown, not a global average
- Phase-level: you can sum SHAP values within a phase to get a phase contribution score
- Player-level: if you compute SHAP values at the player-feature level (before team aggregation), you can attribute phase contributions to individual players

### What you can show on the site

- "Brisbane's predicted win probability: 68%. Accumulation contributed +12%, Territory +8%, Momentum -5%"
- Waterfall chart per match showing feature-by-feature contribution from base rate to final probability
- Player-level: "Patrick Cripps contributed +4.2% to Carlton's Accumulation phase score via contested possessions"

### Non-linearity captured

- Full non-linearity and all feature interactions via gradient boosting
- SHAP interaction values can explicitly decompose pair-wise interaction effects (e.g. "high contested possessions × high clearances = extra effect beyond additive")

### Limitations

- SHAP values are post-hoc — the model doesn't *know* about phases, you impose phase grouping when aggregating SHAP values
- Tree models are not naturally calibrated — needs Platt scaling or isotonic calibration on top (same as now)
- Slightly more infrastructure to maintain (SHAP library, pre-computation of explanations at prediction time)

### Implementation complexity: Low-Medium

XGBoost/LightGBM are simple to train. `shap` library computes values in one call. The main work is building the display layer on the site.

---

## Option 3: Additive Neural Network (NAM — Neural Additive Model)

### Concept

A Neural Additive Model trains a separate small neural network for each input feature, then combines their outputs additively:

```
P(win) = f1(net_cp6) + f2(net_cl6) + f3(net_i50_6) + ... + f17(away_travel)
```

Each `fi` is a small neural network that learns an arbitrary non-linear function of one feature. The outputs sum to the final prediction. This is structurally identical to logistic regression except each coefficient is replaced by a learned curve.

### Why this gives interpretability

- The contribution of each feature to every prediction is exactly `fi(feature_value)` — trivially computable
- You can plot the learned curve for each feature: "here is what the model learned about the relationship between net contested possessions and win probability"
- Phase contributions = sum of `fi` values for features within that phase

### What you can show on the site

- Same phase-level breakdown as Options 1 and 2
- Additionally: the learned response curves (how much does each additional unit of contested possession differential matter?) — directly publishable as methodology content

### Non-linearity captured

- Arbitrary non-linearity per feature
- **No interaction effects** — this is the key limitation. NAMs are additive by design. If two features interact (e.g. territory only matters when accumulation is also strong), NAMs cannot capture this.

### Limitations

- No interactions — the biggest gap vs a full neural network
- Less predictive than XGBoost or a full NN when interactions are important
- More predictive than logistic regression because it learns non-linear marginal effects

### Implementation complexity: Low

PyTorch. Each sub-network is 1–2 hidden layers of width 64. Several open-source implementations available (Google Research NAM, `pytorch-nam`).

---

## Option 4: Logistic Regression + Explicit Interaction Features

### Concept

Keep the logistic regression but manually engineer interaction terms as additional features before training. For example:

```python
net_accumulation_x_territory = net_cp6 * net_i50_6
net_conversion_x_shots       = net_team_shot_margin * net_team_more_shots
```

Polynomial feature expansion (degree=2) over 17 features produces 153 interaction terms. L1 regularisation drives most to zero, keeping only the genuinely predictive interactions.

### Why this gives interpretability

- Logistic regression coefficients remain fully interpretable
- Each interaction term has a named coefficient: "the interaction between contested possessions and inside 50s has coefficient 0.34"
- Phase contributions still additive

### Non-linearity captured

- Pairwise interactions only (degree=2)
- No higher-order non-linearity
- L1 will prune most interactions — result is sparse and interpretable

### Limitations

- Still linear in the transformed feature space — just captures more interactions
- 153 candidate features from degree=2 expansion; with L1 you might end up with 10–20 active
- Doesn't change the fundamental model architecture, so accuracy gain is modest

### Implementation complexity: Very Low

`sklearn.preprocessing.PolynomialFeatures(degree=2)` before the existing pipeline. One line change.

---

## Option 5: Heteroscedastic Margin Model (TipJar's approach)

### Concept

Rather than predicting win probability directly, predict **margin** with **uncertainty**:

1. Regression model predicts expected margin (e.g. +12 points to home team)
2. Second regression model predicts match-specific uncertainty (e.g. σ = 28 points for a contested game, σ = 18 points for a mismatch)
3. Win probability = `P(margin > 0) = normal_CDF(predicted_margin / σ)`

This is architecturally separate from interpretability but addresses the homoscedastic weakness identified in the competitor analysis.

### Why this is valuable

- Two predictions (margin + uncertainty) are more informative than one (win probability)
- Match-specific uncertainty: wet weather games, injury-affected games, and mismatches get different confidence intervals naturally
- Margin is displayable on the site and useful for tipping competitions
- Directly closes the gap with TipJar's stated architecture

### Can be combined with any of Options 1–4

The margin model can use a phase-structured NN (Option 1), XGBoost + SHAP (Option 2), or a NAM (Option 3) as its backbone. It is an output architecture change, not a feature architecture change.

### Implementation complexity: Medium

Requires two separate regression models trained on the same features. The second model (uncertainty) needs the residuals from the first as its target. Can use the existing logistic pipeline as a reference.

---

## Comparison Summary

| Option | Non-linearity | Interactions | Interpretability | Complexity | Site-displayable |
|---|---|---|---|---|---|
| 1. Phase-structured NN | Within-phase | Cross-phase (partial) | Phase scores | Medium | Yes — phase bars |
| 2. XGBoost + SHAP | Full | Full | Post-hoc, per-prediction | Low-Medium | Yes — waterfall |
| 3. NAM | Per-feature curves | None | Full, exact | Low | Yes — curves + phase |
| 4. Logistic + interactions | Pairwise only | Pairwise | Full | Very Low | Yes — same as now |
| 5. Heteroscedastic margin | Depends on backbone | Depends | Match uncertainty | Medium | Yes — margin + CI |

---

## Recommended Path

**Short term:** Option 4 (interaction features) — zero architectural change, captures some non-linearity, fully interpretable. Can be shipped in one session.

**Medium term:** Option 2 (XGBoost + SHAP) — strongest predictive performance, SHAP gives richer explanation than logistic coefficients, player-level attribution is achievable. The site explanation layer becomes more interesting, not less.

**Long term:** Option 1 (phase-structured NN) + Option 5 (heteroscedastic margin) combined — this is the architecture that closes the most gaps vs TipJar and produces the richest site output (phase scores, margin prediction, match-specific confidence intervals).

Option 3 (NAM) is a good middle ground if the priority is publishable methodology explanation (the learned response curves are genuinely interesting content for the blog) but interactions matter less than individual feature effects.

---

## Player Attribution (all options)

Regardless of which model architecture is chosen, player-level attribution follows the same logic:

1. Each team-level feature (e.g. `net_cp6`) is a mean of player-level rolling values
2. Compute each player's **contribution** to their team's phase score: `player_contribution = (player_cp6 - team_mean_cp6) / team_std_cp6`
3. Multiply by the phase's SHAP value or weight to get player-level phase attribution
4. Sum across phases for a total player match impact score

This gives: "Patrick Cripps contributed +3.1 percentage points to Carlton's predicted win probability, primarily through Accumulation (+2.4pp) and Momentum (+0.7pp)."

This is achievable with any of the five options above and does not require player-level modelling — it flows naturally from the team-level phase decomposition.

---

*Document prepared 2026-04-16. Assumes domain feature set from domain_framework_plan.md is implemented.*
