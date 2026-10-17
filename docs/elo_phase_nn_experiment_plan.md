# Elo + Phase NN Hybrid Experiment Plan

## Objective
Build a hybrid model that keeps the v12 phase neural network as the main feature engine while adding a persistent team-strength signal derived from Elo-style ratings. The goal is to test whether a latent team-strength stream improves predictive accuracy, calibration, and stability without abandoning the phase-based neural architecture.

## Why this is the right direction
The current v12 model captures football-specific structure through the six phase subnetworks:

- contest
- territory
- chance
- finish
- pressure_transition
- team_strength_context

That handles nonlinear feature interactions and contextual effects well.

What it does not naturally encode is persistent team strength over time. That is the gap Elo-style ratings are designed to fill.

The hybrid model keeps the strong parts of the existing design while adding a second stream that explicitly models team state.

## Proposed model architecture

### 1. Phase feature stream
Use the saved v12 architecture as the base encoder.

- each phase group is processed by its own subnet
- phase-level latent vectors are concatenated
- a phase fusion head compresses them into a compact representation

### 2. Elo-style rating stream
Maintain dynamic team ratings for each club, including:

- overall team rating
- recent form rating
- home-ground adjustment
- travel adjustment
- optional attack/defence split

For each match, construct:

- home_rating
- away_rating
- rating_diff = home_rating - away_rating
- home_form_3 / away_form_3
- home_form_20 / away_form_20
- home_travel_penalty / away_travel_penalty
- home_ground_boost
- recent_margin_trend

These values are fed into a small rating encoder.

### 3. Fusion layer
Combine the phase latent vector with the rating latent vector and pass through a small MLP head.

Output:

- win probability
- margin prediction
- uncertainty estimate (optional)

## Recommended first implementation
Implement the simplest version first:

- keep the v12 phase network unchanged
- append the rating stream before the final classifier head
- do not yet build a fully online Elo update loop

This gives a direct test of whether team-strength state adds value without destabilizing the existing architecture.

## Elo formulation
For each team i, maintain a rating R_i.

For a home-away matchup:

$$
D = R_{home} - R_{away} + H
$$

where H is the home-ground adjustment.

Then:

$$
P(home\ win) = \sigma(D / s)
$$

with a scaling constant s.

After the match:

$$
R_{home}' = R_{home} + K(S - P)
$$

$$
R_{away}' = R_{away} - K(S - P)
$$

where:

- S = 1 if home wins, 0 otherwise
- P = predicted probability
- K = update sensitivity

In AFL, a better version uses margin-adjusted updates, for example using a transformed margin term such as log(margin + 1) or a capped margin weight.

## Data design
The rating stream should be built from chronological match history, not from the same full-window features used in the phase model.

### Team-state features to calculate
- Elo rating
- recent 3-game form
- recent 10-game form
- trend vs prior season baseline
- travel penalty
- home-ground edge
- result momentum

### Feature engineering rules
- build ratings from previous games only
- never use current-game information
- preserve chronological ordering for every train/test split
- include season regression toward a mean rating to prevent runaway drift

## Training plan

### Phase A: benchmark v12
Train the current v12 model as the control.

Measure:

- test accuracy
- log loss
- top 10% / top 30% accuracy
- margin MAE / RMSE
- calibration diagnostics

### Phase B: add Elo-style rating inputs
Add the rating stream with no change to the v12 phase subnetworks.

Train the hybrid model with the same data split and compare to baseline v12.

### Phase C: ablation tests
Run the following experiments:

1. v12 alone
2. v12 + global Elo differential
3. v12 + recent form differential
4. v12 + Elo + form + travel/home adjustments
5. v12 + attack/defence ratings

This tells us whether gains come from rating strength itself or from a specific component like home-travel or form momentum.

## Model objective
Keep the existing phase NN objective, but add a rating-aware term.

Suggested loss:

$$
L = L_{bce} + \lambda_{margin} L_{margin} + \lambda_{rating} L_{rating}
$$

where:

- $L_{bce}$ = win-probability loss
- $L_{margin}$ = margin prediction loss
- $L_{rating}$ = regularization against unstable or unrealistic ratings

## Recommended experiment matrix

### Experiment 1: Hybrid Elo + v12
- inputs: phase features + rating_diff + recent form + travel/home
- target: home win probability + margin
- expected outcome: modest lift in log loss and calibration stability

### Experiment 2: Attack/Defence Elo
- inputs: phase features + attack diff + defence diff + rating diff
- target: home win probability + margin
- expected outcome: better team-strength signal than a single overall rating

### Experiment 3: Dynamic Elo state
- update ratings after each match in training chronology
- feed updated ratings to the model for later matches
- expected outcome: strongest realism but more complexity

## Decision rules
Keep the hybrid model if it shows:

- test log loss improvement over v12
- better top-30 or top-10 confidence separation
- stable ratings without overfitting
- materially better calibration

Reject or deprioritize if it shows:

- no measurable lift over v12
- unstable rating drift
- increased variance across seasons
- large complexity with little gain

## Implementation sequence

1. Build Elo-style team ratings from historical AFL results.
2. Generate rating-differential features in the dataset.
3. Add them to the v12 feature pipeline as a dedicated rating block.
4. Train the hybrid model on the same splits as v12.
5. Compare performance to v12 using the same metrics and validation logic.
6. If lift is real, add attack/defence ratings and dynamic updates.

## Expected outcome
The hybrid model should improve on the v12 baseline by capturing the persistent strength of teams that the phase features do not fully represent. It should retain the phase-based structure and add the missing team-state context needed for better long-run prediction.

## Final recommendation
Start with the simplest hybrid model:

- phase NN v12 backbone
- Elo-style rating difference stream
- recent form and travel/home adjustments
- final fusion head

That is the cleanest and most defensible “Elo + phase NN” experiment for this project.
