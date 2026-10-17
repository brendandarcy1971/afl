# Elo-Style Phase NN Plan (v12)

## Objective
Build a hybrid model that keeps the v12 neural phase architecture but adds an Elo-style team strength signal so the network learns both:

1. phase-specific feature effects from the current v12 feature groups
2. dynamic team strength / momentum from recent match outcomes

This keeps the neural training approach, but makes the model more interpretable and more stable across seasons than a pure black-box tabular network.

## Why this fits the v12 design
The saved v12 checkpoint already uses six phase families:

- contest
- territory
- chance
- finish
- pressure_transition
- team_strength_context

Those phase subnetworks are the right abstraction layer for feature learning. The missing piece is a persistent team-state signal that can capture:

- team strength
- recent form
- home-ground edge
- travel adjustment
- momentum drift

Elo-style ratings are a natural fit for this because they are dynamic, compact, and match the way AFL match outcomes evolve over time.

## Core idea
Use a neural model with two streams:

- Phase stream: the existing v12 subnetworks
- Rating stream: team Elo-style latent strengths and recent form features

Then fuse both streams before the output head.

## Proposed architecture

### 1) Phase feature encoder (v12 base)
Keep the current v12 phase structure as the main feature encoder:

- contest subnet
- territory subnet
- chance subnet
- finish subnet
- pressure_transition subnet
- team_strength_context subnet

Each phase subnet outputs a compact latent vector.

### 2) Rating encoder
For each team, maintain a scalar or low-dimensional rating vector:

- team_rating_t
- recent_form_t
- rating_trend_t
- home_adjustment_t
- travel_adjustment_t

These should be computed from prior matches and updated in a supervised training loop.

### 3) Fusion layer
Concatenate:

- phase latent summary
- home team rating features
- away team rating features
- rating differential
- recent form differential
- travel/home context

Then pass through a small MLP fusion head to predict:

- home win probability
- expected margin
- uncertainty sigma

## Elo-style formulation
Define a team rating update using the expected margin or probability gap:

- r_home, r_away = current team ratings
- expected_home_win = sigmoid(r_home - r_away + c_home + c_travel)
- actual outcome = 1 if home wins else 0
- update:
  - r_home <- r_home + K * (actual - expected)
  - r_away <- r_away - K * (actual - expected)

For margin-aware training, use the actual margin as a secondary target:

- margin_error = observed_margin - predicted_margin
- update ratings with a smaller K for margin, or include the margin residual in the network loss

We do not need a full pure Elo system; we need an Elo-inspired rating prior that the neural model can consume and refine.

## Recommended training design

### Option A: Best first version
Use the existing v12 phase NN as the backbone, and add explicit rating inputs before the final head.

This is the lowest-risk path:

- no architecture break from current v12
- easy to compare to existing checkpoint
- rating variable is interpretable
- minimal change to the feature pipeline

### Option B: More dynamic version
Train a joint system where ratings are updated online each game in chronological order, then fed into the network as part of the next training pass.

This better matches true Elo behavior but is more complex and can be harder to stabilize.

## Suggested variable set
Add the following to the model context layer:

- home_rating
- away_rating
- rating_diff = home_rating - away_rating
- home_form_3
- away_form_3
- home_form_20
- away_form_20
- rating_trend
- home_travel_penalty
- home_ground_boost
- recent_margin_delta

These should be created from the same rolling history already used for the v12 features, but as team-level state features rather than raw phase metrics.

## Training loop plan

1. Train the current v12 phase NN as the baseline.
2. Add team rating features to the input vector.
3. Fit a hybrid phase+rating model with the same six phase subnetworks.
4. Use chronological train/test splits.
5. Compare against baseline v12 on:
   - accuracy
   - log loss
   - top 10% / top 30% accuracy
   - margin RMSE and MAE
   - calibration
6. If gains are positive, move to a dynamic rating update layer.

## Model loss
Keep the existing v12 losses, but add a rating regularization term:

- BCE loss for win probability
- margin MSE or Gaussian NLL for predicted margin
- Elo consistency penalty to prevent runaway ratings

A practical objective is:

L = L_bce + lambda_margin * L_margin + lambda_ratings * L_rating_regularizer

## Implementation phases

### Phase 1: rating feature injection
- add rating_diff, recent form, travel/home/context
- keep the v12 backbone unchanged
- evaluate gain against v12 baseline

### Phase 2: rating embeddings
- add learned team embeddings per team and season
- allow the model to learn time-varying strength without hard-coded Elo updates

### Phase 3: dynamic rating update
- maintain rating state across rounds
- update ratings after each game in training chronology
- feed these updated ratings back into the next epoch/oracle pass

### Phase 4: online stability tuning
- tune K, decay, and regularization
- ensure ratings remain stable and do not explode over long seasons

## Success criteria
The Elo-style phase NN should be considered successful if it:

- beats plain v12 on test log loss or calibration
- retains the v12 phase interpretability
- improves margin forecasting or confidence separation
- maintains stable team ratings across seasons

## Recommended path
The most pragmatic path is:

1. keep v12 phase subnetworks
2. add Elo-like team strength features
3. train the hybrid model
4. only then move to dynamic rating updates if performance gains justify the added complexity

This gives a clean bridge between the current neural phase model and a more realistic dynamic team-strength model without abandoning the architecture that already works.
