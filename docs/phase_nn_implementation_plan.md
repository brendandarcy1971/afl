# Phase NN — Implementation Plan

## Overview

Add the phase-structured neural network alongside the existing logistic model. Both models coexist permanently. The site gains two new tabs: "Phase Model — Next Round" and "Phase Model — 2026 Season". The existing tabs and logistic model are untouched.

See `phase_nn_architecture.md` for the model design.
See `domain_framework_plan.md` for the new domain features.

---

## Principles

- **No changes to the existing logistic model pipeline** — it continues to work as before
- **Reuse everything model-agnostic** — data pipeline, feature preparation, calibration, CV loop
- **Wrap, don't fork** — new pipelines subclass or delegate to existing ones
- **Separate output paths** — phase NN writes to `data/processed/v2/`, `web/public/phase_next_round.json`, `web/public/phase_season_2026.json`
- **Same train/test split** — use the same 80/20 stratified split, same random seed. The test set is a held-out period, not a random sample, so reusing it is correct and necessary for fair comparison.

---

## Step 1: New Domain Features

### Files to modify
- `src/data_processing/feature_engineering/team_features.py`
- `config/columns.py`
- `config/settings.py`

### Changes to `team_features.py`

In `_compute_player_rolling_stats()`, add four new rolling means using the same pattern as `mg6`, `si6`, `to6`, `ed6`:

```python
# Contested possessions (coverage: ~97% from 1999 — low risk)
pldf['cp6'] = pldf.groupby('player_id')['contested_possessions'].transform(
    lambda x: x.shift(1).rolling(settings.ROLLING_WINDOW, min_periods=1).mean())

# Clearances (coverage: ~55% from 2007 — imputation-heavy, monitor coefficient)
pldf['cl6'] = pldf.groupby('player_id')['clearances'].transform(
    lambda x: x.shift(1).rolling(settings.ROLLING_WINDOW, min_periods=1).mean())

# Inside 50s (coverage: ~80% from 1998 — acceptable)
pldf['i50_6'] = pldf.groupby('player_id')['inside_50s'].transform(
    lambda x: x.shift(1).rolling(settings.ROLLING_WINDOW, min_periods=1).mean())

# Rebound 50s (coverage: ~61% from 1998 — use with caution)
pldf['r50_6'] = pldf.groupby('player_id')['rebound_50s'].transform(
    lambda x: x.shift(1).rolling(settings.ROLLING_WINDOW, min_periods=1).mean())
```

In the team-level aggregation block (where `mg6`, `si6` etc. are aggregated and differenced), add the same pattern for `cp6`, `cl6`, `i50_6`, `r50_6` to produce `net_cp6`, `net_cl6`, `net_i50_6`, `net_r50_6`.

In `engineer_prediction_features()`, mirror the same additions for the prediction path.

### Changes to `config/columns.py`

Add to `FEATURE_CONTINUOUS`:
```python
'net_cp6',
'net_cl6',
'net_i50_6',
'net_r50_6',
```

Add a new constant for phase groupings (used by the NN and by the site display):
```python
PHASE_FEATURES = {
    'accumulation': ['net_disposal6', 'net_ed6', 'net_to6', 'net_cp6', 'net_cl6'],
    'territory':    ['net_mg6', 'net_i50_6', 'net_r50_6'],
    'chance':       ['net_si6', 'net_team_more_shots'],
    'conversion':   ['net_team_shot_margin', 'net_team_margin', 'net_fantasy6'],
    'momentum':     ['net_team_won', 'net_inexperience', 'away_team_travel', 'net_advantage_count'],
}
```

### Changes to `config/settings.py`

- Bump `CURRENT_VERSION` to `"v2"` so `make process` regenerates parquets with new features
- Add new constants:
```python
# Phase NN hyperparameters
PHASE_NN_HIDDEN_DIM = 16          # Hidden units per phase sub-network
PHASE_NN_DROPOUT = 0.1
PHASE_NN_LR = 1e-3
PHASE_NN_WEIGHT_DECAY = 1e-4
PHASE_NN_MAX_EPOCHS = 500
PHASE_NN_BCE_LAMBDA = 0.5         # Weight of BCE loss alongside Gaussian NLL
PHASE_NN_EARLY_STOPPING_PATIENCE = 20
```

### After Step 1
```bash
make process    # regenerates xdf.parquet with 4 new features
make train      # retrain existing logistic model on updated features (keeps v2 parity)
```

The existing logistic model now trains on 17 features instead of 13. It is unaffected architecturally.

---

## Step 2: Phase NN Model

### New file: `src/models/phase_nn.py`

```python
class PhaseSubNet(nn.Module):
    """Small MLP for one phase. Input: n_features, Output: scalar phase score."""

class PhaseNN(nn.Module):
    """
    Five PhaseSubNets feed two heads:
      - margin_head: Linear(5 → 1) → predicted margin
      - sigma_head:  Linear(5 → 1) → Softplus → predicted sigma (uncertainty)
    
    win_prob = normal_CDF(margin / sigma)
    
    Also exposes:
      - phase_scores(X) → tensor of shape (batch, 5)
      - player_gradients(X) → gradient of each phase score w.r.t. each input feature
    """
```

Key methods:
- `forward(X)` → `(win_prob, margin, sigma)` — used during training
- `phase_scores(X)` → `(batch, 5)` — used at prediction time for site display
- `predict_proba(X)` → numpy 1D array — sklearn-compatible interface for calibration and CV reuse
- `predict(X)` → numpy 1D binary — sklearn-compatible
- `fit(X, y, y_margin)` — trains end-to-end, stores `loss_history_`

The `fit` method accepts the existing numpy arrays from `FeaturePreparator` plus `y_margin` (actual margin from match data). It wraps a standard PyTorch training loop internally so the external interface matches the logistic model.

**Phase feature indexing:** `PhaseNN.__init__` receives `phase_feature_map` — a dict mapping phase name to list of column indices in the feature matrix. This is derived from `PHASE_FEATURES` in `config/columns.py` at initialisation time so the sub-networks slice the correct columns.

### New file: `src/models/base_model.py` (if it doesn't already exist)

Extract the common interface (`fit`, `predict`, `predict_proba`) into an abstract base class that both `LogisticModelL1` and `PhaseNN` inherit from. This is a one-line change to each existing model.

---

## Step 3: Training Pipeline

### New file: `pipelines/train_phase_nn.py`

Mirrors `scripts/utils/training_pipeline.py` but:
- Instantiates `PhaseNN` instead of `LogisticModelL1`
- Passes `y_margin` as additional training target (loaded from `mdf_processed.parquet`)
- Calls the **same** `FeaturePreparator.prepare_features()` — no changes needed
- Uses the **same** `TEST_SIZE = 0.2`, `RANDOM_STATE = 42`, `STRATIFIED = True` split — identical held-out test set
- Calls the **same** `CalibrationPipeline` (it only needs `predict_proba()`)
- Calls the **same** `CrossValidationPipeline` but passes `skip_feature_stability=True`
- Saves to `data/processed/v2/` (separate output path from logistic model)

**Reused without modification:**
- `DataLoader.load_processed_data()`
- `FeaturePreparator.prepare_features()`
- `CalibrationPipeline.run()`
- `CrossValidationPipeline.run_cross_validation()` (minus feature stability section)
- `ModelEvaluator.evaluate()`
- `PredictionCache.generate_and_cache_predictions()`
- `FileIO` helpers

**New/modified:**
- `_load_margin_targets()` — loads `actual_margin` from `mdf_processed.parquet`, aligns to xdf by `mid`
- `_train_phase_model()` — calls `PhaseNN.fit(X_train, y_train, y_margin_train)`
- `_save_phase_model()` — saves `phase_model.pt` + preprocessing artifacts to `data/processed/v2/`

### Makefile additions

```makefile
train-phase:     ## Train phase NN (requires make process first)
    python3 pipelines/train_phase_nn.py

train-phase-fast:  ## Train phase NN without CV
    python3 pipelines/train_phase_nn.py --no-cv
```

---

## Step 4: Prediction Pipeline

### New file: `scripts/generate_phase_web_data.py`

Mirrors `scripts/generate_web_data.py` but produces output for the phase model tabs. Produces:
- `web/public/phase_next_round.json`
- `web/public/phase_season_2026.json`

**Reused without modification:**
- `TeamFeatureEngineer.engineer_prediction_features()` — same feature matrix, now includes 4 new domain features
- `FeaturePreparator.prepare_features_for_prediction()` — unchanged
- All fixture loading, match metadata, round/team lookups
- Lineup fallback logic

**New/modified:**
- `PhaseWebDataGenerator` class — replaces `WebDataGenerator`
  - `_compute_phase_scores(mid, xdf)` — forward pass through `PhaseNN.phase_scores()`, returns dict of 5 scalars per team
  - `_compute_player_attribution(mid, xdf, pldf, lineup)` — gradient method (see architecture doc), returns top 5 players per team with per-phase scores
  - `_format_match_prediction()` — produces the extended JSON structure (see below)

**Output JSON structure per match:**

```json
{
  "mid": 6055,
  "home_team": "Brisbane Lions",
  "away_team": "Melbourne",
  "venue": "Gabba",
  "prediction": {
    "home_win_prob": 0.673,
    "away_win_prob": 0.327,
    "predicted_winner": "Brisbane Lions",
    "predicted_margin": 14.2,
    "predicted_sigma": 26.8,
    "confidence": "high",
    "phase_scores": {
      "home": {
        "accumulation": 0.82,
        "territory": 1.14,
        "chance": 0.43,
        "conversion": -0.21,
        "momentum": 0.95
      },
      "away": {
        "accumulation": -0.82,
        "territory": -1.14,
        "chance": -0.43,
        "conversion": 0.21,
        "momentum": -0.95
      }
    },
    "key_phase": "territory",
    "player_attribution": {
      "home": [
        {
          "player": "Lachie Neale",
          "total_impact": 0.042,
          "phases": {
            "accumulation": 0.031,
            "territory": 0.008,
            "chance": 0.003,
            "conversion": 0.0,
            "momentum": 0.0
          }
        }
        // ... top 5
      ],
      "away": [ /* same structure */ ]
    }
  }
}
```

### Makefile additions

```makefile
predict-phase:   ## Generate phase model predictions for next round
    python3 scripts/generate_phase_web_data.py --round "$(ROUND)"

predict-phase-season:  ## Generate phase model predictions for full 2026 season
    python3 scripts/generate_phase_web_data.py --season 2026
```

---

## Step 5: Frontend — Two New Tabs

### New components

**`web/src/components/PhaseMatchCard.js`**

Extended version of `MatchCard.js`. Adds below the existing probability display:

1. **Phase bars panel** — five rows, one per phase. Each row shows a labelled horizontal bar split at centre: left side coloured home team colour, right side coloured away team colour, proportional to absolute phase score. The phase with the largest absolute score is labelled "Key phase."

2. **Predicted margin** — "Brisbane by ~14 pts (±27)" alongside win probability.

3. **Player attribution panel** — collapsible section. Two columns (home / away), each showing 5 players. Per player: name, total impact as %, small inline phase bars for phases with >0.1% contribution.

**`web/src/components/PhaseNextRound.js`**

Mirrors `NextRound.js` but:
- Fetches `/phase_next_round.json`
- Maps matches to `PhaseMatchCard`
- Round summary adds: "Phase model avg confidence", "avg predicted margin"

**`web/src/components/PhaseSeason2026.js`**

Mirrors the historical season view but for phase model predictions across all of 2026:
- Fetches `/phase_season_2026.json`
- For completed matches: shows actual result + phase scores + whether phase model was correct
- For future matches: shows predictions

### Changes to `web/src/App.js`

Add two new routes and nav items:

```javascript
// New imports
import PhaseNextRound from './components/PhaseNextRound';
import PhaseSeason2026 from './components/PhaseSeason2026';

// New routes
<Route path="/phase-next-round" element={<PhaseNextRound />} />
<Route path="/phase-season" element={<PhaseSeason2026 />} />
```

Add two new nav entries: "Phase Tips" (→ `/phase-next-round`) and "Phase 2026" (→ `/phase-season`).

---

## File Inventory

### New files

| File | Purpose |
|---|---|
| `src/models/phase_nn.py` | PhaseNN model + PhaseSubNet |
| `pipelines/train_phase_nn.py` | Training pipeline for phase NN |
| `scripts/generate_phase_web_data.py` | Prediction + web data generation |
| `web/src/components/PhaseMatchCard.js` | Match card with phase bars + player attribution |
| `web/src/components/PhaseNextRound.js` | Next round tab |
| `web/src/components/PhaseSeason2026.js` | Season 2026 tab |

### Modified files

| File | Change |
|---|---|
| `src/data_processing/feature_engineering/team_features.py` | Add 4 new rolling features + net differentials |
| `config/columns.py` | Add new features to `FEATURE_CONTINUOUS`, add `PHASE_FEATURES` dict |
| `config/settings.py` | Bump `CURRENT_VERSION` to v2, add phase NN hyperparameters |
| `web/src/App.js` | Add 2 new routes + nav items |
| `Makefile` | Add `train-phase`, `train-phase-fast`, `predict-phase`, `predict-phase-season` targets |

### Output paths (new, separate from v1)

| File | Purpose |
|---|---|
| `data/processed/v2/` | Phase NN model artifacts |
| `data/processed/v2/phase_model.pt` | Trained PyTorch model |
| `data/processed/v2/phase_model_metrics.json` | Accuracy, log loss, margin MAE |
| `web/public/phase_next_round.json` | Phase predictions for next round |
| `web/public/phase_season_2026.json` | Phase predictions for full 2026 season |

---

## Test/Holdout Strategy

Use the **same split** as the logistic model:
- `TEST_SIZE = 0.2`, `RANDOM_STATE = 42`, `STRATIFIED = True`
- Same `mid > 300` filter

**Why this is correct:** The test set functions as a held-out evaluation period (the last ~20% of matches chronologically, given stratification by year). Reusing it for the phase NN allows direct accuracy comparison between the two models on identical data. Using a different split would make comparison invalid.

**One caveat:** Neither model should use test-set performance to tune hyperparameters. The phase NN hyperparameters in `settings.py` should be tuned on the training/CV split only, with the test set reserved for final evaluation.

---

## Dependency: PyTorch

`pip install torch` (CPU-only build is sufficient — model is ~500 parameters, trains in seconds on CPU).

Add to `requirements.txt`:
```
torch>=2.0.0
```

---

## Implementation Order

1. **Domain features** — modify `team_features.py`, `columns.py`, `settings.py`, run `make process && make train`
2. **PhaseNN model** — write `src/models/phase_nn.py`, verify forward pass shapes
3. **Training pipeline** — write `pipelines/train_phase_nn.py`, run `make train-phase-fast` to verify training loop
4. **Prediction pipeline** — write `scripts/generate_phase_web_data.py`, verify JSON output structure
5. **Frontend** — write new components, add routes, verify display
6. **Verification** — compare phase NN accuracy vs logistic model on identical test set

---

## Verification Checklist

- [ ] `make process` completes with 4 new features in `xdf.parquet`
- [ ] `make train` retrains logistic model on 17 features without errors
- [ ] `make train-phase-fast` trains phase NN, saves `data/processed/v2/phase_model.pt`
- [ ] Phase model test accuracy comparable to or better than logistic (target: ≥68.65%)
- [ ] Phase model margin MAE within reasonable range (target: <30 pts)
- [ ] `make predict-phase` produces valid `phase_next_round.json` with phase scores + player attribution
- [ ] Phase scores are directionally sensible (stronger team has positive scores in most phases)
- [ ] Player attribution sums approximately to team phase score
- [ ] Two new tabs render correctly in dev server (`cd web && npm start`)
- [ ] Phase bars display correctly for home advantage, away advantage, and close games
- [ ] Player attribution panel expands/collapses correctly
- [ ] Existing tabs unaffected

---

*Plan prepared 2026-04-16.*
