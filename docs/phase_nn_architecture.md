# Phase-Structured NN + Heteroscedastic Margin — Full Architecture Plan

## Goal

Produce per-match predictions that include:
- Win probability (calibrated)
- Predicted margin + match-specific uncertainty (MAE proxy)
- A score per team per phase (Accumulation, Territory, Chance, Conversion, Momentum & Context)
- Top 5 players per team ranked by overall prediction impact, with per-phase scores

No new data sources. Assumes domain features from `domain_framework_plan.md` are implemented.

---

## Model Architecture

### Overview

```
Per-match features
        │
        ├─ Accumulation features  →  [Sub-net A, 2 layers]  →  accum_score  (scalar)
        ├─ Territory features     →  [Sub-net B, 2 layers]  →  terr_score   (scalar)
        ├─ Chance features        →  [Sub-net C, 2 layers]  →  chance_score (scalar)
        ├─ Conversion features    →  [Sub-net D, 2 layers]  →  conv_score   (scalar)
        └─ Momentum features      →  [Sub-net E, 2 layers]  →  mom_score    (scalar)
                                                                      │
                                                    [5 phase scores concatenated]
                                                                      │
                                              ┌───────────────────────┤
                                              │                       │
                                    [Margin head]            [Uncertainty head]
                                    (1 linear layer)         (1 linear + softplus)
                                         │                           │
                                   predicted_margin           predicted_sigma
                                              │                       │
                                    win_prob = normal_CDF(margin / sigma)
```

### Phase Sub-Networks

Each sub-network is a tiny MLP:
- Input: 2–5 net features for that phase (all already scaled/binned by existing pipeline)
- Hidden: 1–2 layers of width 16–32
- Output: 1 scalar (the phase score)
- Activation: ReLU hidden, linear output

Phase scores are unbounded scalars — positive means home team advantage in that phase, negative means away team advantage. They are interpretable by sign and magnitude.

**Phase feature assignments** (from `domain_framework_plan.md`):

| Phase | Features |
|---|---|
| Accumulation | `net_disposal6`, `net_ed6`, `net_to6`, `net_cp6`, `net_cl6` |
| Territory | `net_mg6`, `net_i50_6`, `net_r50_6` |
| Chance | `net_si6`, `net_team_more_shots` |
| Conversion | `net_team_shot_margin`, `net_team_margin`, `net_fantasy6` |
| Momentum & Context | `net_team_won`, `net_inexperience`, `away_team_travel`, `net_advantage_count` |

### Margin Head

Linear layer over the 5 phase scores → predicted margin (signed, positive = home win).

### Uncertainty Head

Linear layer over the 5 phase scores → raw value → **softplus activation** → predicted sigma (always positive).

Softplus rather than ReLU to keep sigma smooth and differentiable everywhere.

**Why sigma varies:** A game where Territory and Conversion scores are both large (both teams creating shots but one converting well) has higher inherent variance than a mismatch where all five phase scores point the same direction. The uncertainty head learns this from training residuals.

### Win Probability

```python
from scipy.stats import norm
win_prob = norm.cdf(predicted_margin / predicted_sigma)
```

This is the final calibrated output. No separate isotonic calibration step needed — the heteroscedastic structure self-calibrates if the margin model is well-specified. Can still run isotonic on top if needed.

### Loss Function

Combined loss trained end-to-end:

```python
# Gaussian negative log-likelihood on margin
margin_loss = 0.5 * ((actual_margin - pred_margin) ** 2 / pred_sigma**2) + log(pred_sigma)

# Binary cross-entropy on win outcome (auxiliary signal)
bce_loss = -y * log(win_prob) - (1 - y) * log(1 - win_prob)

# Combined
loss = margin_loss + lambda * bce_loss   # lambda ~ 0.5, tune via CV
```

Training on both margin and win outcome simultaneously forces the model to be accurate on the continuous outcome (margin) and the binary outcome (win). The BCE term prevents the model from hiding uncertainty by inflating sigma.

---

## Training Pipeline

### Data

- Same `xdf.parquet` training set as current model
- Add `actual_margin` as a second target column (already available in match data)
- Same 80/20 stratified split
- Same MID > 300 filter

### Training Loop

Replace `logistic_model.py` with a PyTorch training loop:

```
1. Batch features by phase group
2. Forward pass through all 5 sub-networks → phase scores
3. Forward pass through margin and uncertainty heads
4. Compute combined loss
5. Backprop end-to-end (gradients flow through all sub-networks simultaneously)
6. Adam optimiser, lr=1e-3, weight decay=1e-4 (replaces L1)
7. Early stopping on validation BCE loss
```

Total parameters: ~500–1000 (much smaller than typical NNs — low overfitting risk given ~6000 training matches).

### Serialisation

Save:
- Full model as `model_phase_nn.pt` (PyTorch state dict)
- Phase score scalers (one per phase, fitted on training set)
- Keep existing `imputer.pkl` and preprocessing pipeline unchanged — model receives same scaled inputs as before

---

## Prediction Output

### Per Match

`generate_web_data.py` runs a forward pass and extracts:

```json
{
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
  "player_attribution": {
    "home": [...top 5 players...],
    "away": [...top 5 players...]
  }
}
```

Phase scores are symmetric (home = -away) since they are net differentials. The away scores are derived values for display only.

---

## Player Attribution

### How it works

Each team-level phase feature is a mean of player-level rolling values:

```
net_cp6 = mean(home_players cp6) - mean(away_players cp6)
```

For each player on each team, compute their **deviation from team mean** per feature, then project through the phase sub-network's learned weights to get a phase-level attribution.

Concretely — for the Accumulation phase sub-network with learned weight vector `w_accum`:

```python
# Team feature vector for Accumulation
team_accum = [net_disposal6, net_ed6, net_to6, net_cp6, net_cl6]

# Player i's individual contribution to each feature
# (their rolling value relative to team mean, scaled by 1/squad_size)
player_delta_i = [(player_disposal6_i - mean_disposal6) / N,
                  (player_ed6_i      - mean_ed6)      / N,
                  ...same for all 5 accumulation features...]

# Player i's accumulation attribution
# = how much the phase score would change if this player were replaced by an average player
player_accum_score_i = dot(w_accum_effective, player_delta_i)
```

Where `w_accum_effective` is the effective linear gradient of the sub-network output w.r.t. its inputs at the current team feature values (computed via `torch.autograd.grad` — one backward pass per phase per team).

This gives a true gradient-based attribution: how much does each player's above/below average performance in each phase move the phase score, and therefore the win probability.

### Output per player

```json
{
  "player": "Patrick Cripps",
  "team": "Carlton",
  "total_impact": 0.043,
  "phase_scores": {
    "accumulation": 0.031,
    "territory": 0.008,
    "chance": 0.004,
    "conversion": 0.000,
    "momentum": 0.000
  }
}
```

`total_impact` = sum of absolute phase scores × phase weight in margin head.

Top 5 players per team = 5 highest `total_impact` values from the squad.

### What drives player impact

- Players with high contested possession and clearance numbers drive Accumulation
- Players with high inside-50 and metres-gained numbers drive Territory
- Players with high score involvements drive Chance
- Players with high fantasy scores (goals/behinds weighted) drive Conversion
- Players with many games played reduce inexperience penalty in Momentum

Players who are average across all domains show near-zero attribution — correctly, since replacing them with the team mean changes nothing.

---

## Site Display (MatchCard)

### New sections to add to `MatchCard.js`

**Phase scores panel** — five rows, one per phase:

```
                   BRISBANE    MELBOURNE
Accumulation        ████░░       ░████
Territory           █████░       ░█████
Chance              ███░░░       ░░███░
Conversion          ░░███░       ██░░░░
Momentum            ████░░       ░░████
```

Each bar is proportional to the absolute phase score. Colour: home team colour for home advantage, away team colour for away advantage. The phase where the predicted winner has the largest score is labelled as the "key phase."

**Predicted margin** — "Brisbane by ~14 pts (±27)" displayed alongside win probability.

**Player attribution panel** — expandable section below the phase bars:

```
Top players — Brisbane Lions
1. Lachie Neale      +4.2%   Acc ████  Terr ██  Chance █
2. Joe Daniher       +2.8%   Conv ████  Chance ██
3. Harris Andrews    +1.9%   Terr ███  Acc ██
4. Zac Bailey        +1.4%   Conv ███
5. Jarrod Berry      +1.1%   Acc ██  Terr █

Top players — Melbourne
1. Clayton Oliver    +3.8%   Acc ████  Terr ██
...
```

Player scores shown as percentage points of win probability (+X.X%). Phase breakdown shown as small inline bars for the phases where they contribute meaningfully (threshold: >0.1% contribution to that phase).

---

## Implementation Sequence

### Phase 1: Domain features (prerequisite)
- Add `net_cp6`, `net_cl6`, `net_i50_6`, `net_r50_6` to `team_features.py`
- Register in `config/columns.py`
- `make process`

### Phase 2: Phase-structured NN
- Write `src/models/phase_nn.py` — PyTorch module with 5 sub-networks + 2 heads
- Write `pipelines/train_phase_nn.py` — training loop with combined loss
- Verify phase scores are interpretable (sanity check: Brisbane home vs weak interstate visitor should show positive scores across most phases)

### Phase 3: Prediction integration
- Modify `scripts/utils/prediction_pipeline.py` to call phase NN instead of logistic model
- Modify `scripts/generate_web_data.py` to:
  - Extract and include `phase_scores` in output
  - Compute player attribution via gradient method
  - Include top 5 players per team in output JSON

### Phase 4: Frontend
- Add phase score visualisation to `MatchCard.js`
- Add player attribution expandable panel
- Update `NextRound.js` to pass new fields through

### Phase 5: Calibration check
- Compare ECE of new model vs old on held-out test set
- If degraded, add isotonic calibration layer on top of win_prob output

---

## Key Differences From Current Model

| Aspect | Current | New |
|---|---|---|
| Architecture | Logistic regression | Phase-structured NN |
| Output | Win probability only | Win prob + margin + sigma + phase scores + player attribution |
| Interactions | None | Within-phase (sub-networks) + cross-phase (combination) |
| Calibration | Isotonic post-hoc | Heteroscedastic (structural) |
| Interpretability | Top 3 feature labels | Phase scores + per-player impact |
| Online learning | No | No (still batch — separate future consideration) |
| Training time | Seconds | Minutes (still fast — model is tiny) |

---

*Document prepared 2026-04-16. Assumes domain features from domain_framework_plan.md are implemented first.*
