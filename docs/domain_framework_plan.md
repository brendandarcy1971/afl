# Domain Framework Plan — FootyScience Model

## Overview

Restructure the feature set into five named phases that reflect the AFL game chain, using existing features plus new features derivable from already-scraped raw data. No new data sources required.

---

## Proposed Phases

| Phase | Concept | Existing Features | New Features |
|---|---|---|---|
| **1. Accumulation** | Winning and securing the ball | `net_disposal6`, `net_ed6`, `net_to6` | `net_contested6`, `net_clearance6` |
| **2. Territory** | Moving the ball up the ground | `net_mg6` | `net_i50_6`, `net_r50_6` |
| **3. Chance** | Creating and denying scoring shots | `net_team_more_shots`, `net_si6` | — |
| **4. Conversion** | Turning shots into scores | `net_team_shot_margin`, `net_team_margin`, `net_fantasy6` | — |
| **5. Momentum & Context** | Form, squad maturity, structural match conditions | `net_team_won`, `net_inexperience`, `away_team_travel`, `net_advantage_count` | — |

---

## New Features: Definition, Source, and History

### `net_contested6`
**Definition:** Net differential in team-level mean `contested_possessions` per player, rolling 20-game mean, same method as `net_ed6`.

**Source column:** `contested_possessions` in `pldf_processed.parquet`

**Coverage:**
- >97% non-null from **1999 onwards**
- Model already filters to `mid > 300` (roughly 1990s+) and `min_year_filter = 1995`
- Effective clean coverage: **1999–2026** — no meaningful gaps within the training window

**What it adds:** Captures contested ball dominance — ground balls, hard ball gets, stoppages. This is the TipJar "Contest" domain gap. Disposal count and effective disposals measure what you do with the ball; contested possessions measure how you win it in the first place. High-contested teams (Hawthorn 2008–2014, Brisbane 2019–2022) win differently to high-disposal teams (GWS, Collingwood). The model currently cannot distinguish these styles.

---

### `net_clearance6`
**Definition:** Net differential in team-level mean `clearances` per player, rolling 20-game mean.

**Source column:** `clearances` in `pldf_processed.parquet`

**Coverage:**
- ~55% non-null in recent years — the worst of the proposed new features
- Meaningful coverage only from approximately **2007 onwards** at usable rates
- Will require imputation (existing mean imputation pipeline handles this)

**What it adds:** Clearances from stoppages — particularly centre clearances — are one of the strongest single-game predictors identified in AFL analytics research. A team that wins the clearance battle controls the tempo and territory of the game. This is the part of TipJar's "Contest" domain not covered by contested possessions alone.

**Caveat:** ~45% missingness in recent data means this feature will lean heavily on mean imputation. Consider using it but monitoring its learned coefficient — if it collapses to near-zero it is being swamped by imputed values.

---

### `net_i50_6`
**Definition:** Net differential in team-level mean `inside_50s` per player, rolling 20-game mean.

**Source column:** `inside_50s` in `pldf_processed.parquet`

**Coverage:**
- ~80% non-null from **1998 onwards**
- Reasonably clean from ~2005 onwards
- Will require imputation for the ~20% gap

**What it adds:** Inside 50 entries measure the *volume* of forward entries, separate from whether they become shots. Currently `net_team_more_shots` captures shots at goal — but a team can have high inside-50 entries and low shot conversion (handballed through, rushed behind) or vice versa. Splitting entry volume from shot creation is the Territory-to-Chance distinction.

---

### `net_r50_6`
**Definition:** Net differential in team-level mean `rebound_50s` per player, rolling 20-game mean.

**Source column:** `rebound_50s` in `pldf_processed.parquet`

**Coverage:**
- ~61% non-null from **1998 onwards**
- Higher missingness than inside_50s; usable but noisier

**What it adds:** Rebound 50s measure defensive transition — clearing the ball from the defensive 50. Combined with `net_i50_6`, these two features together define territory: a team dominating inside-50s while conceding rebound-50s is attacking relentlessly; a team with high rebound-50s is defending well but may be conceding territory. Currently `net_mg6` is the only territory signal and it is one-dimensional.

**Caveat:** ~39% missingness is high. Consider whether the imputed values add noise or signal — may be worth holding back and treating as a phase-3 addition once contested and clearance features are validated.

---

## Full Feature-to-Phase Mapping

| Feature | Accumulation | Territory | Chance | Conversion | Momentum & Context |
|---|:---:|:---:|:---:|:---:|:---:|
| `net_disposal6` | X | | | | |
| `net_ed6` | X | | | | |
| `net_to6` | X | | | | |
| `net_contested6` *(new)* | X | | | | |
| `net_clearance6` *(new)* | X | | | | |
| `net_mg6` | | X | | | |
| `net_i50_6` *(new)* | | X | | | |
| `net_r50_6` *(new)* | | X | | | |
| `net_si6` | | | X | | |
| `net_team_more_shots` | | | X | | |
| `net_team_shot_margin` | | | | X | |
| `net_team_margin` | | | | X | |
| `net_fantasy6` | | | | X | |
| `net_team_won` | | | | | X |
| `net_inexperience` | | | | | X |
| `away_team_travel` | | | | | X |
| `net_advantage_count` | | | | | X |

---

## Implementation Steps

### Step 1: Add new rolling features in `team_features.py`

In `TeamFeatureEngineer._compute_player_rolling_stats()`, add rolling means for `contested_possessions`, `clearances`, `inside_50s`, `rebound_50s` — same pattern as existing `mg6`, `si6`, `to6`, `ed6`:

```python
# In the player-level rolling block (same as net_mg6 etc.)
pldf['cp6']   = pldf.groupby('player_id')['contested_possessions'].transform(
                    lambda x: x.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
pldf['cl6']   = pldf.groupby('player_id')['clearances'].transform(
                    lambda x: x.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
pldf['i50_6'] = pldf.groupby('player_id')['inside_50s'].transform(
                    lambda x: x.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
pldf['r50_6'] = pldf.groupby('player_id')['rebound_50s'].transform(
                    lambda x: x.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
```

Then aggregate to team level and compute net differentials, same as existing features.

### Step 2: Register in `config/columns.py`

Add to `FEATURE_CONTINUOUS`:
```python
'net_cp6',
'net_cl6',
'net_i50_6',
'net_r50_6',
```

### Step 3: Update `net_advantage_count` in `team_features.py`

The composite advantage count currently covers the original features. Extend it to include the new domain features (or reconsider whether `net_advantage_count` should be retired in favour of explicit phase scores — see below).

### Step 4: Increment `CURRENT_VERSION` in `config/settings.py`

Bump version to invalidate cached processed data.

### Step 5: `make process && make train`

The existing imputer handles missing values via mean imputation — no changes needed for the ~20-45% missing data in new columns.

---

## Optional: Phase Score Aggregation

Once the features are in place, the five phases can be summarised into phase scores as an intermediate representation:

```python
# Example: Accumulation phase score (normalised sum of phase features)
net_accumulation = (net_disposal6 + net_ed6 - net_to6 + net_cp6 + net_cl6) / 5
```

Phase scores would replace individual features as model inputs — a structured dimensionality reduction that encodes game-logic prior. This is the architectural step closest to TipJar's domain framework, but built from your data.

This is a second-order change and should only be considered after validating that the new raw features improve accuracy individually.

---

## Data Coverage Summary

| New Feature | Source Column | Clean From | Missing Rate | Risk |
|---|---|---|---|---|
| `net_cp6` | `contested_possessions` | 1999 | ~3% | Low |
| `net_cl6` | `clearances` | ~2007 | ~45% | Medium — imputation-heavy |
| `net_i50_6` | `inside_50s` | ~2005 | ~20% | Low-Medium |
| `net_r50_6` | `rebound_50s` | ~2005 | ~39% | Medium |

All new features fall within the model's training window (post-1995, post-mid 300). Mean imputation is already applied in the pipeline. The contested possessions feature is the highest-confidence addition; clearances carries the most risk.

---

*Plan prepared 2026-04-16. Describes proposed changes only — no implementation has occurred.*
