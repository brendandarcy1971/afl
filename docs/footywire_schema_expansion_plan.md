# Plan: FootyWire Schema Expansion & Backfill

## Context

The current raw player data comes from AFL Tables (afltables.com) through 2025. FootyWire (footywire.com) exposes richer stats via two per-match tabs. The goal is to:
1. Expand the raw player CSV schema with FW-exclusive stats
2. Backfill historical data (all seasons) using FW's sequential MID system — decrementing from mid=11405 (2026 opening game) backwards
3. Improve model features (e.g. metres gained, score involvements, effective disposals) for better predictions

The MID formula: `fw_mid = 11405 + (our_mid - 6037)`, works for 2026+. For historical seasons, decrement: `fw_mid = 11404 - (6036 - our_mid)`.

---

## FootyWire Stats Available (confirmed by live page fetch)

### Basic Tab (`?mid=N`) — 17 columns
K, HB, D, M, G, B, T, HO, GA, I50, CL, CG (Contested Gains/Clangers), R50, FF, FA, **AF (Fantasy)**, **SC (Supercoach)**

### Advanced Tab (`?mid=N&advv=Y`) — 17 columns
CP, UP, ED, DE%, CM, GA, MI5, 1%, BO, CCL, SCL, **SI (Score Involvements)**, **MG (Metres Gained)**, **TO (Turnovers)**, **ITC (Intercepts)**, **T5 (Tackles Inside 50)**, TOG%

Bold = **not in current AFL Tables schema** — these are the new columns.

---

## Current Schema vs FW

### Already in our CSV (from AFL Tables)
- kicks, handballs, disposals, marks, goals, behinds, hit_outs, tackles, rebound_50s, inside_50s, clearances, clangers, free_kicks_for, free_kicks_against, brownlow_votes, contested_possessions, uncontested_possessions, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist, percentage_of_game_played

### New columns FW can provide
| Column | FW code | Value |
|---|---|---|
| `effective_disposals` | ED | More precise than raw disposal count |
| `disposal_efficiency` | DE% | % of disposals that were effective |
| `score_involvements` | SI | Direct offensive contribution metric |
| `metres_gained` | MG | New: overall ball movement contribution |
| `turnovers` | TO | New: negative disposal quality metric |
| `intercepts` | ITC | New: defensive intercept metric |
| `tackles_inside_50` | T5 | New: defensive pressure near goal |
| `supercoach_score` | SC | Alternative fantasy metric |

### FW provides but we already have (via AFL Tables)
- clearances (= CCL + SCL on FW), contested_possessions (CP), uncontested_possessions (UP), contested_marks (CM), marks_inside_50 (MI5), one_percenters (1%), bounces (BO), goal_assist (GA), percentage_of_game_played (TOG%)

---

## Recommendation: Which Columns to Add

**Priority 1 (add to schema, use in features):**
- `metres_gained` — strong team-level signal for ball movement dominance
- `score_involvements` — offensive contribution, correlates with scoring
- `effective_disposals` — quality-adjusted disposals (better than raw disposal count)
- `turnovers` — negative possession quality metric

**Priority 2 (add to schema for completeness, not immediately in features):**
- `disposal_efficiency` — derived from ED/DE%, redundant with ED
- `intercepts` — defensive metric, interesting but lower predictive value
- `tackles_inside_50` — niche defensive pressure stat
- `supercoach_score` — alternative to AFL fantasy, good cross-check

**Skip:**
- Duplicate columns already covered (clearances, TOG%, etc.)
- `brownlow_votes` — not on FW, keep from AFL Tables only

---

## Backfill Strategy

### MID Formula
- 2026 season: `fw_mid = 11405 + (our_mid - 6037)`
- Historical: `fw_mid = 11405 - (6037 - our_mid)` = `our_mid + 5368`
- Verify: our_mid 6036 (2025 GF) → fw_mid 11404 ✓

### Scope
| Priority | Seasons | Our MIDs | FW MIDs | Games |
|---|---|---|---|---|
| High | 2020–2025 | ~5400–6036 | ~10768–11404 | ~636 matches |
| Medium | 2015–2019 | ~4700–5399 | ~10068–10767 | ~700 matches |
| Low | pre-2015 | <4700 | <10068 | ~3500 matches |

**Note:** Advanced stats (MG, SI, TO, ITC, T5) are only available from 2016 onwards on FW.

### Deduplication
FW may have data for games already in our AFL Tables CSVs. Dedup by matching `year + round + team + player_name`. If a row exists in AFL Tables CSV, **merge** FW-only columns in (don't overwrite existing values).

---

## `scripts/scrape_fw_match.py` (implemented)

```
python3 scripts/scrape_fw_match.py --mid 6037            # single game by our internal mid
python3 scripts/scrape_fw_match.py --round "Round 1"     # all games in a round (2026)
python3 scripts/scrape_fw_match.py --season 2026         # all played games in a season
python3 scripts/scrape_fw_match.py --backfill 2016 2025  # backfill historical seasons
```

**Logic:**
1. For each game: compute `fw_mid = our_mid + 5368`
2. Fetch basic tab → parse: player names, K/HB/D/M/G/B/T/HO/GA/I50/CL/CG/R50/FF/FA
3. Fetch advanced tab → parse: CP/UP/ED/DE%/CM/MI5/1%/BO/CCL/SCL/SI/MG/TO/ITC/T5/TOG%
4. Merge on player name + team
5. For **2026+**: write full rows to `data/raw/players/*.csv` + `data/raw/matches/matches_2026.csv`
6. For **historical backfill**: open existing player CSV, merge new FW columns only (preserve AFL Tables values for overlapping columns)
7. Skip if already done (check for `metres_gained` column already non-null for that year+round)

**Rate limiting:** 1-second delay between requests; retry on 429/503.

---

## Schema Change: Player CSV Additions

Add 8 new columns to player CSVs (null for rows not yet backfilled):

```
effective_disposals, disposal_efficiency, score_involvements,
metres_gained, turnovers, intercepts, tackles_inside_50, supercoach_score
```

The `PlayerTransformer` schema check has been relaxed from exact-match to subset-check to handle both legacy (30-col) and extended (38-col) files.

---

## AFLalytics Elo Model Analysis & Recommendations

### What the Elo article proposes
Four separate team ratings updated after each game:
1. **Offence** — expected scoring shots generated
2. **Defence** — expected scoring shots conceded
3. **Scoring Accuracy** — conversion rate (goals/shots) as a separate dimension
4. **Uncertainty** — per-team standard deviation of margin prediction errors

Win probability: `CDF(predicted_margin / team_uncertainty)` — the Brownian motion element. Each team has its own noise parameter, not a global one.

Updates: classical Elo-style error correction, with 30% reversion to league mean at season end.

Result: placed **5th in probabilistic calibration** (its real strength), 10th in raw tipping.

---

### Should we add an Elo structure?

**Recommendation: No standalone Elo layer. Incorporate the best ideas as features instead.**

Reasons:
- Our logistic regression already captures the same signals as Elo ratings via rolling differentials — `net_team_won`, `net_team_margin`, `net_team_shot_margin`, z-scores
- Elo requires careful hyperparameter tuning (K-factor, season reversion %) for minimal benefit over rolling averages that are already decay-weighted
- True Elo strength: calibrated probabilities — but we already have isotonic regression calibration
- Adding Elo as a parallel system adds complexity; better to extract the 2-3 insights below and apply them directly

**Exception worth considering later:** A standalone **team-level Elo rating** (single value, updated after each game) as one additional input feature. ~50 lines of code, serves as a long-run form signal complementing our 20-game rolling window.

---

### New features inspired by the Elo model

#### Feature A: `net_shot_conversion` (reinforced by both AFLalytics articles)
The Elo model tracks Scoring Accuracy as orthogonal to shot volume. Add `net_shot_conversion` = home team (goals / scoring_shots) rolling 6 games − away team equivalent. **Highest-value addition.**

#### Feature B: `net_defensive_shots_conceded`
The Elo model separately tracks Defence (shots conceded). We have `net_team_shot_margin` but not each team's *absolute* shots-conceded rolling average. Adding `shots_against6` could disentangle strong offence from strong defence.

#### Feature C: Elo rating as a feature (optional, lower priority)
Precompute a simple Elo rating for each team up to each game (historical), feed `net_elo` as a single continuous input. Captures very long-run form that persists across seasons — complements our 20-game rolling window.

#### Feature D: Early-season signal
The Elo model reverts 30% to mean at season start because early-season form is noisy. Add a binary `early_season` feature (rounds 1–3 = 1, else 0). Simple, captures known early-round accuracy drop.

---

## Feature Engineering Improvements (AFLalytics-Inspired)

### Key insights from AFLalytics article
The article decomposes scoring as: **Score = Shots × Points per Shot** (multiplicative model).
- `ln(Score) = ln(Shots) + ln(Points per Shot)` — two orthogonal signals
- Shot volume (inside-50s, clearances generating chains) and shot quality (conversion %) are independent predictors
- Inside-50 efficiency (I50→score) and clearance quality are the dominant team-level signals

### Current model's blind spots
The current `net_team_more_shots` and `net_team_shot_margin` features capture shot volume but not **shot quality**. The current `net_fantasy6` and `net_disposal6` capture player quality but not **ball movement direction** (metres gained) or **possession efficiency** (turnovers/effective disposals).

---

### Phase 1: New rolling player stats (2016+ data, high priority)

Add to `PlayerTransformer` computed columns alongside existing `fantasy6`/`disposal6`:

| New column | Source cols | Formula | Signal |
|---|---|---|---|
| `mg6` | `metres_gained` | `rolling(6).mean()` shifted by 1 | Ball movement contribution |
| `si6` | `score_involvements` | `rolling(6).mean()` shifted by 1 | Offensive chain participation |
| `to6` | `turnovers` | `rolling(6).mean()` shifted by 1 | Negative possession quality |
| `ed6` | `effective_disposals` | `rolling(6).mean()` shifted by 1 | Disposal quality (vs raw count) |

These follow the exact same pattern as existing `fantasy6`/`disposal6` in `PlayerTransformer` — rolling mean then `.shift(1)`.

### Phase 2: New team-level aggregated features

In `aggregate_lineup_features()` ([team_features.py:92](src/data_processing/feature_engineering/team_features.py#L92)), extend the groupby to include new cols:
```python
pldf.groupby(['team', 'rid'])[['fantasy6', 'disposal6', 'inexperience', 'mg6', 'si6', 'to6', 'ed6']]
```

In `create_match_features()` ([team_features.py:107](src/data_processing/feature_engineering/team_features.py#L107)), add to `diff_columns`:
```python
diff_columns = ['fantasy6', 'disposal6', 'inexperience', 'team_won',
               'team_margin', 'team_more_shots', 'team_shot_margin',
               'mg6', 'si6', 'to6', 'ed6']  # NEW
```

In `net_advantage_count` calc ([team_features.py:169](src/data_processing/feature_engineering/team_features.py#L169)), add new metrics to `count_metrics`:
```python
count_metrics = ['fantasy6', 'disposal6', 'team_won', 'team_margin',
                 'team_more_shots', 'team_shot_margin',
                 'mg6', 'si6', 'ed6']  # NOTE: to6 excluded (lower is better, needs inversion)
```
For `to6`: `advantage_count -= 1 if net_to6 > 0 else (advantage_count += 1 if net_to6 < 0 else 0)`

### Phase 3: Shot quality feature (AFLalytics' orthogonal signal)

Add `shot_conversion` to `get_team_outcome()` — ratio of score to shots, decay-weighted:
```python
# Existing: team_shots, team_score already computed per game in the loop
team_conversion = team_score / max(team_shots, 1)  # Points per shot
total_conversion += team_conversion * weight
```
Returns `shot_conversion` in the series. This captures quality vs. volume as a separate net differential `net_shot_conversion`.

### Phase 4: Update z-score features
In `_calculate_z_scores()` and `_calculate_z_scores_prediction()`, add new metrics to `base_metrics`:
```python
base_metrics = [
    'fantasy6', 'disposal6', 'inexperience',
    'team_won', 'team_margin', 'team_more_shots', 'team_shot_margin',
    'mg6', 'si6', 'to6', 'ed6', 'shot_conversion'  # NEW
]
```

### Phase 5: Replace `disposal6` with `ed6` (longer term)
Once backfill covers 2016–2025, `ed6` (effective disposals) is strictly better than raw `disposal6`. Consider removing `disposal6` and `net_disposal6` from features, replacing with `ed6` only.

---

## Training window change

Currently `MIN_YEAR_FILTER = 1995` in `config/settings.py`. The new FW features (`mg6`, `si6`, `to6`, `ed6`) will only be populated from 2016 onwards. Pre-2016 rows will have these columns as 0 (filled by `fillna(0)`).

**Problem:** Training on 1995–2015 rows where mg6/si6/to6/ed6 are structurally zero will dilute coefficient learning — the model treats these features as uninformative for ~40% of training data.

**Recommendation:** Change `MIN_YEAR_FILTER = 2016` once the new features are added. This keeps ~1200+ complete matches (2016–2025) and ensures all feature coefficients are learned from data where every feature is meaningful.

**Migration path:**
1. Keep `MIN_YEAR_FILTER = 1995` until implementation complete (don't break pipeline)
2. After `make process && make train` with new features passes, change to `MIN_YEAR_FILTER = 2016`
3. Re-run `make process && make train` and compare accuracy
4. If accuracy drops, try `MIN_YEAR_FILTER = 2012` as middle ground

In `config/settings.py`:
```python
MIN_YEAR_FILTER = 2016  # Changed from 1995; FW advanced stats only available 2016+
```

---

## Config changes

**`config/columns.py`** — add to `FEATURE_CONTINUOUS`:
```python
'net_mg6', 'net_si6', 'net_to6', 'net_ed6', 'net_shot_conversion'
```
Add to `FEATURE_ZSCORE` (if USE_ZSCORE_FEATURES=True):
```python
'z_home_mg6', 'z_away_mg6', 'z_home_si6', 'z_away_si6',
'z_home_shot_conversion', 'z_away_shot_conversion'
```

**`config/settings.py`** — increment `CURRENT_VERSION` after changes.

---

## Files to Modify

| File | Status | Action |
|---|---|---|
| `scripts/scrape_fw_match.py` | Done | FW scraper (forward + backfill modes) |
| `src/data_processing/transformers/player_transformer.py` | Done | Schema relaxed to subset check; add `mg6`/`si6`/`to6`/`ed6` rolling calcs |
| `src/data_processing/feature_engineering/team_features.py` | Pending | Add new cols to aggregation, diff, advantage count, z-scores; add `shot_conversion` |
| `config/columns.py` | Pending | Add new net_ and z_score columns |
| `config/settings.py` | Pending | Increment `CURRENT_VERSION` |
| `Makefile` | Done | `scrape-fw` target exists |

---

## Implementation order (wait for backfill to complete first)

1. Verify backfill complete: spot-check `data/raw/players/cripps_patrick_*.csv` has `metres_gained` > 0 for 2024 rows
2. Add `mg6`/`si6`/`to6`/`ed6` rolling calcs to `PlayerTransformer` (same pattern as `fantasy6`)
3. Extend `aggregate_lineup_features()` and `create_match_features()` in `team_features.py`
4. Add `shot_conversion` to `get_team_outcome()`
5. Update `base_metrics` in both z-score methods
6. Update `config/columns.py` and `config/settings.py`
7. `make process && make train` — compare accuracy vs baseline
8. Update `engineer_prediction_features()` to include new stats in fallback/lineup branches

---

## Explanation Layer Updates (Site-Facing)

The site shows top-3 human-readable factors per match: "Carlton stronger disposals", "Carlton travel disadvantage", etc. Generated in `scripts/generate_web_data.py` via:

1. **`_get_feature_descriptions()`** (lines 31–74) — maps feature name → stat label string
2. **`calculate_top_factors()`** (lines 203–293) — ranks features by `coef × binned_value`, picks top 3, formats with templates

`scripts/generate_match_breakdown.py` has a parallel label map (lines 38–62) for the detailed logit table.

### What needs updating for each new feature

Every new feature added to the model must be registered in **both** files. No registration = feature silently omitted from explanations even if it's a top contributor.

| New feature | Label | Explanation text produced |
|---|---|---|
| `net_mg6` | `'metres gained'` | "Sydney stronger metres gained" |
| `net_si6` | `'score involvements'` | "Geelong stronger score involvements" |
| `net_to6` | `'ball use'` | "Carlton stronger ball use" |
| `net_ed6` | `'disposal efficiency'` | "Richmond stronger disposal efficiency" |
| `net_shot_conversion` | `'scoring accuracy'` | "Collingwood stronger scoring accuracy" |
| `net_shots_against6` | `'defence'` | "Brisbane stronger defence" |
| `early_season` | — | special-case: "early season form uncertainty" |
| `net_elo` (optional) | `'Elo rating'` | "Hawthorn stronger Elo rating" |

For z-score variants, add matching `z_home_*` / `z_away_*` entries with the same labels.

### `to6` sign convention
Higher `net_to6` = home team turns the ball over more = away team benefits. Must add sign-inversion logic for `to6` in `calculate_top_factors()`, matching how `net_inexperience` is already handled.

### Files to modify

| File | Lines | Change |
|---|---|---|
| `scripts/generate_web_data.py` | 31–74 | Add new feature → label mappings |
| `scripts/generate_web_data.py` | 260–280 | Sign-inversion for `net_to6` |
| `scripts/generate_match_breakdown.py` | 38–62 | Add matching label entries for logit table |

---

## Verification

1. `make process` → no errors, `xdf.parquet` has new `net_mg6`, `net_si6`, `net_to6`, `net_ed6`, `net_shot_conversion` columns
2. `make train` → accuracy ≥ baseline (target: measurable lift from shot_conversion + mg6)
3. Spot-check: 2026 predictions still run (new features populated via 2025 backfill data)
4. Check `net_advantage_count` range increases by ~4 (6→10 max) due to 4 new metrics
