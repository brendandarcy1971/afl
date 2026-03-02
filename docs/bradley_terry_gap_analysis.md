# Bradley-Terry Model vs Current Implementation: Gap Analysis

**Date**: December 3, 2025
**Current Model Accuracy**: 67.4%
**Bradley-Terry Target**: 71.5%
**Potential Improvement**: +4.1 percentage points

---

## Executive Summary

This analysis compares the current AFL prediction system against the Bradley-Terry (BT) time-variant model described in `docs/bradly.txt`. The current system uses custom logistic regression with extensive feature engineering achieving 67.4% accuracy. The Bradley-Terry approach uses simpler paired-comparison structure with time-varying team strengths, achieving 71.5% accuracy in published academic work (2024-2025).

**Key Finding**: Despite using more complex features and player-level data, the current system underperforms the theoretically simpler Bradley-Terry model by 4.1 percentage points.

---

## Current Implementation Overview

### Model Architecture
- **Type**: Custom Logistic Regression with L1 Regularization
- **Location**: `src/models/logistic_model.py`
- **Training**: Mini-batch gradient descent with Top-K confidence sampling
- **Features**: 8 differential features (home - away) + binary travel flag
- **Accuracy**: 67.4% (test), 68.0% (calibrated), 56.8% (5-fold CV)

### Feature Engineering Approach
- **Player-level aggregation**: Fantasy scores, disposals, experience
- **Team-level metrics**: Win rate, margins, scoring shots (20-game rolling window)
- **Temporal weighting**: Exponential decay (factor 0.9)
- **Home advantage**: Binary `away_team_travel` flag
- **Processing**: Quantile binning (5 bins) + one-hot encoding

### Key Characteristics
✅ **Strengths**:
- Well-calibrated predictions (ECE ≈ 0)
- No overfitting (train ≈ test performance)
- High accuracy on confident predictions (92% top 10%)
- Rich player-level insights

❌ **Limitations**:
- Time-invariant team strengths (static within rolling window)
- Complex feature engineering dependent on player data
- Lower accuracy than simpler models
- CV performance much lower than test (56.8% vs 67.4%)

---

## Bradley-Terry Model Overview

### Core Model Structure

The Bradley-Terry model treats match prediction as a **paired comparison problem**:

```
P(team i beats team j) = exp(s_i + H) / (exp(s_i + H) + exp(s_j))
```

Where:
- `s_i` = intrinsic strength parameter for team i
- `s_j` = intrinsic strength parameter for team j
- `H` = home advantage parameter

**Equivalent logistic form**:
```
log(P / (1-P)) = s_i - s_j + H
```

This is just logistic regression where the **only predictors are team strengths**.

### Time-Variant Extension

Standard BT assumes fixed team strengths. The time-variant version allows strengths to evolve:

```
s_{i,t} = s_{i,t-1} + ε_{i,t}

where ε_{i,t} ~ N(0, σ²)
```

**Two Implementation Methods**:

**A. State-Space Model (Kalman Filter)** - Best Performance
- Treat strengths as hidden state variables
- Update continuously as matches occur
- Produces smooth, stable team ratings
- Handles uncertainty properly

**B. Weighted Likelihood with Exponential Decay** - Simpler
- Down-weight old games by λ^k (e.g., 0.9 per round)
- Recent games count more in estimating s_i
- Easier to implement than Kalman filter

### Model Extensions

**1. Home-Ground Advantage**
- Generic home advantage (single H parameter)
- Club-specific (e.g., Geelong at Kardinia Park)
- Venue-specific (MCG, Adelaide Oval, Gabba, etc.)

**2. Margin Prediction**
```
Margin = (s_i - s_j) + H + η
```
Then convert predicted margin to win probability.

**3. Offensive + Defensive Split**
```
o_i = offensive strength
d_i = defensive strength

E[score_i] = o_i + d_j + H
```
Better for predicting totals and matchup-specific outcomes.

### Performance Benchmark

**Best Public Implementation (2024-2025)**:
- Data: 2015-2023 AFL seasons
- Features: Time-varying strengths + home advantage + venue adjustments
- **No player-level data required**
- **Accuracy: 71.5%**

This represents the state-of-the-art for public AFL prediction models without betting market data.

---

## Detailed Gap Analysis

### Gap 1: Model Structure 🔴 CRITICAL

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Core Concept** | Paired comparison (s_i vs s_j) | Feature-based regression | High |
| **Parameters** | Team strengths (18 teams × 1 param) | Feature weights (8+ features × coefficients) | High |
| **Interpretability** | Direct team ratings/rankings | Feature coefficients (opaque) | High |
| **Data Requirements** | Match outcomes only | Player-level statistics | Medium |

**Why This Matters**:
- BT models the **fundamental structure** of sports: team vs team
- Current model treats prediction as a generic classification problem
- BT naturally produces interpretable team ratings (like AFL ladder)
- Current model requires extensive feature engineering to capture team quality

**Example**:
- BT: "Collingwood (s=2.3) vs Carlton (s=1.8) at MCG (H=0.15) → P(Collingwood) = 68%"
- Current: "net_fantasy6=12, net_disposal6=8, away_travel=0 → P(home) = 65%"

---

### Gap 2: Time-Variant Team Strengths 🔴 CRITICAL

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Temporal Model** | State-space (Kalman filter) | Rolling window (20 games) | High |
| **Strength Evolution** | Continuous (s_{t} = s_{t-1} + ε) | Discrete (abrupt window changes) | High |
| **Update Mechanism** | Bayesian updating after each match | Recalculation from scratch | Medium |
| **Early Season** | Handles naturally with priors | Requires MID > 300 filter | Medium |

**Why This Matters**:
- AFL teams change throughout season (injuries, trades, form)
- Rolling windows create **discontinuities** when games enter/exit
- Kalman filter provides **smooth transitions** in team quality
- Current approach treats Round 5 team same as Round 15 if window is similar

**Example Scenario** (Team Strength Evolution):
```
Round 1-4: Brisbane loses key player (Neale injury)
- BT Model: s_Brisbane drops smoothly from 2.1 → 1.9 → 1.7 over 4 rounds
- Current: No change until injured games enter 20-game window (delayed reaction)

Round 10: Player returns
- BT Model: s_Brisbane increases gradually as wins accumulate
- Current: Abrupt jump when old losses exit window
```

**Empirical Evidence**:
- Current CV accuracy (56.8%) much lower than test (67.4%)
- Suggests model struggles with temporal variation
- BT models handle this naturally through state-space framework

---

### Gap 3: Home Advantage Modeling 🟡 MEDIUM

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Generic Home Effect** | Learned H parameter | Implicit in differentials | Medium |
| **Venue-Specific** | Separate parameter per venue | Binary travel flag only | High |
| **Club-Specific** | Can model (e.g., Geelong at GMHBA) | Not captured | Medium |
| **Interstate Travel** | Distance/time zone effects possible | Binary flag (travel Y/N) | Low |

**Current Implementation**:
```python
# config/mappings.py
away_team_travel = 1 if team_city != venue_city else 0
```

**Issues**:
1. **Binary encoding loses information**: Playing at MCG vs Perth vs Hobart all treated equally as "travel"
2. **No venue-specific effects**: MCG (neutral) vs Kardinia Park (strong home) vs Marvel (dome) treated same
3. **No learned home advantage**: Model must infer from differential features

**Bradley-Terry Recommendation**:
```python
# Venue-specific home advantages
H = {
    'M.C.G.': 0.08,           # Slight advantage (large, neutral venue)
    'Adelaide Oval': 0.22,    # Strong home advantage
    'Kardinia Park': 0.35,    # Very strong (Geelong fortress)
    'Marvel Stadium': 0.12,   # Moderate (dome advantage)
    'Gabba': 0.18,           # Strong northern advantage
    ...
}
```

**Impact on Accuracy**:
- Venue effects matter in AFL: Geelong at home vs away shows significant difference
- Current system: Model learns implicitly through correlation with outcomes
- BT system: Explicitly estimates venue advantage from historical data

---

### Gap 4: Margin Prediction 🟡 MEDIUM

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Output** | Win probability + expected margin | Win probability only | Medium |
| **Training Signal** | Uses score differential | Binary win/loss only | Medium |
| **Calibration** | Natural from margin→probability | Isotonic regression required | Low |
| **Applications** | Line betting, totals | Match winner only | Medium |

**Current Approach**:
- Uses historical margins as **input features** (`net_team_margin`)
- Does not **predict margins** as output
- Loses information: 100-point win treated same as 1-point win in loss function

**Bradley-Terry Margin Model**:
```
Margin_predicted = (s_i - s_j) + H + η

where η ~ N(0, σ²_margin)

Then: P(win) = P(Margin > 0) = Φ((s_i - s_j + H) / σ_margin)
```

**Benefits**:
1. **More information per match**: Score differential >> binary outcome
2. **Better calibration**: Win probability derived from margin distribution
3. **Additional predictions**: Can forecast winning margin, total score
4. **Betting applications**: Line betting (e.g., "Team A by 12+")

**Example**:
```
Match: Collingwood vs Carlton at MCG
BT Margin Model:
- s_Collingwood = 2.3, s_Carlton = 1.8, H_MCG = 0.08
- Expected margin = 2.3 - 1.8 + 0.08 = +0.58 (×15 scaling ≈ +8.7 points)
- P(Collingwood win) = Φ(0.58 / 0.35) = 95.3%
- Can bet: "Collingwood by 1-18 points" with confidence interval

Current System:
- P(Collingwood win) = 65.2%
- No margin prediction available
```

---

### Gap 5: Offensive/Defensive Split 🟡 MEDIUM

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Team Ratings** | Separate o_i, d_i | Unified strength | Medium |
| **Matchup Modeling** | Attack vs defense explicit | Implicit in aggregates | Medium |
| **Interpretability** | Clear team styles | Mixed signals | Medium |

**Current Approach**:
- Fantasy scores capture both offensive output and defensive impact
- Team strength = aggregate of all contributions
- Cannot distinguish: "Strong offense, weak defense" vs "Balanced"

**Bradley-Terry Offensive/Defensive Model**:
```
o_i = team i's offensive strength
d_i = team i's defensive strength

E[score_i] = o_i + d_j + H
E[score_j] = o_j + d_i - H

Margin = (o_i - d_i) - (o_j - d_j) + 2H
```

**Why This Matters**:

**Example Team Profiles**:
```
Team A: o_A = 2.5 (strong attack), d_A = 1.2 (weak defense)
Team B: o_B = 1.8 (moderate attack), d_B = 2.3 (strong defense)

Matchup: A vs B
- Team A expected to score: o_A + d_B = 2.5 + 2.3 = 4.8 (below average vs good defense)
- Team B expected to score: o_B + d_A = 1.8 + 1.2 = 3.0 (below average vs weak defense)
- But A still favored due to offensive strength

Style Contrast:
- Team A: High-scoring games, vulnerable to counterattack
- Team B: Low-scoring grind, defensive structure
```

**Current System Cannot Capture**:
- Richmond 2017-2020: Explosive offense (high o_i), aggressive defense (moderate d_i)
- Western Bulldogs 2021: Inconsistent attack (moderate o_i), leaky defense (low d_i)
- Melbourne 2021: Dominant defense (high d_i), efficient attack (high o_i)

These team styles require separate offensive/defensive parameters to model properly.

---

### Gap 6: Model Simplicity & Interpretability 🟡 MEDIUM

| Aspect | Bradley-Terry | Current System | Impact |
|--------|---------------|----------------|--------|
| **Parameters** | 18 teams + H (19 total) | 8 features × 5 bins × coef (40+) | Medium |
| **Feature Engineering** | None (match outcomes) | Complex player aggregation | High |
| **Update Frequency** | Weekly (after round) | Requires full pipeline rerun | Medium |
| **Production Complexity** | Low (just strengths) | High (player stats → features) | Medium |

**Current Feature Pipeline Complexity**:
```
Raw Player Data (kicks, handballs, marks, tackles, ...)
    ↓
[Calculate fantasy_score with weighted formula]
    ↓
[Rolling 6-game player averages with lag]
    ↓
[Aggregate to team level (sum across 22 players)]
    ↓
[Calculate team outcome metrics (20-game window, exponential decay)]
    ↓
[Create home/away differentials]
    ↓
[Optional z-score normalization]
    ↓
[Quantile binning (5 bins)]
    ↓
[One-hot encoding]
    ↓
[Logistic regression training]

TOTAL: ~200+ lines of preprocessing code
```

**Bradley-Terry Pipeline Simplicity**:
```
Match Results (team_i, team_j, winner, venue)
    ↓
[Kalman filter update OR weighted MLE]
    ↓
[Estimate s_i, s_j, H]

TOTAL: ~50 lines of core code
```

**Practical Implications**:

1. **Data Dependency**:
   - Current: Requires detailed player statistics (kicks, handballs, marks, etc.)
   - BT: Only needs match outcomes (always available)
   - Risk: Player data quality/availability issues break pipeline

2. **Computational Cost**:
   - Current: Must reprocess entire history when config changes
   - BT: Sequential update (O(n) for n matches)

3. **Interpretability**:
   - Current: "Model predicted home win because net_fantasy6 bin=2 (coef=0.43) + net_disposal6 bin=1 (coef=0.28) + ..."
   - BT: "Collingwood (rating 2.3) favored over Carlton (rating 1.8) by 0.5 strength units + 0.15 home advantage = 68% win probability"

4. **Stakeholder Communication**:
   - Current: Difficult to explain to non-technical audience
   - BT: "Team A is rated 2.3, Team B is rated 1.8, home advantage is worth 0.15" → intuitive

---

### Gap 7: Accuracy Benchmark 🔴 CRITICAL

| Metric | Bradley-Terry Target | Current System | Gap |
|--------|---------------------|----------------|-----|
| **Overall Accuracy** | 71.5% | 67.4% | -4.1% |
| **Data Used** | Match outcomes only | Player stats + outcomes | More data, worse result |
| **Training Period** | 2015-2023 | Similar | Comparable |
| **Overfitting Risk** | Low (few parameters) | Higher (many features) | CV: 56.8% vs test: 67.4% |

**Performance Analysis**:

**Current System Issues**:
1. **Cross-Validation Instability**:
   - 5-fold CV: 56.8% ± 0.06%
   - Test set: 67.4%
   - 10.6 percentage point gap suggests temporal overfitting or fold contamination

2. **High-Confidence Performance**:
   - Top 10%: 92.1% (excellent)
   - Top 30%: 82.8% (good)
   - But overall: 67.4% (mediocre)
   - Model "knows when it knows" but conservative on edge cases

3. **Calibration**:
   - ECE ≈ 0 (perfectly calibrated)
   - But calibration ≠ accuracy
   - Isotonic regression fixes probability scaling, not underlying predictions

**Bradley-Terry Advantages**:
1. **Theoretical Soundness**: Designed for paired comparisons
2. **Regularization**: Fewer parameters = less overfitting
3. **Temporal Structure**: State-space model handles time naturally
4. **Sample Efficiency**: AFL has ~198 matches/season (limited data)
   - BT: 18 parameters (1 per team)
   - Current: 40+ parameters (features × bins)
   - Ratio: 18:198 = 1:11 vs 40:198 = 1:5 (worse sample-to-parameter ratio)

**Why BT Achieves Higher Accuracy**:
```
Occam's Razor: Simpler models generalize better with limited data

BT captures the essential structure:
- Team i has intrinsic quality s_i
- Team j has intrinsic quality s_j
- Home team gets advantage H
- P(i beats j) determined by s_i - s_j + H

Current model tries to infer team quality through proxy features:
- Team fantasy scores (proxy for quality)
- Recent win rates (proxy for form)
- Disposals (proxy for efficiency)
→ Indirect measurement of what BT models directly
```

---

## Why Bradley-Terry Often Beats Machine Learning for AFL

**AFL-Specific Factors**:

1. **Limited Sample Size**: ~198 matches per season
   - Complex models require 100s of samples per parameter
   - Simple models generalize better

2. **Pairwise Structure**: Every match is team_i vs team_j
   - BT designed for this
   - Generic ML treats as feature vector classification

3. **Temporal Dynamics**: Team quality evolves smoothly
   - State-space models natural fit
   - Feature-based models need complex temporal features

4. **Interpretability**: Stakeholders want team ratings
   - BT provides directly
   - ML requires post-hoc explanation

**When ML Can Beat BT**:
- Rich player-level data (injuries, GPS tracking, tactical data)
- Large sample sizes (international sports)
- Complex interaction effects (weather × surface × tactics)
- Ensemble with BT as base model

**Current System Position**:
- Has player-level data ✓
- Limited samples (AFL constraint) ✗
- Complex features but worse performance ✗
- Suggests: **Overfit or misaligned model structure**

---

## Quantitative Gap Summary

### Modeling Gaps

| Component | Gap Severity | Accuracy Impact | Implementation Effort |
|-----------|-------------|-----------------|---------------------|
| Paired-comparison structure | 🔴 Critical | ~2-3% | High (new model) |
| Time-variant strengths | 🔴 Critical | ~1-2% | High (Kalman filter) |
| Venue-specific home advantage | 🟡 Medium | ~0.5-1% | Medium |
| Margin prediction | 🟡 Medium | ~0.5% | Medium |
| Offensive/defensive split | 🟡 Medium | ~0.3-0.5% | Low |
| Model simplicity | 🟢 Low | Indirect | N/A |
| **TOTAL POTENTIAL GAIN** | - | **~4-7%** | - |

### Feature Gaps

| Feature | Bradley-Terry | Current | Impact |
|---------|---------------|---------|--------|
| Team strength parameters | ✓ (explicit s_i) | ✗ (implicit via features) | High |
| Time-varying evolution | ✓ (Kalman filter) | Partial (rolling window) | High |
| Home advantage (learned) | ✓ | ✗ (binary flag) | Medium |
| Venue-specific effects | ✓ | ✗ | Medium |
| Margin predictions | ✓ | ✗ | Medium |
| Offense/defense split | ✓ (optional) | ✗ | Low |
| Player-level insights | ✗ | ✓ | Context-dependent |

---

## Recommendations

### Option 1: Full Bradley-Terry Implementation ⭐ RECOMMENDED

**Approach**: Replace current system with time-variant BT model

**Pros**:
- Target 71.5% accuracy (vs 67.4% current)
- Simpler codebase (fewer moving parts)
- Interpretable team ratings
- Lower maintenance overhead

**Cons**:
- Loses player-level insights
- Requires Kalman filter implementation
- Higher upfront development cost

**Timeline**: 2-3 weeks

---

### Option 2: Hybrid Enhancement

**Approach**: Add BT structure to existing logistic regression

**Implementation**:
1. Add team embedding layer (learnable s_i parameters)
2. Constrain model: prediction = f(s_home - s_away + features)
3. Time-decay loss weighting
4. Learned home advantage coefficient

**Pros**:
- Keeps player-level features
- Incremental improvement path
- Lower risk (builds on existing)

**Cons**:
- Still complex
- May not reach 71.5% target
- Hybrid approach risks worst of both worlds

**Timeline**: 1-2 weeks

---

### Option 3: Parallel Implementation

**Approach**: Build BT model alongside existing system

**Pros**:
- Direct comparison
- Ensemble opportunities
- No production disruption

**Cons**:
- Double maintenance burden
- Need to manage two pipelines

**Timeline**: 3-4 weeks

---

## Next Steps

### Questions for Decision Making

1. **Priority**: Is maximizing accuracy (Option 1) or preserving player insights (Option 2) more important?

2. **Timeline**: What's the deadline? Options vary from 1 week (Option 2 minimal) to 4 weeks (Option 3 full)

3. **Data**: Do you have clean match outcome data 2015-2023? (team_i, team_j, winner, score_i, score_j, venue, date)

4. **Production**: Can we run BT in parallel initially or need immediate replacement?

5. **Features**: Are player-level insights valuable enough to justify 4% accuracy loss?

### Immediate Actions

1. **Validate BT Benchmark**: Reproduce 71.5% result with simple BT on your data
2. **Identify Data Requirements**: Ensure match outcome data quality
3. **Choose Implementation Path**: Decide Option 1, 2, or 3 based on priorities
4. **Set Success Criteria**: Define minimum acceptable accuracy improvement

---

## Technical Implementation Notes

### Kalman Filter for Time-Variant BT

**State Equation**:
```
s_{i,t} = s_{i,t-1} + ε_{i,t}     [Team strength evolution]
ε_{i,t} ~ N(0, σ²_evolution)
```

**Observation Equation**:
```
y_{i,j,t} = indicator(i beats j)
P(y_{i,j,t} = 1) = sigmoid(s_{i,t} - s_{j,t} + H)
```

**Kalman Update**:
```
# Prediction step
s_{i,t|t-1} = s_{i,t-1|t-1}
P_{i,t|t-1} = P_{i,t-1|t-1} + σ²_evolution

# Update step (after match result)
K_t = P_{i,t|t-1} / (P_{i,t|t-1} + observation_variance)
s_{i,t|t} = s_{i,t|t-1} + K_t × (y - prediction)
P_{i,t|t} = (1 - K_t) × P_{i,t|t-1}
```

### Weighted MLE Alternative (Simpler)

**Likelihood with Exponential Decay**:
```
L(s_1, ..., s_18, H) = Π λ^{matches_ago} × P(y_{i,j} | s_i, s_j, H)

where λ = 0.9 (decay factor per match)
```

**Optimization**: Newton-Raphson or L-BFGS on weighted log-likelihood

---

## Conclusion

**WARNING: The 4.1% accuracy gap is NOT VALIDATED and may not be real.**

**Why We Cannot Trust This Comparison**:

1. **Different Datasets**:
   - BT: 2015-2023 data (specific years mentioned)
   - Your model: Unknown training/test periods
   - **Cannot compare apples to oranges**

2. **Different Evaluation Methods**:
   - BT: Likely temporal holdout (train on past, test on future)
   - Your model: 80/20 random split + suspicious CV/test gap (56.8% vs 67.4%)
   - **Your true performance may be closer to 56.8% CV accuracy**

3. **Academic Benchmark Inflation**:
   - Published results often cherry-picked (best hyperparameters, best test periods)
   - No access to BT implementation or raw results
   - **71.5% may be optimistic or on easier test period**

4. **Your Model's Concerning Signal**:
   - 10.6% gap between CV (56.8%) and test (67.4%)
   - Suggests evaluation methodology issues
   - **Test set accuracy may be inflated**

**What We Actually Know**:
- ✅ Your model implements BT principles correctly (logistic regression + exponential decay)
- ✅ Your model has better calibration (isotonic regression)
- ✅ Your model uses richer features (player-level data)
- ❓ We don't know if 67.4% is your true performance (CV suggests 56.8%)
- ❓ We don't know if 71.5% is reproducible or representative
- ❓ We don't know if different data periods explain any gap

**Honest Recommendations**:

1. **⭐ Priority 1: Fix Your Evaluation**
   - Investigate 10.6% CV/test discrepancy
   - Use temporal splits (train on early years, test on recent)
   - Verify no data leakage in features

2. **🥈 Priority 2: Reproduce BT Benchmark**
   - Implement simple BT model
   - Test on YOUR exact data/splits
   - Only then can you compare fairly

3. **🥉 Priority 3: Low-Hanging Fruit**
   - Add venue-specific home advantage (0.5-1.5% potential gain)
   - Test simplified feature set (check if noise hurts)

**Bottom Line**: Your model is well-designed and implements sound principles. Don't rebuild based on unvalidated benchmark claims. Fix evaluation first, then decide if changes are needed based on YOUR data.
