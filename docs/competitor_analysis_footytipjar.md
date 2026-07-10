# FootyTipJar vs FootyScience — Contrasting Analysis

## Context

This is a research report comparing footytipjar.com against the FootyScience (footyscience.com) AFL prediction model. The goal is to identify weaknesses in the FootyScience model by contrast — no code changes are recommended.

Full FootyTipJar methodology captured in [footytipjar_methodology.md](footytipjar_methodology.md).

---

## FootyTipJar: What We Know

### Performance (2026 to date, Round 5)

- **Overall accuracy:** 75.6% (34/45 tips)
- **Confidence tiers:**
  - High confidence: 76.0% accuracy
  - Moderate confidence: 84.6% — *best tier*
  - Low confidence: 57.1%
- **Upset detection:** 27.3% (3/11 upsets identified) — self-described weakest area
- **Margin MAE:** 23.0 points average
- Round-by-round: R5=88.9%, R3=85.7%, R2=85.7%, R4=62.5%, R0=80.0%, R1=55.6%

Note: moderate-confidence predictions outperform high-confidence ones — a likely calibration overconfidence issue at high tiers.

### Architecture (from their published methodology)

- **Domain decomposition:** Six contest domains — Contest, Territory, Retention, Chance, Finish, Pressure — each updated via online learning after every match
- **Combination:** Adaptive Ridge regression with recency weighting produces a composite match proxy
- **Non-linear adjustments:** Rest, travel, lineup strength, venue familiarity, weather, injury impact — applied on top of the proxy
- **Margin model:** Heteroscedastic — separate regressions for predicted margin and match-specific uncertainty; win probability derived from normal CDF
- **Calibration:** Claims "when the model says 70%, the team really does win about 70% of the time"
- **Online learning:** Domain ratings carry prior-season state and recalibrate with each round's results
- **Walk-forward integrity:** Tips locked before first game of each round; no future data leaks
- **Evaluation:** Tip accuracy, log loss, Brier score, margin MAE/RMSE, calibration curves

### Product scope (beyond match predictions)

- Projected margins
- Player stat projections
- SuperCoach score projections
- AFL Fantasy rankings
- Brownlow Medal vote predictions
- Coleman Medal race tracking
- Ladder/finals predictions (full McIntyre system simulation)
- Premiership odds
- Value bets

---

## FootyScience Model: Key Characteristics

### Features
- 11 net (home minus away) continuous features: `fantasy6`, `disposal6`, `inexperience`, `team_won`, `team_margin`, `team_more_shots`, `team_shot_margin`, `mg6`, `si6`, `to6`, `ed6`
- 1 binary feature: `away_team_travel`
- 1 composite meta-feature: `net_advantage_count`
- Optional z-score variants (experimental, not used by default)

### Model
- Custom mini-batch logistic regression with L1 regularisation
- Confidence percentile training (only top 20% most confident predictions used in gradient update)
- Isotonic regression calibration (achieves near-perfect ECE ≈ 0)
- Test accuracy: 68.65%; Top-10% confidence accuracy: 86.54%

### Rolling Windows
- Player rolling stats: 20-game window, mean aggregation
- Team outcomes (wins/margins/shots): exponential decay (α=0.9), 20 rounds
- Lag applied during training (prevents leakage)

---

## Identified Weaknesses (by contrast with FootyTipJar)

### 1. Raw Accuracy Gap
FootyTipJar reports **75.6%** over 45 games in 2026. FootyScience test accuracy is **68.65%** on historical data (2012–2025). This 7-point gap is meaningful, though:
- The samples are different (FTJ is 2026 live; FS is held-out historical)
- FTJ has not disclosed methodology, so it is unknown if this is overfitted to 2026
- However, the gap is large enough to treat as a genuine signal

*Weakness:* The model's accuracy ceiling may be constrained by its feature set and linear architecture, particularly for non-favourite games.

### 2. No Upset Detection Logic
FootyTipJar explicitly tracks upset predictions as a category (they get 27.3% right on them). FootyScience has no such capability — it produces a single probability per match, with no structural mechanism to flag or reason about upsets differently to non-upsets.

*Weakness:* The model does not distinguish between "correctly identifying heavy favourites" and "correctly identifying close or counter-narrative games." Its top-10% confidence accuracy (86.5%) suggests it is good at the former but provides no signal on the latter.

### 3. Homoscedastic Output — No Match-Specific Uncertainty
FootyTipJar uses a **heteroscedastic margin model**: one regression for the predicted margin, a second for match-specific uncertainty. Win probability is then derived from the normal CDF, so confidence intervals are wider for genuinely unpredictable games and tighter for mismatches.

FootyScience produces a single probability from logistic regression with no mechanism to express that some 60% predictions are structurally uncertain while others are merely close. Every prediction at the same probability is treated as having the same confidence, regardless of whether the match is a derby, a wet-weather game, or an injury-depleted side.

*Weakness:* The model cannot distinguish between "uncertain 60%" and "confident 60%." This is almost certainly why the calibration holds at moderate confidence but would likely break at extreme tiers — there is no per-match uncertainty estimate to widen the distribution when needed.

### 4. Frozen Coefficients — No Online Learning
FootyTipJar's domain ratings update via online learning after every match. Mid-season, its weights reflect 2026 results. FootyScience retrains from scratch on historical data and produces frozen coefficients; the model's weights do not change during the live season unless `make train` is run manually.

Form signals are carried entirely by rolling windows, but the underlying model weights — what each feature is worth — never adapt. If 2026 AFL is systematically different from historical patterns (rule changes, game style shifts), FootyScience cannot detect or respond to this.

*Weakness:* The model's feature weights are frozen at training time and do not update as the 2026 season progresses. FootyTipJar's domain ratings are alive; FootyScience's coefficients are not.

### 5. No Domain Decomposition — Single Composite Signal
FootyTipJar decomposes each game into six independent domains: Contest, Territory, Retention, Chance, Finish, Pressure. Each is tracked and weighted separately. This means the model can detect structural mismatches — a team that dominates Territory but loses Contest — and weight them appropriately.

FootyScience collapses all signals into net differentials of aggregated player stats. A team that leads on disposals but concedes in contested possessions produces an averaged signal that obscures the split. There is no framework for detecting or exploiting domain-level divergence.

*Weakness:* The model has no concept of competitive domains. A team that is strong in some dimensions and weak in others looks the same as a team that is average across all dimensions, if the net differentials are similar.

### 6. Non-Linear Adjustments vs Binary Flag
FootyTipJar applies **non-linear adjustments** for rest, travel, lineup strength, venue familiarity, weather, and injury. FootyScience has one binary travel flag (`away_team_travel`) and nothing else in this category.

The non-linearity matters specifically for rest: the DonTheStat data shows a 3-day deficit drives a ~13 percentage point win rate shift, while a 1-day deficit shows almost no effect. A linear or binary feature cannot capture this threshold structure.

*Weakness:* Contextual adjustments (rest, weather, injury, venue familiarity) are either absent or modelled as binary, not as the non-linear effects they demonstrably are.

### 7. No Upset Detection Logic
FootyTipJar explicitly tracks upset predictions as a category (they get 27.3% right on them). FootyScience has no such capability — it produces a single probability per match, with no structural mechanism to flag or reason about upsets differently to non-upsets.

*Weakness:* The model does not distinguish between "correctly identifying heavy favourites" and "correctly identifying close or counter-narrative games."

### 8. Overconfident at High Confidence
FootyTipJar's pattern (moderate > high confidence accuracy) hints they may have a calibration issue at high confidence. FootyScience achieves near-perfect ECE via isotonic calibration, but:
- The isotonic calibration is fitted on the **same validation split** used for model evaluation, not a separate holdout. This risks calibration overfit.
- The `confidence_percentile = 0.2` training trick (only training on the 20% most confident predictions) was tuned for accuracy, not calibration — it may produce a model that is systematically overconfident near 50% because gradients from uncertain predictions are suppressed.
- There is no separate test of whether calibration is stable across seasons or against live 2026 predictions.

*Weakness:* Calibration may look better on paper than it performs in practice due to no independent holdout for calibration validation.

**References:**

- [Probability calibration — scikit-learn documentation](https://scikit-learn.org/stable/modules/calibration.html) — Explicitly states isotonic regression "is more prone to overfitting, especially on small datasets" and performs reliably only with ~1000+ samples. Recommends a calibration set "independent of the training data used to fit the classifier in the first place" — fitting on the same validation split used for evaluation produces a biased calibrator.

- Niculescu-Mizil, A. & Caruana, R. (2005). *Predicting Good Probabilities With Supervised Learning.* ICML. — Seminal calibration paper showing isotonic regression outperforms Platt scaling only when sufficient calibration data exists; otherwise it overfits the calibration curve. Standard reference for calibration methodology.

### 9. Linear Model, No Interaction Terms
FootyScience is a logistic regression (degree=1, no interaction terms). Many real predictive signals in AFL are non-linear or interactive:
- A team with high disposal rate against a team with high turnover rate creates an interaction the model cannot capture
- The relationship between travel disadvantage and fixture difficulty (e.g. travel *plus* short turnaround) cannot be captured
- Home ground familiarity varies across venues; the model treats travel as a binary flag, not a continuous effect

FootyTipJar explicitly applies non-linear adjustments and uses Ridge regression over domain composites — a fundamentally richer architecture.

*Weakness:* The model cannot learn non-linear relationships between features or interactions between home/away differentials.

### 10. No Rest Days / Short Turnaround Signal
FootyScience has no feature for days of rest between games. In 2026, fixtures increasingly include:
- Back-to-back short-turnaround games (6–7 days vs 14 days)
- Teams coming off interstate travel into another interstate game
- Teams with a bye advantage before finals

The travel binary flag (`away_team_travel`) captures long-distance venue travel but does not capture fatigue from a compressed schedule.

*Weakness:* The model is blind to fixture-driven fatigue, which is a known, documentable effect in AFL research.

**References:**

- Aughey, R.J. (2010). *Australian football player work rate: evidence of fatigue and pacing?* International Journal of Sports Physiology and Performance. [PubMed](https://pubmed.ncbi.nlm.nih.gov/20861528/) — GPS tracking study showing high-intensity running and maximal accelerations decline significantly in later quarters. Directly refutes the "pacing" hypothesis; fatigue is the primary driver of late-game performance drops.

- [Evaluating match running performance in elite Australian football: a narrative review](https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/s13102-021-00362-5) — BMC Sports Science, 2021. Reviews evidence that short turnarounds (≤6 days vs ≥12 days) reduce relative total distances, suggesting accumulated fatigue across a compressed schedule.

- [Physicality of AFL makes recovery harder — Deakin University](https://this.deakin.edu.au/career/physicality-of-afl-makes-recovery-harder/) — Notes that most players need 4–5 days to recover; AFL's physical demands (up to 15km per match, high-velocity collisions) make it one of the hardest sports to recover from quickly.

- [Effects of congested fixture periods on tactical and physical performance in elite football — PubMed](https://pubmed.ncbi.nlm.nih.gov/25765524/) — Cross-sport study widely cited in AFL conditioning literature. Finds reduced tactical synchronisation under congested schedules even when raw distance metrics remain similar.

- [2026 Essendon AFL Fixture Analysis — DonTheStat](https://www.donthestat.com/post/2026-essendon-afl-fixture-analysis-what-three-seasons-of-data-tell-us-about-rest-advantage) — Analyses 2023–2025 AFL seasons. Teams with 3+ extra days of rest won at **62–63%** vs. expected ~50%. Small gaps (1 day) show no meaningful effect; the performance threshold appears at ~3 days differential.

- [Time-variant Bradley-Terry models for AFL — arXiv, 2024](https://arxiv.org/html/2405.12588v1) — Achieves 71.5% prediction accuracy but explicitly excludes rest days. Authors acknowledge fixture scheduling and sleep disruption from interstate travel as unmodelled factors, treating it as a known limitation of their approach.

### 11. No Head-to-Head or Venue-Specific Records
The model uses no record of historical matchups between specific teams at specific venues. FootyTipJar explicitly models **venue familiarity** as a named non-linear adjustment. Some venues (MCG, Gabba, UTAS) have well-documented biases not explained by travel alone.

*Weakness:* Ground-specific effects beyond travel distance are not modelled.

**References:**

- [AFL Home-Field Advantage Analysis — AusSportsTipping](https://www.aussportstipping.com/sports/afl/home_advantage/) — League-wide home win rate is 56.62% vs 42.53% away (a 14-point gap), but the advantage is highly uneven: Geelong's home advantage is +25.9 percentage points; Carlton's is only +2.4. Travel alone does not explain this variance.

- [Home Ground Advantage: Myth, Fortress or Measurable Edge? — BigFooty](https://www.bigfooty.com/2026/04/home-ground-advantage-in-the-afl-myth-fortress-or-measurable-edge/) — Recent analysis (2022–2026) confirms venue-specific biases persist; Kardinia Park, Adelaide Oval, and UTAS Stadium continue to show measurable edges not reducible to travel distance.

- [Home Ground Advantage — A Mess — AFL Lab](https://theafllab.wordpress.com/2018/06/28/home-ground-advantage-a-mess/) — Argues venue effects are complex and noisy; crowd, familiarity, and ground dimensions all contribute independently of whether a team "travelled."

### 12. Lineup Fallback is Noisy
When lineups are not yet announced, the model falls back to the previous week's 22 players. FootyTipJar explicitly models **lineup strength** as a named adjustment. Lineup differences (debutants, multiple omissions, returns from injury) can shift expected fantasy scores significantly.

*Weakness:* Pre-announcement predictions may systematically underperform post-announcement predictions, but the model does not express this uncertainty or flag that the input quality has degraded.

### 13. Margin Prediction Not Produced
FootyTipJar tracks margin prediction accuracy (MAE ≈ 23 points) and uses a dedicated margin regression as the primary model output, with win probability derived from it. FootyScience produces a win probability only — no margin estimate.

*Weakness:* Win probability alone gives no margin context. Two predictions of 65% may have very different expected margins. Without a margin model there is no natural way to derive match-specific uncertainty, no output for tipping competitions where margin matters, and no continuous outcome to cross-validate calibration against.

### 14. No Off-Season Staleness Adjustment
FootyTipJar carries domain ratings across the off-season — a team that finished 2025 strongly begins 2026 with that state encoded and recalibrates as 2026 results arrive. FootyScience's rolling windows span the off-season gap without any adjustment: a team's Round 1 2026 features are drawn from their last 20 games in 2025, which may be 5+ months old. The model treats that signal identically to fresh mid-season form — there is no additional uncertainty, no staleness decay, and no way to detect that preseason changes (new coach, list turnover, trade period) have invalidated the historical rolling average.

*Weakness:* Early-season predictions are built on signals that are 5+ months stale, but the model expresses the same confidence as mid-season predictions where the rolling window is current. FTJ's online domain ratings actively recalibrate from Round 1 onward; FootyScience's weights are frozen and its inputs are stale simultaneously.

### 15. Only 12 Active Features
The model currently uses 12 features (11 continuous net signals + 1 binary travel). Many potentially predictive signals are absent:
- **Injury/fitness status** (not available in raw data — a genuine data constraint)
- **Weather and conditions** (wind/rain substantially affects scoring and style)
- **Ladder position / season context** (finals implications, motivation)
- **Player quality concentration** (star players vs distributed squad — mean aggregation obscures this)

*Weakness:* Mean aggregation of player stats hides star player effects. A team with one elite player contributing 150 fantasy points and ten average players looks the same as a well-balanced team with the same mean.

**References (star player / squad composition):**

- Bailey, M. & Clarke, S.R. (2004) — Cited in Ryall & Bedford (2010) as achieving 66.7% AFL prediction accuracy by modelling at **player level**, adjusting for key players missing through injury or suspension. The player model outperformed team-level models, establishing individual availability as a meaningful signal.

- Ryall, R. & Bedford, A. (2010). *An optimized ratings-based model for forecasting Australian Rules football.* International Journal of Forecasting. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S016920701000004X) — Team-level Elo model that deliberately excludes player factors. Authors acknowledge the Bailey & Clarke player-level approach as a benchmark, implicitly validating the ceiling that team-only aggregation imposes.

- [Age, experience and team stability in the AFL — IDEAS/RePEC](https://ideas.repec.org/p/wrk/wrkesp/62.html) — Finds the proportion of veterans with 100+ games is the single most important compositional predictor of AFL win rates (2010–2021). Squad composition quality — not just recent form — drives outcomes, a signal mean fantasy aggregation cannot capture.

**References (weather):**

- [Environmental factors affecting AFL outcomes: the weather, part 2 — AFL Lab](https://theafllab.wordpress.com/2018/08/23/environmental-factors-affecting-afl-outcomes-the-weather-part-2/) — Dry game median 178 total points; damp 151.5; rainy 136. Differences statistically significant (p < 0.002). Goal accuracy, disposal efficiency, and inside-50 rates all shift materially in wet conditions — effects large enough to improve predictions if weather data were included.

---

## Summary of Weaknesses

| # | Weakness | Severity | Root Cause |
|---|---|---|---|
| 1 | Raw accuracy gap vs FTJ (75.6% vs 68.6%) | High | Feature set + linear model ceiling |
| 2 | No upset detection logic | Medium | Binary output only |
| 3 | Homoscedastic output — no match-specific uncertainty | High | Single probability output, no margin model |
| 4 | Frozen coefficients — no online learning | High | Batch training, not online |
| 5 | No domain decomposition | High | Single composite signal architecture |
| 6 | Non-linear adjustments absent | High | Missing features + linear model |
| 7 | Calibration overfit risk | Medium | Isotonic fitted on eval set, not holdout |
| 8 | No interaction terms / non-linearity | High | Logistic regression architecture |
| 9 | No rest days / fixture congestion | Medium | Missing feature |
| 10 | No venue-specific records | Low-Medium | Missing feature |
| 11 | Lineup fallback uncertainty unexpressed | Medium | Data availability constraint |
| 12 | No margin prediction | Medium | Model scope |
| 13 | No prior-season state carryover | Medium | Rolling window architecture |
| 14 | Mean aggregation hides star players | Medium | Aggregation method |

---

## Notes on FootyTipJar Comparison Limits

- FTJ performance figures are from **45 games only** (2026 to date) — a small, potentially lucky sample
- Both models share the same weakness in upset detection — FTJ acknowledges 27.3% accuracy on upsets; FootyScience has no mechanism to reason about this at all
- FTJ's calibration claim ("when the model says 70%, it wins 70%") is self-reported and not independently verified; their own moderate > high confidence pattern suggests it may not fully hold at extreme tiers

---

*Report prepared 2026-04-16. No code changes recommended.*
