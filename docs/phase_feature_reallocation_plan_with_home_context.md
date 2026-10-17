# Phase Feature Reallocation Plan with Explicit Home Context

## Status check

The home-team context idea is already partially in place in the codebase:

- `home_team_dummy` is defined in the binary feature schema in [afl/config/columns.py](../config/columns.py).
- `FeaturePreparator.prepare_features()` creates `home_team_dummy = 1` when absent and ensures `away_team_travel` exists, in [afl/src/utils/feature_preparation.py](../src/utils/feature_preparation.py).

So the feature has already been added at the preprocessing/schema level.

What is still missing is the explicit phase-routing decision: the model phase maps in [afl/config/columns.py](../config/columns.py) still place `home_team_dummy` as a general binary feature rather than as an explicit, named context signal in the routed `context` phase bucket.

---

## Updated test grouping

The conceptual grouping should be:

### 1) contest
This is about clean possession and stoppage control.

Core features:
- `net_disposal6`
- `net_ed6`
- `net_cp6`
- `net_cl6`
- `net_kickin_efficiency` (restart quality enters here)

Interpretation:
- control of the ball in transition and stoppages
- efficient use and territory retention before the next phase

### 2) momentum
This is the cumulative/form signal: match trend, streak, recent edge, and current momentum.

Core features:
- `net_team_won`
- `net_team_margin`
- `net_team_more_shots`
- `net_team_shot_margin`
- `net_advantage_count`
- `home_team_dummy`
- `away_team_travel`

Interpretation:
- who has been winning lately
- who is on the better recent scoring trend
- which side has the current edge in the match-state stack
- explicit home-slot signal captured alongside travel burden

### 3) finish
This is conversion and score creation.

Core features:
- `net_si6`
- `net_transition_score_involvement`
- `net_score_launch_plays`
- `net_team_shot_margin` (if retained as a scoring trend signal, but it is conceptually better kept in momentum)

Interpretation:
- how often the team creates inside scoring actions
- whether those chances are turned into high-value launches and score involvement

### 4) territory
This is field-position and progression control.

Core features:
- `net_mg6`
- `net_i50_6`
- `net_r50_6`
- `net_chain_possessions`
- `net_progressive_carries`
- `net_effective_rebound_50s`

Interpretation:
- the team is moving the ball forward and establishing territory edge
- chain progression and rebound exits are part of the territorial game-state

### 5) player quality
This is baseline team strength and quality-of-output, not just match state.

Core features:
- `net_fantasy6`
- `net_inexperience`
- `net_disposal6`
- `net_ed6` (if you want baseline quality in the player-quality bucket instead of contest)

Interpretation:
- quality of overall team output and player mix
- maturity and lineup strength
- not just form, but structural team-level talent

### 6) pressure
This is the defensive stress bucket; it should be explicit and not buried inside contest.

Core features:
- `net_tackles_d50`
- `net_forced_turnovers`
- `net_smothers`
- `net_clangers_effective_disp_ratio`
- `net_def_pressure_index`
- `net_pressure_index`
- `net_to6` (as a negative pressure signal when treated as conceded turnover pressure)

Interpretation:
- how much pressure the team is applying in the defensive half
- how often it is forcing errors and defending without allowing easy possession

### 7) interaction
This should remain a dedicated bucket, not mixed inside context.

Core features:
- `phase_cc_interaction_0p5sd`

Interpretation:
- explicit chance/context interaction signal
- used to capture non-linear interaction effects between momentum and scoring state

---

## Recommended routing for the test

For the next test run, the cleanest conceptual mapping is:

- contest = `net_disposal6`, `net_ed6`, `net_cp6`, `net_cl6`, `net_kickin_efficiency`
- momentum = `net_team_won`, `net_team_margin`, `net_team_more_shots`, `net_team_shot_margin`, `net_advantage_count`, `home_team_dummy`, `away_team_travel`
- finish = `net_si6`, `net_transition_score_involvement`, `net_score_launch_plays`
- territory = `net_mg6`, `net_i50_6`, `net_r50_6`, `net_chain_possessions`, `net_progressive_carries`, `net_effective_rebound_50s`
- player_quality = `net_fantasy6`, `net_inexperience`
- pressure = `net_tackles_d50`, `net_forced_turnovers`, `net_smothers`, `net_clangers_effective_disp_ratio`, `net_def_pressure_index`, `net_pressure_index`
- interaction = `phase_cc_interaction_0p5sd`

This keeps the five-phase architecture compatible while making the feature story much more legible.

---

## Why the home-team dummy matters

The explicit home-team signal is useful because it removes a common ambiguity in these models:

- `home_team_won` and `net_team_won` already encode recent form and team trend
- `away_team_travel` captures venue/load burden
- but there is still a direct home-slot baseline that should not be hidden inside the model’s learned bias alone

In other words:

- `away_team_travel` = away-side disadvantage / travel load
- `home_team_dummy` = home-side baseline advantage / venue occupancy effect

This is a cleaner interpretation than pretending the home field effect is fully absorbed into the intercept or implicit context weights.

---

## Final recommendation

1. Keep the home-team dummy in the global binary schema.
2. Explicitly route it to the context/momentum bucket in the next test profile.
3. Treat pressure as its own routed group rather than a subcomponent of contest.
4. Keep interaction separate as a dedicated feature.
5. Evaluate if the added home dummy improves calibration and interpretability without hurting test accuracy.

This gives a much clearer story for the model: contest, territory, pressure, finish, momentum, and explicit home-context signal.
