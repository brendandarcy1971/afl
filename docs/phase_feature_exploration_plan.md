pleemnting this 

# Phase Feature Exploration Plan

## Goal

This document is the explicit Gate 2 companion to [modern_phase_nn_plan.md](modern_phase_nn_plan.md).

Gate 1 is the modern-era Phase NN on the existing feature set.
Gate 2 is the feature and phase-expansion experiment: explore whether adding richer features and new phase families can materially improve the modern challenger.

This plan is intentionally a brainstorming and evaluation plan, not a commitment to build all of these features immediately.

---

## Gate 2 Scope

This plan only runs after Gate 1 has been evaluated and found promising.

If the modern-era base model on the current feature set does not clear the benchmark, this exploration should not be activated.

The purpose of Gate 2 is to answer one question:

- after the modern model is established, are there credible additional phase families or feature blocks that improve the model enough to justify added complexity?

---

## Gate 2 Decision Rule

1. Keep the current Phase NN as the baseline champion/challenger.
2. Test any new feature family against the same modern-era window used in the current branch.
3. Only keep a feature if it improves generalization, calibration, or stability without harming the base model materially.
4. New phase families should be introduced only if they are interpretable and materially different from existing phases.

---

## Core Decision Rule

1. Keep the current Phase NN as the baseline champion/challenger.
2. Test any new feature family against the same modern-era window used in the current branch.
3. Only keep a feature if it improves generalization, calibration, or stability without harming the base model materially.
4. New phase families should be introduced only if they are interpretable and materially different from existing phases.

---

## Why We Need a Separate Exploration Plan

The current model already has a strong foundation built on contest, territory, chance creation, finish, and context.

The question is not whether we can add more features in general. The question is whether the marginal value of a new phase is real enough to justify the cost and complexity.

The exploration should be bounded by a simple standard:

- does it improve the model where it matters?
- does it add signal beyond what the current features already capture?
- is it robust in the modern era, not just fit to historical noise?

---

## Candidate Feature Families

### 1) Pressure / Defensive Control Features

These look like the most promising new phase family.

Candidate variables:

- pressure acts
- tackles in defensive 50
- forced turnovers
- smothers
- tackles at half-back / behind the ball
- defensive pressure index
- opposition disposal disruption rate

Why these matter:

- they capture whether a player is affecting play without necessarily creating possessions
- they are conceptually distinct from contested possession or clearance work
- they likely help explain players who consistently shape games behind the ball

Potential phase label:

- pressure

Potential risk:

- many of these metrics are noisy or under-reported in historical AFL Tables data
- they may be weakly observed unless sourced from FootyWire or equivalent enriched data

Evaluation rule:

- test only in the modern-era sample where the feature exists reliably
- compare against current phase model with and without pressure features
- reject if it mostly adds overfitting with no out-of-sample lift

---

### 2) Exit-Path / Transition Features

Candidate variables:

- rebound 50s
- effective rebound 50s
- handball receives under pressure
- turnover chain starters
- transition score involvement
- kick-in efficiency

Why these matter:

- they describe the movement from stoppage to attack
- they complement territory and chance features

Potential phase label:

- transition

Potential risk:

- these are often partially captured by existing disposal and territory signals
- they may not be distinct enough to warrant a new phase if they are highly collinear with current features

---

### 3) Ball Security / Decision Quality Features

Candidate variables:

- disposal efficiency
- kicks to advantage
- turnovers forced by the player
- clangers vs effective disposals
- decision quality score
- safe-handball rate

Why these matter:

- the current model may already implicitly pick up skill through disposal volume
- this family adds a quality of execution lens rather than just quantity

Potential phase label:

- decision quality

Potential risk:

- often redundant with disposal efficiency and efficiency metrics already in current feature sets
- may require high-quality source data to avoid unstable estimates

---

### 4) Attack-Shape / Progressive Play Features

Candidate variables:

- forward-half entries
- chain possessions
- progressive carries
- deep kicks
- inside-50 entries leading to score
- score-launching plays

Why these matter:

- phase models may need more than “chance creation” and “finish” to represent attacking structure
- this looks like a phase extension rather than a brand-new base family

Potential phase label:

- progression

Potential risk:

- likely overlaps with current territory and chance features
- may not be worth splitting unless it materially changes predictive structure

---

### 5) Match Context / Role Adaptation Features

Candidate variables:

- role-specific usage rate
- position-adjusted production
- team pressure load
- workload-adjusted output
- game-state context features

Why these matter:

- some players are more valuable in certain match situations than others
- this could improve phase interactions without expanding the raw feature count too much

Potential phase label:

- context

Potential risk:

- difficult to quantify without heavy feature engineering
- may confound signal and team context if not carefully normalized

---

## Candidate New Phase Taxonomy

The current phase family is roughly:

- contest
- territory
- chance
- finish
- context

Potential expansions:

- pressure
- transition
- progression
- decision quality

The rule is that a new phase should:

- represent a distinct skill dimension
- be measurable consistently in the target data window
- not duplicate an existing feature axis too strongly
- improve performance in the modern sample rather than only in historical interpolation

---

## Recommended Exploration Sequence

### Stage 1: Feature Screening

Before building a full model, run a fast screening pass on the candidate variables.

Check:

- availability by year
- missingness rates
- variance and skew
- correlation with existing phase features
- stability across modern seasons

Prioritize features that are:

- available in 2016+ where possible
- not heavily missing
- clinically different from existing features

---

### Stage 2: Single-Phase Add-On Tests

Add one candidate phase family at a time to the existing model.

For each candidate family:

- train on the same modern-era window
- evaluate on the same holdout or rolling validation setup
- compare against the baseline
- inspect calibration, PR-AUC, log loss, and Brier-style metrics

Only if a family shows material improvement should it move forward.

---

### Stage 3: Composite Phase Build

If pressure or transition emerges as promising, test a small composite variant:

- baseline existing phases
- plus one new phase family
- then plus a second family only if the first one is clearly beneficial

This avoids feature sprawl and keeps the challenger model interpretable.

---

### Stage 4: Hard Decision Gate

A feature family is retained only if it satisfies all of the following:

- improves out-of-sample performance in the modern sample
- does not materially worsen calibration or stability
- adds value beyond current features rather than just duplicating them
- remains interpretable enough to explain in reporting

If it fails any of these, it is discarded or deferred.

---

## Candidate Priority Order

1. pressure
2. transition
3. progression
4. decision quality
5. context-role features

This ordering reflects the likely value of pressure as the most obvious new dimension, while keeping other ideas in a disciplined experimental queue.

---

## Practical Recommendation

Do not broaden the model architecture before the base modern-era test is clean.

The recommended path is:

1. establish the clean modern-era benchmark
2. run feature screening on pressure and transition
3. keep the feature set minimal and interpretable
4. treat any new phase as a model challenger, not an automatic upgrade

---

## Final Guiding Principle

A new phase is worth adding only when it tells us something the current phases cannot already explain well enough.

If the answer is “it looks interesting but mostly overlaps,” then the correct result is to keep the current model and move on.
