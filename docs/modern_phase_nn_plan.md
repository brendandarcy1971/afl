# Modern Phase NN branch plan

## Goal

Create a new model branch for a modern-era Phase NN while preserving the current Phase NN as the base champion/challenger. The branch should answer one question clearly:

- Does a modern-era Phase NN, using the current feature set and a defined modern training window, materially outperform the current logistic model and the current Phase NN baseline?

This is a model governance decision first, not a feature experiment. The modern Phase NN challenger should be evaluated on the same holdout and robustness metrics before any promotion decision.

### Sequential logic

This branch is intentionally scoped in two gates:

Gate 1: test the modern-era model branch using the current feature schema and modern window filter only
Gate 2: only if Gate 1 is promising, consider feature expansion with the richer FootyWire variables and new phase families as a separate follow-up experiment

This avoids conflating model-window validation with feature-engineering expansion. The base Phase NN remains the reference model until the modern challenger proves itself.

See also: [phase_feature_exploration_plan.md](phase_feature_exploration_plan.md) for the Gate 2 feature and phase-expansion brainstorm.

---

## Model structure

### 1) Logistic baseline

The current logistic/model-v1 pipeline remains the baseline comparator.

Purpose:
- stable, interpretable benchmark
- good production sanity check
- strong reference for whether the Phase NN adds value beyond a simpler model

Expected evaluation role:
- benchmark for overall accuracy, top-k lift, and calibration
- used in the final comparison table as the low-variance reference

### 2) Existing Phase NN base model

This is the current production/benchmark Phase NN.

Purpose:
- champion reference model for the current architecture
- preserves historical training logic and feature composition
- provides a fixed baseline against which the modern challenger is judged

Key decision rule:
- the base Phase NN is kept as the champion until the modern model wins convincingly on robustness and calibration, not just on a single train/test accuracy number

### 3) Modern Phase NN challenger

This is the new model branch trained on the modern data window where the existing feature set is still reliable.

Scope:
- use the modern era only, defaulting to 2016+
- keep the existing feature schema as the first-pass challenger setup
- do not require new feature engineering in this branch unless the branch wins and a feature expansion is then justified
- treat pre-2016 rows as out-of-scope for this challenger

Purpose:
- test whether the modern-era training window itself creates a stronger and more robust model before any additional feature expansion is attempted
- determine whether a modern-era Phase NN deserves promotion to champion status on the existing feature set

Note:
- richer FootyWire variables are not part of the initial challenger build
- feature expansion should be treated as a second-stage experiment only if the modern-window model is promising

---

## Branch strategy

### Naming

- branch: `modern-phase-nn`
- model registry labels:
  - `logistic_baseline`
  - `phase_nn_base`
  - `phase_nn_modern`

### Governance rule

The model branch is not promoted automatically.

Promotion requires the challenger to beat the current Phase NN on the combined criteria below:

1. stronger or equal overall accuracy on the fixed holdout
2. stronger or equal top-10/top-30 robustness lift
3. better or equivalent calibration diagnostics
4. no meaningful degradation in stability or confidence calibration
5. clear evidence the gain is not an artifact of the window change alone

The current Phase NN stays in place as the champion/challenger reference until the challenger passes those checks.

---

## Data strategy

### Modern-era filter

The modern challenger should be trained only on modern seasons where the available feature set is stable enough to be learned consistently.

Default recommendation:
- use `year >= 2016`
- exclude pre-2016 rows from the modern Phase NN training set

Reasoning:
- this modern window is large enough to support a compact Phase NN
- the historical window mixes an older regime with a newer regime, which can distort the signal of phase features
- this keeps the first challenger clean and interpretable before expanding the feature set

### Coverage gate

Before training, compute and log:

- total rows by year
- coverage share for all required model features by year
- whether each phase feature is materially available in the modern training window
- any feature missingness that would make the training set materially inconsistent

Decision thresholds should be reported, for example:
- minimum 2016+ share for the target feature set
- minimum season coverage by year
- explicit missingness flag for each phase vector

### Feature handling policy

For the first-pass modern challenger:

- keep the existing feature schema and do not add new engineered features as part of this candidate model
- if a small number of values are missing, handle them consistently with the existing preprocessing pipeline
- do not silently mix historical structural zeros with modern-era feature values in the same training set

This branch is meant to answer whether the modern window alone is enough to improve the model before the more expensive feature expansion is considered.

### Coverage gate

Before training, compute and log:

- total rows by year
- rows with non-null advanced FW stats by year
- coverage share for `mg6`, `si6`, `to6`, `ed6`
- whether each phase feature is materially represented in the training window

Decision thresholds should be reported, for example:
- minimum 2016+ share for the feature set
- minimum season coverage by year
- explicit missingness flag for each phase vector

### Feature handling policy

For the modern model:

- use the FW-enriched features in their modern-era window
- keep zero-filling only as an explicit controlled fallback if required for short-run compatibility
- do not silently mix historical structural zeros with modern feature values in the same training set

This makes the model’s after-the-fact interpretation much cleaner and avoids the false impression that the feature is equally informative in every era.

---

## Training pipeline

### Model branch setup

Create a training pipeline that produces all three model artifacts in one comparison run:

1. `logistic_baseline`
2. `phase_nn_base`
3. `phase_nn_modern`

Each model should generate:
- artifact file(s)
- metrics JSON
- calibration output
- prediction file(s)
- summary report text

### Modern Phase NN branch recipe

The modern branch should follow the same architecture as the base model but with the following updates:

- modern-era subset filter (2016+)
- same phase decomposition structure, but trained on the modern window only
- no new engineered feature columns in this first-pass branch
- explicit comparison against the base Phase NN feature set to isolate performance change caused by the modern training window itself

This keeps the signal clean: was the improvement due to a better era slice, or due to new features? We do not mix those two questions in the same branch.

### Required training checks

Before concluding the challenger is valid, log:

- train/test row counts
- class balance in both train and test sets
- year coverage in train/test splits
- feature coverage by phase
- missingness rate by phase and by metric

This is crucial because apparent gains may be due to a cleaner, easier training regime rather than a better architecture.

---

## Comparison pipeline

### 1) Common evaluation set

All three models should be evaluated on the same holdout logic and same fixed random split:

- same train/test split policy for the common comparison window
- same epoch-level or time-based validation constraints if relevant
- same probability calibration mechanism across competitors where feasible

This prevents the comparison from being distorted by data leakage or split mismatch.

### 2) Metrics to report for each model

Each model should report:

- overall accuracy
- log loss
- Brier score
- calibration error (ECE/expected calibration error)
- top-10 accuracy
- top-30 accuracy
- top-10 lift vs naive baseline
- top-30 lift vs naive baseline
- overall lift vs naive baseline
- margin MAE/RMSE
- average predicted sigma
- calibration ratio

For this branch, the key decision is not whether a model wins on one headline metric; it is whether it remains robust in the confidence bands that matter most: top-10, top-30, and overall calibration.

### 3) Robustness focus

The report should prioritize robustness over a single headline accuracy number.

Primary robustness checks:

- top-10 performance under high-confidence predictions
- top-30 performance under moderate-confidence predictions
- calibration stability across probability bins
- train/test separation and generalization gap
- margin prediction quality under uncertainty

The key question is not only “is the model accurate?” but also:

- does it remain accurate where confidence is highest?
- does it remain well calibrated in the risk bands that matter?
- does it degrade less under the test distribution?

### 4) Calibration evaluation

Every model should evaluate both uncalibrated and calibrated outputs.

Recommended report sections:

- uncalibrated metrics
- isotonic-calibrated metrics
- calibration improvement vs uncalibrated baseline
- calibration by probability bins
- mean predicted probability vs mean actual win rate

For the final recommendation, calibration must be treated as a deciding factor, especially if the challenger improves accuracy only slightly but is materially worse calibrated.

---

## Short report generation pipeline

### Report name

- `phase_model_comparison_report_YYYYMMDD_HHMMSS.txt`
- or a summary markdown report in a comparable folder

### Report sections

The report should have the following structure:

1. Overview
   - data window used
   - model branches evaluated
   - the champion/challenger relationship

2. Dataset overview
   - total matches
   - year range
   - train/test split counts
   - class balance
   - advanced feature coverage by year

3. Model summary table
   - logistic baseline
   - existing Phase NN base
   - modern Phase NN challenger

4. Performance metrics table
   - overall accuracy
   - log loss
   - Brier
   - top-10 accuracy
   - top-30 accuracy
   - overall lift

5. Robustness check
   - top-10 lift vs baseline
   - top-30 lift vs baseline
   - confidence bucket calibration
   - accuracy by confidence decile

6. Calibration analysis
   - ECE/MCE comparison
   - isotonic improvement summary
   - probability bin diagnostics

7. Margin and uncertainty section
   - MAE/RMSE
   - sigma ratio
   - whether model uncertainty tracks actual variability well

8. Recommendation
   - identify recommended model
   - explain why it wins
   - state if the difference is meaningful or marginal   - explicitly say whether the result is due to the modern-era window alone or whether the conclusion is not yet valid because feature expansion has not been isolated

### 9. Feature-expansion gate
   - if the modern branch is promising, note what feature expansion should be tested next
   - if the modern branch is not promising, do not continue into new feature work yet
   - treat feature work as a separate, explicitly justified experiment
### Recommendation logic

Recommended model selection rule:

- If the modern model beats the base Phase NN on accuracy and substantially improves top-k and calibration, it becomes the challenger winner.
- If the modern model improves one metric but worsens calibration or robustness, it should not be promoted.
- The base model remains champion unless the challenger is clearly superior across the full evaluation stack.

This keeps the decision aligned with real-world deployment needs, not just headline accuracy.

---

## Evaluation standards for champion selection

The champion should be selected using this priority order:

1. robustness and confidence quality
2. calibration quality
3. top-k accuracy / lift
4. overall accuracy
5. training stability and reproducibility

This is intentionally ordered to avoid promoting a model that wins on paper but fails under real deployment conditions.

A simple decision rule:

- If `phase_nn_modern` beats `phase_nn_base` on top-10 lift and calibration, and has no material degradation elsewhere, it becomes the challenger winner.
- If it only improves raw overall accuracy but is weaker at top-k or calibration, it does not replace the base champion.

---

## Deliverables

The branch should produce the following artifacts:

- modern-era feature coverage report
- training summary JSON for the modern challenger
- comparison metrics JSON for all three models
- champion/challenger recommendation report
- final output file summarizing the chosen model

Expected output files:

- `reports/phase_model_comparison_report_*.txt`
- `reports/model_comparison_summary_*.json`
- `models/phase_nn_modern/` or equivalent branch artifact folder
- any champion metadata file used by the current pipeline

---

## Risk management

### Risk 1: the modern model wins only because of easier data

Mitigation:
- compare on same holdout logic and same evaluation framework
- log feature coverage and year distribution

### Risk 2: advanced stats are not yet complete enough

Mitigation:
- require modern-window coverage checks before training
- keep the old model as champion until the challenger is validated

### Risk 3: calibration degrades under the modern era

Mitigation:
- require calibration metrics as part of the final decision
- do not allow a model with poor calibration to win on raw accuracy alone

### Risk 4: abrupt model switch without governance

Mitigation:
- maintain the base model as champion/challenger reference
- require a documented recommendation and artifact bundle before promotion

---

## Recommendation for immediate next step

Proceed with the branch as follows:

1. keep the existing Phase NN as the current champion baseline
2. create the `modern-phase-nn` branch from the same codebase
3. train the modern challenger strictly on 2016+ using the current feature schema
4. run the three-model comparison pipeline
5. generate the short recommendation report
6. promote only if the modern challenger wins on robustness and calibration, not just accuracy
7. if the modern challenger wins, create a separate feature-expansion experiment; do not fold that work into the same branch unless it is explicitly justified

This preserves continuity while isolating the question that matters first: does the modern-era training window itself produce a stronger model before we pay the cost of new feature engineering?

---

## Final decision framing

The decision should be made on this principle:

- if the modern Phase NN is materially better on confidence, calibration, and robustness, it deserves promotion
- if it is only marginally better on headline accuracy, the current base Phase NN remains champion

That is the correct governance standard for a branch like this.
