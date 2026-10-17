# Phase Chance/Context Interaction Plan

## Goal
Add and evaluate a hard-coded 3-state interaction feature in the Phase NN pipeline, derived from chance and context phase scores.

## Feature Definition
Using thresholds computed on the training split only:

- chance_high = mean(chance_train_scores) + 0.5 * std(chance_train_scores)
- chance_low  = mean(chance_train_scores) - 0.5 * std(chance_train_scores)
- context_high = mean(context_train_scores) + 0.5 * std(context_train_scores)
- context_low  = mean(context_train_scores) - 0.5 * std(context_train_scores)

Define per-match interaction feature:

- +1 (H_combo) when chance_score > chance_high AND context_score > context_high
- -1 (A_combo) when chance_score < chance_low AND context_score < context_low
- 0 (neutral) otherwise

## Build Logic (Reusable)
1. Prepare dataset and split into train/test exactly as phase training pipeline does.
2. Load baseline phase checkpoint (`data/processed/v2/phase_model.pt`).
3. Compute phase scores for train and test using baseline model.
4. Compute thresholds from train scores only (no leakage).
5. Build interaction feature for train/test.
6. Append interaction as one additional input column.
7. Route the new feature through the `context` phase subnet in `phase_feature_indices`.
8. Train Phase NN and evaluate against baseline.
9. Save metadata (means/stds/thresholds and train/test counts for +1/-1/0) in metrics output.

## Evaluation
Primary:
- test log loss

Secondary:
- test accuracy
- top-confidence accuracy
- calibration quality

## Promotion Criteria
Keep the feature if:
- log loss improves on held-out test (and preferably under bootstrap CI), and
- no meaningful regression in high-confidence accuracy/calibration.

## Notes
- Thresholds must always be recalculated from the latest training split when data updates.
- This feature is a candidate and should remain optional via training flag until validated over multiple retrains.
