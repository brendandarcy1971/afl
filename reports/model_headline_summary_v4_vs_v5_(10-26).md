# AFL Model Headline Summary

Generated: 2026-10-05 03:25:24

## Primary Model Comparison (Phase NN v4 vs Phase NN v5)

Baseline (Phase NN v4) metrics: data/processed/v4/phase_model_metrics.json
Signal (Phase NN v5) metrics: data/processed/v5/phase_model_metrics.json

| Metric | Phase NN v4 (Baseline) | Phase NN v5 (Signals) | Delta (Phase NN v5-Phase NN v4) |
|---|---:|---:|---:|
| Train Accuracy | 70.05% | 69.92% | -0.13pp |
| Test Accuracy | 64.72% | 65.23% | +0.51pp |
| Train Log Loss | 0.5788 | 0.5733 | -0.0055 |
| Test Log Loss | 0.6166 | 0.6179 | +0.0012 |
| Top 10% Accuracy | 94.87% | 92.31% | -2.56pp |
| Top 30% Accuracy | 76.92% | 77.78% | +0.85pp |
| Margin MAE (pts) | 24.9500 | 24.8700 | -0.0800 |
| Margin RMSE (pts) | 32.3300 | 32.0200 | -0.3100 |
| Avg Pred Sigma (pts) | 33.9800 | 33.2100 | -0.7700 |


| Metric | Logistic v1 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|
| Train Accuracy | 65.16% | 70.05% | 69.92% |
| Test Accuracy | 63.45% | 64.72% | 65.23% |
| Train Log Loss | 0.6176 | 0.5788 | 0.5733 |
| Test Log Loss | 0.6487 | 0.6166 | 0.6179 |
| Top 10% Accuracy | 87.18% | 94.87% | 92.31% |
| Top 30% Accuracy | 77.78% | 76.92% | 77.78% |
| Calibration ECE (iso) | 0.0000 | 0.0000 | 0.0000 |
| Calibration Brier (iso) | 0.2075 | 0.1903 | 0.1862 |
| Calibration LogLoss (iso) | 0.5881 | 0.5574 | 0.5479 |
| Margin MAE (pts) | - | 24.95 | 24.87 |
| Margin RMSE (pts) | - | 32.33 | 32.02 |
| Avg Pred Sigma (pts) | - | 33.98 | 33.21 |

## Model Settings

| Parameter | Logistic v1 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|
| Test Size | 0.20 | 0.20 | 0.20 |
| Random State | 42 | 42 | 42 |
| Learning Rate | 0.01 | 0.000657 | 0.000657 |
| Main Capacity | batch=512, iter=5000 | hidden=32, layers=3, fusion=16 | hidden=32, layers=3, fusion=16 |
| Regularization | L1=0.01, L2 intercept=0.01 | dropout=0.211, wd=5.8e-05, bce=0.303 | dropout=0.211, wd=5.8e-05, bce=0.303 |

## Validation and Optimization

| Item | Logistic v1 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|
| CV Accuracy | 66.04% ± 3.25% | 64.41% ± 2.44% | - |
| CV Log Loss | 0.6114 ± 0.0207 | 0.6197 ± 0.0175 | - |
| Tuning Artifact | found | checkpoint config | checkpoint config |
| Best Tuned Config | L1=0.005, batch=64, top30=79.66% | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 |
| Used Config | lr=0.01, batch=64, iter=5000, l1=0.005, l2i=0.01, conf_pct=0.2 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 |

## Algorithm and Training

| Item | Logistic v1 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|
| Core Algorithm | L1-regularized logistic regression | 5-phase neural network + fusion head | 5-phase neural network + fusion head + routed feature-family inputs |
| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping |
| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) |
| Calibration | isotonic | isotonic | isotonic |

## Data and Feature Scope

| Item | Logistic v1 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|
| Match Filter | mid > 300 | mid > 300 | mid > 300 |
| Samples (total/train/test) | 1,970/1,576/394 | 1,970/1,576/394 | 1,970/1,576/394 |
| Feature Counts | raw=44 (cont=43, bin=1) | model=66 (cont=65, bin=1, phase spec=22) | model=67 (cont=66, bin=1, phase spec=23) |
| Interaction Signal | - | inactive | active (phase_cc_interaction_0p5sd) |
| Binning Strategy | quantile (5 quantile bins) for continuous features | nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning |
| Rolling Features | window=20, decay=0.9 | window=20, decay=0.9 | window=20, decay=0.9 |

## Feature Lists

Logistic v1 features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, away_team_travel

Phase NN v4 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel

Phase NN v5 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel, phase_cc_interaction_0p5sd

Phase group assignments (saved model artifacts):

| Phase | Phase NN v4 | Phase NN v5 |
|---|---|---|
| contest | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 |
| territory | net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency | net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency |
| chance | net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions | net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions |
| finish | net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays | net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays |
| context | net_team_won, net_inexperience, away_team_travel, net_advantage_count | net_team_won, net_inexperience, away_team_travel, net_advantage_count, phase_cc_interaction_0p5sd |

Notes:
- Accuracy metrics are percentage values.
- Calibration values are from isotonic-calibrated outputs when available.
- Phase margin metrics are point-based and not available for logistic v1.
- When fold-level Phase NN CV metrics are not persisted in v2 metrics JSON, CV rows use a bootstrap estimate from the saved holdout split.
- When no Phase NN tuning artifact exists, the report shows the current checkpoint hyperparameter settings as best available config.

## Glossary

| Term | Definition |
|---|---|
| Avg Pred Sigma (pts) | Average predicted one-sigma uncertainty (standard deviation) of margin forecasts, in points (pts). |
| BCE | Binary cross-entropy loss, unitless on log scale. |
| Best Tuned Config | Best hyperparameter combination identified by optimization artifact. |
| Binning Strategy | How continuous variables were discretized or transformed before modeling. |
| bootstrap | Resampling with replacement; dispersion is reported in the same unit as the metric (e.g., % for accuracy, unitless for log loss). |
| Brier | Mean squared probability error on [0,1], unitless. |
| Calibration | Post-training probability calibration method. |
| Calibration Brier (iso) | Brier score after isotonic calibration; unitless mean squared probability error on [0,1]. |
| Calibration ECE (iso) | Expected Calibration Error after isotonic calibration; unitless probability-gap metric on [0,1] (often interpreted as percentage points when multiplied by 100). |
| Calibration LogLoss (iso) | Log loss on isotonic-calibrated probabilities; unitless on log scale. |
| conf_pct | Confidence fraction (0-1) of samples used for top-confidence gradient updates. |
| Core Algorithm | Primary model family used by each pipeline. |
| CV | Cross-validation; repeated re-splitting/resampling to estimate out-of-sample stability (metrics usually shown as % for accuracy, unitless for log loss). |
| CV Accuracy | Cross-validation-style or bootstrap holdout accuracy summary, reported in percent (%) with dispersion. |
| CV Log Loss | Cross-validation-style or bootstrap holdout log-loss summary, unitless on log scale with dispersion. |
| drop | Dropout rate as a unitless fraction on [0,1]. |
| ECE | Expected Calibration Error, unitless probability-gap on [0,1] (or percentage points when ×100). |
| Feature Counts | Count of modeled features and their composition. |
| fusion | Fusion layer width (count of units). |
| hidden | Hidden units per phase sub-network (count of units). |
| isotonic | Monotonic probability calibration mapping; inputs/outputs are probabilities on [0,1]. |
| L1 | Absolute-value penalty on coefficients; penalty strength is a unitless scalar. |
| L2 | Squared-weight penalty; penalty strength is a unitless scalar. |
| L2 intercept (l2i) | L2 penalty applied to intercept term; unitless regularization strength. |
| layers | Stacked hidden layers per phase sub-network (count of layers). |
| Learning Rate | Optimizer step size per update (unitless scalar). |
| Logistic v1 features | Input feature list used by the logistic baseline model. |
| LogLoss | Logarithmic loss (cross-entropy), unitless. |
| lr | Learning rate; unitless step-size scalar. |
| MAE | Mean Absolute Error, in the same unit as the target variable (points for margin metrics). |
| Main Capacity | Core model capacity controls (logistic batch/iterations; phase hidden width/depth/fusion size). |
| Margin MAE (pts) | Mean absolute error for predicted winning margin, in scoreboard points (pts). |
| Margin RMSE (pts) | Root mean squared error for predicted winning margin, in scoreboard points (pts). |
| Match Filter | Row-level eligibility filter applied before model training/evaluation. |
| mid > 300 | Match identifier threshold filter; unit is raw match-id count/index. |
| NLL | Negative log-likelihood, unitless on log scale. |
| Optimization Method | Training update algorithm and regime used to fit model parameters. |
| Phase NN v2 model features | Input feature list consumed by the Phase NN checkpoint. |
| quantile bins | Equal-frequency binning; bin edges are feature-value cut points, output bin IDs are categorical/ordinal. |
| Random State | Integer seed value (unitless count) used for reproducible pseudo-random operations. |
| Regularization | Mechanisms used to reduce overfitting (L1/L2 or dropout/weight decay/loss weighting). |
| RMSE | Root Mean Squared Error, in the same unit as the target variable (points for margin metrics). |
| Rolling Features | Window length in games and decay factor (unitless multiplier) for recency-weighted features. |
| Samples (total/train/test) | Number of match rows (count units) used overall, then split into training and test subsets. |
| sigma | Predicted standard deviation (uncertainty), in points for margin outputs. |
| Test Accuracy | Share of correctly predicted outcomes on the held-out test split, reported in percent (%). |
| Test Log Loss | Average probabilistic cross-entropy error on the test split, unitless on log scale. |
| Test Size | Fraction of rows reserved for held-out testing (unitless ratio; e.g., 0.20 = 20%). |
| Top 10% Accuracy | Accuracy on the 10% most confident predictions only, reported in percent (%). |
| Top 30% Accuracy | Accuracy on the 30% most confident predictions only, reported in percent (%). |
| Train Accuracy | Share of correctly predicted outcomes on the training split, reported in percent (%). |
| Train Log Loss | Average probabilistic cross-entropy error on the training split, unitless on log scale. |
| Training Objective | Loss function minimized during training. |
| Tuning Artifact | Where optimization results were sourced from (saved sweep file or checkpoint fallback). |
| Used Config | Hyperparameter configuration actually used for the current trained checkpoint. |
| wd | Weight decay coefficient; unitless regularization scalar. |
| z_home_* / z_away_* | Z-score normalized home/away feature variants. |

