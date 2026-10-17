Generated Timestamp: 2026-10-06 21:04:11

PHASE NN MODEL REPORT
================================================================================
Version: Phase NN v13
Metrics Source: data/processed/v13/phase_model_metrics.json
Checkpoint Profile: v13_hybrid
Checkpoint phase set: contest, territory, chance, finish, pressure_transition, team_strength_context
Generated: 2026-10-06 21:04:11

📊 DATASET OVERVIEW & COVERAGE
============================================================
| Section                     | Value                  |
| --------------------------- | ---------------------- |
| Full dataset: total matches | 1,970 [100.0% of rows] |
| Year range                  | 2017-2026              |
| Training set                | 1,576 [80.0% of rows]  |
| Test set                    | 394 [20.0% of rows]    |
| Test home wins              | 223 [56.6% of rows]    |
| Test away wins              | 171 [43.4% of rows]    |

🏗️ MODEL ARCHITECTURE
============================================================
| Metric                  | Value                                                                          |
| ----------------------- | ------------------------------------------------------------------------------ |
| Model type              | Phase Neural Network                                                           |
| Architecture            | 6-phase sub-networks + margin/sigma heads                                      |
| Phase names             | contest, territory, chance, finish, pressure_transition, team_strength_context |
| Hidden dim per phase    | 32                                                                             |
| Hidden layers per phase | 3                                                                              |
| Fusion head dim         | 16                                                                             |
| Dropout                 | 0.211                                                                          |
| Max epochs              | 500                                                                            |
| Learning rate           | 0.000657                                                                       |
| Weight decay            | 5.8e-05                                                                        |
| BCE lambda              | 0.303                                                                          |
| Early stopping          | 20 epochs patience                                                             |
| Rolling window          | 20 games                                                                       |
| Exponential decay       | True (factor=0.9)                                                              |
| Total input features    | 67                                                                             |
| Margin normalisation    | mean=6.04, std=39.21                                                           |
| Interaction features    | none                                                                           |
| Source of truth         | saved checkpoint metadata                                                      |

Phase Sub-networks:
| Phase                 | Feature count | Features                                                                                                                                                            |
| --------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| contest               | 6             | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6, net_kickin_efficiency                                                                                            |
| territory             | 6             | net_mg6, net_i50_6, net_r50_6, net_chain_possessions, net_progressive_carries, net_effective_rebound_50s                                                            |
| chance                | 1             | net_transition_score_involvement                                                                                                                                    |
| finish                | 3             | net_si6, net_team_more_shots, net_score_launch_plays                                                                                                                |
| pressure_transition   | 7             | net_tackles_d50, net_forced_turnovers, net_smothers, net_clangers_effective_disp_ratio, net_def_pressure_index, net_pressure_index, net_transition_index            |
| team_strength_context | 9             | net_inexperience, net_context_role_index, net_fantasy6, net_team_shot_margin, net_team_margin, net_team_won, net_advantage_count, home_team_dummy, away_team_travel |

🎯 PERFORMANCE METRICS
============================================================
Performance table: train split and test split are shown separately below.
| Split | Accuracy | Log loss | Top 10% acc | Top 30% acc |
| ----- | -------- | -------- | ----------- | ----------- |
| Train | 0.6948   | 0.5732   | 94.87%      | 79.49%      |
| Test  | 0.6396   | 0.6224   | 94.87%      | 79.49%      |

Model Generalization:
  Train-Test Accuracy Gap: +0.0552  ⚠️  Check for overfitting

Margin Prediction (by split):
| Split | MAE      | MedAE    | RMSE     |
| ----- | -------- | -------- | -------- |
| Train | 25.5 pts | 21.2 pts | 32.5 pts |
| Test  | 24.9 pts | 18.9 pts | 32.3 pts |
  Avg predicted sigma (test): 33.0 pts
  Sigma/RMSE ratio (test):  1.02  ✅ Well-matched

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
============================================================
  Always Home Wins    : 56.6%
  Majority Class      : 56.6%
  Random Prediction   : 50.0%
  Always Away Wins    : 43.4%

Lift over always-home baseline:
  Top 10% lift: +38.3 percentage points
  Top 30% lift: +22.9 percentage points

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set.
| Top % | Predicted confidence | Actual accuracy (marginal) | Lift  | Volume               |
| ----- | -------------------- | -------------------------- | ----- | -------------------- |
| 10%   | 93.3%                | 92.3% (92.3% marginal)     | 1.63x | 39 [9.9% of rows]    |
| 20%   | 89.7%                | 84.6% (76.9% marginal)     | 1.49x | 78 [19.8% of rows]   |
| 30%   | 87.6%                | 79.7% (70.0% marginal)     | 1.41x | 118 [29.9% of rows]  |
| 40%   | 84.9%                | 77.7% (71.8% marginal)     | 1.37x | 157 [39.8% of rows]  |
| 50%   | 82.2%                | 74.6% (62.5% marginal)     | 1.32x | 197 [50.0% of rows]  |
| 60%   | 79.6%                | 73.3% (66.7% marginal)     | 1.30x | 236 [59.9% of rows]  |
| 70%   | 77.0%                | 70.2% (51.3% marginal)     | 1.24x | 275 [69.8% of rows]  |
| 80%   | 74.7%                | 68.9% (60.0% marginal)     | 1.22x | 315 [79.9% of rows]  |
| 90%   | 72.8%                | 67.8% (59.0% marginal)     | 1.20x | 354 [89.8% of rows]  |
| Final | 70.7%                | 66.0% (50.0% marginal)     | 1.17x | 394 [100.0% of rows] |
Baseline (home wins): 56.6%
Overall model accuracy: 64.0%
Lift = actual accuracy / naive home-win baseline

📈 CALIBRATION ANALYSIS
============================================================
Calibration by Probability Bins (after isotonic calibration):
| Bin range | Predicted | Actual | Count              | Calibration |
| --------- | --------- | ------ | ------------------ | ----------- |
| 0.0-0.1   | 0.000     | 0.333  | 3 [0.8% of rows]   | 0.000       |
| 0.1-0.2   | 0.154     | 0.268  | 41 [10.4% of rows] | 1.741       |
| 0.2-0.3   | 0.276     | 0.364  | 44 [11.2% of rows] | 1.319       |
| 0.3-0.4   | 0.365     | 0.400  | 20 [5.1% of rows]  | 1.096       |
| 0.4-0.5   | 0.410     | 0.486  | 37 [9.4% of rows]  | 1.186       |
| 0.5-0.6   | 0.557     | 0.556  | 99 [25.1% of rows] | 0.997       |
| 0.6-0.7   | 0.635     | 0.643  | 28 [7.1% of rows]  | 1.013       |
| 0.7-0.8   | 0.727     | 0.714  | 35 [8.9% of rows]  | 0.983       |
| 0.8-0.9   | 0.841     | 0.731  | 52 [13.2% of rows] | 0.868       |
| 0.9-1.0   | 0.928     | 0.943  | 35 [8.9% of rows]  | 1.016       |

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5470
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0347

────────────────────────────────────────────────────────────
CALIBRATION METHOD COMPARISON
────────────────────────────────────────────────────────────
| Method       | ECE    | MCE    | Brier  | Log loss |
| ------------ | ------ | ------ | ------ | -------- |
| Uncalibrated | 0.0719 | 0.1504 | 0.1951 | 0.5732   |
| Isotonic     | 0.0000 | 0.0000 | 0.1848 | 0.5440   |

Calibration Improvements (vs Uncalibrated):
  Isotonic: +100.0% reduction in ECE ✅

TRAINING CONVERGENCE
============================================================
  No training loss history was saved for this model.
  This is common when reusing a checkpoint without the training metadata.

📊 FEATURE ANALYSIS
============================================================
Raw Input Features:     67
  Continuous Features:  43
  Binary Features:      2

Model Features (After Transformation):
  Total Model Features: 67
  Continuous Features:  43
  Binary Features:      2
  Bias Term:            0

Raw Feature Categories:
  player_stats: 11 features
    - net_fantasy6
    - net_disposal6
    - net_inexperience
    - net_mg6
    - net_si6
    - net_to6
    - net_ed6
    - net_cp6
    - ... and 3 more
  team_metrics: 17 features
    - net_team_won
    - net_team_margin
    - net_team_more_shots
    - net_team_shot_margin
    - net_advantage_count
    - net_kicks_to_advantage
    - net_team_pressure_load
    - z_home_team_won
    - ... and 9 more
  match_context: 1 features
    - away_team_travel

🏆 TOP FEATURES BY IMPORTANCE
============================================================
| Feature                          | Abs grad | Phase                 |
| -------------------------------- | -------- | --------------------- |
| away_team_travel                 | 0.0489   | team_strength_context |
| net_inexperience                 | 0.0439   | team_strength_context |
| net_score_launch_plays           | 0.0387   | finish                |
| net_team_shot_margin             | 0.0380   | team_strength_context |
| net_transition_score_involvement | 0.0378   | chance                |
| net_si6                          | 0.0295   | finish                |
| net_fantasy6                     | 0.0274   | team_strength_context |
| net_team_won                     | 0.0228   | team_strength_context |
| net_advantage_count              | 0.0215   | team_strength_context |
| net_context_role_index           | 0.0197   | team_strength_context |
| net_team_more_shots              | 0.0183   | finish                |
| net_team_margin                  | 0.0180   | team_strength_context |
| net_disposal6                    | 0.0171   | contest               |
| net_ed6                          | 0.0160   | contest               |
| net_tackles_d50                  | 0.0140   | pressure_transition   |

PHASE FEATURE BREAKDOWN
============================================================
| Phase                 | Feature count | Columns                                                                                                                                                             |
| --------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| contest               | 6             | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6, net_kickin_efficiency                                                                                            |
| territory             | 6             | net_mg6, net_i50_6, net_r50_6, net_chain_possessions, net_progressive_carries, net_effective_rebound_50s                                                            |
| chance                | 1             | net_transition_score_involvement                                                                                                                                    |
| finish                | 3             | net_si6, net_team_more_shots, net_score_launch_plays                                                                                                                |
| pressure_transition   | 7             | net_tackles_d50, net_forced_turnovers, net_smothers, net_clangers_effective_disp_ratio, net_def_pressure_index, net_pressure_index, net_transition_index            |
| team_strength_context | 9             | net_inexperience, net_context_role_index, net_fantasy6, net_team_shot_margin, net_team_margin, net_team_won, net_advantage_count, home_team_dummy, away_team_travel |
| TOTAL                 | 32            | of 67 total input features                                                                                                                                          |

PHASE SCORE ANALYSIS (Test Set)
============================================================
Mean absolute phase score by phase (higher = more decisive predictions):
| Phase     | Mean abs score | Std   | Home adv% | Bar                               |
| --------- | -------------- | ----- | --------- | --------------------------------- |
| contest   | 0.600          | 0.470 | 10.4%     | ██████████████████████████████    |
| territory | 0.274          | 0.194 | 95.2%     | ██████████████                    |
| chance    | 0.459          | 0.522 | 29.9%     | ███████████████████████           |
| finish    | 0.653          | 0.863 | 46.7%     | █████████████████████████████████ |
| context   | 0.000          | 0.000 | 0.0%      |                                   |

MARGIN PREDICTION ANALYSIS (Test Set)
============================================================
Forecast Margin Uncertainty vs Realized Margin Error (test set):
Note: this table checks the model's margin-calibration logic. It compares the predicted margin spread (sigma) against the realized absolute error in the margin forecast.
| Sigma decile       | Mean predicted sigma | Realized MAE | Realized MedAE | N                 |
| ------------------ | -------------------- | ------------ | -------------- | ----------------- |
| 1 (lowest sigma)   | 29.5 pts             | 25.9         | 24.1           | 39 [9.9% of rows] |
| 2 (low sigma)      | 30.6 pts             | 20.1         | 14.0           | 39 [9.9% of rows] |
| 3 (mid sigma)      | 31.2 pts             | 23.5         | 12.9           | 39 [9.9% of rows] |
| 4 (mid sigma)      | 31.9 pts             | 27.6         | 25.5           | 39 [9.9% of rows] |
| 5 (mid sigma)      | 32.4 pts             | 30.3         | 24.4           | 39 [9.9% of rows] |
| 6 (mid sigma)      | 32.9 pts             | 25.4         | 21.0           | 39 [9.9% of rows] |
| 7 (mid sigma)      | 33.4 pts             | 23.3         | 17.8           | 39 [9.9% of rows] |
| 8 (mid sigma)      | 34.0 pts             | 21.3         | 14.8           | 39 [9.9% of rows] |
| 9 (high sigma)     | 35.2 pts             | 23.9         | 18.8           | 39 [9.9% of rows] |
| 10 (highest sigma) | 37.7 pts             | 28.2         | 19.9           | 39 [9.9% of rows] |

Overall margin stats (test set):
  MAE:              24.9 pts
  MedAE:            18.9 pts
  RMSE:             32.3 pts
  Avg sigma:        33.0 pts  (model's own uncertainty estimate)
  Actual std:       36.8 pts
  Mean actual:      +6.1 pts  (home advantage)

📊 CROSS-VALIDATION RESULTS
============================================================
Saved fold-level CV metrics were not found for this checkpoint.
Using holdout bootstrap (200 resamples) to provide a stability summary for the TEST split:
| Metric                  | Mean   | Std    | 90% interval     |
| ----------------------- | ------ | ------ | ---------------- |
| Accuracy (test)         | 0.6570 | 0.0236 | [0.6217, 0.6956] |
| Top 30% accuracy (test) | 0.7832 | 0.0367 | [0.7203, 0.8413] |
| Log loss (test)         | 0.7256 | 0.0792 | [0.6130, 0.8652] |

📅 TEST SET ACCURACY BY YEAR
============================================================
| Year  | Accuracy | Top 30% acc | Log loss | Matches |
| ----- | -------- | ----------- | -------- | ------- |
| 2017  | 0.6296   | 0.8750      | 0.6316   | 27      |
| 2018  | 0.6596   | 1.0000      | 0.5691   | 47      |
| 2019  | 0.6944   | 0.9091      | 0.5794   | 36      |
| 2020  | 0.7037   | 0.6250      | 0.6294   | 27      |
| 2021  | 0.4706   | 0.5000      | 0.7712   | 34      |
| 2022  | 0.6809   | 1.0000      | 0.5403   | 47      |
| 2023  | 0.6600   | 0.7333      | 0.6468   | 50      |
| 2024  | 0.5750   | 0.7500      | 0.6659   | 40      |
| 2025  | 0.6222   | 0.8571      | 0.5953   | 45      |
| 2026  | 0.6829   | 0.6923      | 0.6393   | 41      |
| Total | 0.6396   | 0.8136      | 0.6224   | 394     |

🏟️ TEST SET ACCURACY BY ROUND BUCKET
============================================================
| Bucket                        | Accuracy | Top 30% acc | Log loss | Matches |
| ----------------------------- | -------- | ----------- | -------- | ------- |
| Rounds 0-10                   | 0.6174   | 0.7111      | 0.6528   | 149     |
| Rounds 11+ (excluding finals) | 0.6771   | 0.8507      | 0.5911   | 223     |
| Finals                        | 0.4091   | 0.4286      | 0.7345   | 22      |
| Total                         | 0.6396   | 0.8136      | 0.6224   | 394     |

⚡ BENCHMARK SUMMARY
============================================================
Benchmark table: all metrics below are on the TEST split unless stated otherwise.
| Model              | Test accuracy | Top 30% acc |
| ------------------ | ------------- | ----------- |
| Phase NN (test)    | 63.96%        | 79.49%      |
| Logistic v1 (test) | 63.45%        | 77.78%      |
| Always Home (test) | 56.60%        | -           |
| Random (test)      | 50.00%        | -           |
| Always Away (test) | 43.40%        | -           |

Phase NN vs Logistic (test acc): +0.51 percentage points
Phase NN vs Always-Home baseline: +7.36 percentage points

🔧 HYPERPARAMETER TUNING RESULTS
============================================================
Current checkpoint hyperparameters and latest saved sweep summary:
  hidden_dim=32, n_layers=3, fusion_dim=16, dropout=0.211
  lr=0.000657, weight_decay=5.8e-05, bce_lambda=0.303
No Phase NN tuning sweep was found for this checkpoint.
Run 'python3 pipelines/tune_phase_nn.py' to generate a validation-loss matrix and best config.

📊 FEATURE WIN RATE ANALYSIS
========================================
Home team win rate by feature value

Note: This section is included as background feature intuition only.
It is not a direct Phase NN coefficient table and is not used in the decision rule.
The network learns nonlinear interactions across phase-specific sub-networks, so raw feature win rates
are best read as exploratory context rather than true model weights.

net_team_won:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 158 [8.0% of rows]  | 32.0%    |
| Q2  | 492 [25.0% of rows] | 254 [12.9% of rows] | 51.6%    |
| Q3  | 492 [25.0% of rows] | 314 [15.9% of rows] | 63.8%    |
| Q4  | 493 [25.0% of rows] | 387 [19.6% of rows] | 78.5%    |

net_team_margin:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 146 [7.4% of rows]  | 29.6%    |
| Q2  | 492 [25.0% of rows] | 253 [12.8% of rows] | 51.4%    |
| Q3  | 492 [25.0% of rows] | 309 [15.7% of rows] | 62.8%    |
| Q4  | 493 [25.0% of rows] | 405 [20.6% of rows] | 82.2%    |

net_team_more_shots:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 160 [8.1% of rows]  | 32.5%    |
| Q2  | 492 [25.0% of rows] | 251 [12.7% of rows] | 51.0%    |
| Q3  | 492 [25.0% of rows] | 300 [15.2% of rows] | 61.0%    |
| Q4  | 493 [25.0% of rows] | 402 [20.4% of rows] | 81.5%    |

net_team_shot_margin:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 142 [7.2% of rows]  | 28.8%    |
| Q2  | 492 [25.0% of rows] | 254 [12.9% of rows] | 51.6%    |
| Q3  | 492 [25.0% of rows] | 312 [15.8% of rows] | 63.4%    |
| Q4  | 493 [25.0% of rows] | 405 [20.6% of rows] | 82.2%    |

net_advantage_count:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 497 [25.2% of rows] | 169 [8.6% of rows]  | 34.0%    |
| Q2  | 575 [29.2% of rows] | 297 [15.1% of rows] | 51.7%    |
| Q3  | 451 [22.9% of rows] | 289 [14.7% of rows] | 64.1%    |
| Q4  | 447 [22.7% of rows] | 358 [18.2% of rows] | 80.1%    |

net_i50_6:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 196 [9.9% of rows]  | 39.8%    |
| Q2  | 492 [25.0% of rows] | 246 [12.5% of rows] | 50.0%    |
| Q3  | 492 [25.0% of rows] | 302 [15.3% of rows] | 61.4%    |
| Q4  | 492 [25.0% of rows] | 369 [18.7% of rows] | 75.0%    |

net_si6:
| Bin | Count               | Home wins           | Win rate |
| --- | ------------------- | ------------------- | -------- |
| Q1  | 493 [25.0% of rows] | 170 [8.6% of rows]  | 34.5%    |
| Q2  | 492 [25.0% of rows] | 249 [12.6% of rows] | 50.6%    |
| Q3  | 492 [25.0% of rows] | 303 [15.4% of rows] | 61.6%    |
| Q4  | 492 [25.0% of rows] | 391 [19.8% of rows] | 79.5%    |

away_team_travel:
| Value     | Count                 | Home wins           | Win rate |
| --------- | --------------------- | ------------------- | -------- |
| No Travel | 488 [24.8% of rows]   | 253 [12.8% of rows] | 51.8%    |
| Travel    | 1,482 [75.2% of rows] | 860 [43.7% of rows] | 58.0%    |

Representative directional tendencies (background context):
  away_team_travel               abs_grad= 0.0489  phase=team_strength_context
  net_inexperience               abs_grad= 0.0439  phase=team_strength_context
  net_score_launch_plays         abs_grad= 0.0387  phase=finish
  net_team_shot_margin           abs_grad= 0.0380  phase=team_strength_context
  net_transition_score_involvement abs_grad= 0.0378  phase=chance
  net_si6                        abs_grad= 0.0295  phase=finish
  net_fantasy6                   abs_grad= 0.0274  phase=team_strength_context
  net_team_won                   abs_grad= 0.0228  phase=team_strength_context

Interpretation:
  - these are background feature trends, not model coefficients
  - positive/negative direction is contextual only
  - the actual prediction uses learned phase interactions and hidden representations

PHASE NN HYPERPARAMETER SEARCH SUMMARY
============================================================
Historical tuning result only: this summary reflects the best config found in a previous sweep, not necessarily the checkpoint currently loaded.
  No saved Phase NN sweep report was found.
  Run: python3 pipelines/tune_phase_nn.py
  This report will then include the best validation loss / accuracy grid for the phase model.

PHASE NN HYPERPARAMETER SETTINGS (current checkpoint)
============================================================
  PHASE_NN_HIDDEN_DIM:              32
  PHASE_NN_N_LAYERS:                3
  PHASE_NN_FUSION_DIM:              16
  PHASE_NN_DROPOUT:                 0.211
  PHASE_NN_MAX_EPOCHS:              500
  PHASE_NN_LR:                      0.000657
  PHASE_NN_WEIGHT_DECAY:            5.8e-05
  PHASE_NN_BCE_LAMBDA:              0.303
  PHASE_NN_EARLY_STOPPING_PATIENCE: 20
  ROLLING_WINDOW:                   20
  DECAY_FACTOR:                     0.9
  TEST_SIZE:                        0.2
  RANDOM_STATE:                     42
  CHECKPOINT_PROFILE:               v13_hybrid
  CHECKPOINT_PHASES:                contest, territory, chance, finish, pressure_transition, team_strength_context
