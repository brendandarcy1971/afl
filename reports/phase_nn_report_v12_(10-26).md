Generated Timestamp: 2026-10-06 10:26:06

PHASE NN MODEL REPORT
================================================================================
Version: Phase NN v12
Metrics Source: data/processed/v12/phase_model_metrics.json
Checkpoint Profile: context_momentum_meld
Checkpoint phase set: contest, territory, chance, finish, pressure_transition, team_strength_context
Generated: 2026-10-06 10:26:06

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
| Phase                 | Feature count | Features                                                                                                                                                 |
| --------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| contest               | 6             | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6, net_kickin_efficiency                                                                                 |
| territory             | 6             | net_mg6, net_i50_6, net_r50_6, net_chain_possessions, net_progressive_carries, net_effective_rebound_50s                                                 |
| chance                | 3             | net_si6, net_team_more_shots, net_transition_score_involvement                                                                                           |
| finish                | 4             | net_score_launch_plays, net_team_shot_margin, net_team_margin, net_fantasy6                                                                              |
| pressure_transition   | 7             | net_tackles_d50, net_forced_turnovers, net_smothers, net_clangers_effective_disp_ratio, net_def_pressure_index, net_pressure_index, net_transition_index |
| team_strength_context | 6             | net_inexperience, net_context_role_index, home_team_dummy, away_team_travel, net_team_won, net_advantage_count                                           |

🎯 PERFORMANCE METRICS
============================================================
Performance table: train split and test split are shown separately below.
| Split | Accuracy | Log loss | Top 10% acc | Top 30% acc |
| ----- | -------- | -------- | ----------- | ----------- |
| Train | 0.7005   | 0.5752   | 94.87%      | 75.21%      |
| Test  | 0.6497   | 0.6230   | 94.87%      | 75.21%      |

Model Generalization:
  Train-Test Accuracy Gap: +0.0508  ⚠️  Check for overfitting

Margin Prediction (by split):
| Split | MAE      | MedAE    | RMSE     |
| ----- | -------- | -------- | -------- |
| Train | 25.6 pts | 21.1 pts | 32.6 pts |
| Test  | 25.0 pts | 19.6 pts | 32.3 pts |
  Avg predicted sigma (test): 32.8 pts
  Sigma/RMSE ratio (test):  1.01  ✅ Well-matched

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
============================================================
  Always Home Wins    : 56.6%
  Majority Class      : 56.6%
  Random Prediction   : 50.0%
  Always Away Wins    : 43.4%

Lift over always-home baseline:
  Top 10% lift: +38.3 percentage points
  Top 30% lift: +18.6 percentage points

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set.
| Top % | Predicted confidence | Actual accuracy (marginal) | Lift  | Volume               |
| ----- | -------------------- | -------------------------- | ----- | -------------------- |
| 10%   | 92.1%                | 97.4% (97.4% marginal)     | 1.72x | 39 [9.9% of rows]    |
| 20%   | 89.6%                | 85.9% (74.4% marginal)     | 1.52x | 78 [19.8% of rows]   |
| 30%   | 87.2%                | 80.5% (70.0% marginal)     | 1.42x | 118 [29.9% of rows]  |
| 40%   | 84.2%                | 76.4% (64.1% marginal)     | 1.35x | 157 [39.8% of rows]  |
| 50%   | 81.5%                | 74.1% (65.0% marginal)     | 1.31x | 197 [50.0% of rows]  |
| 60%   | 79.0%                | 69.9% (48.7% marginal)     | 1.24x | 236 [59.9% of rows]  |
| 70%   | 76.7%                | 70.2% (71.8% marginal)     | 1.24x | 275 [69.8% of rows]  |
| 80%   | 74.6%                | 68.6% (57.5% marginal)     | 1.21x | 315 [79.9% of rows]  |
| 90%   | 72.1%                | 66.9% (53.8% marginal)     | 1.18x | 354 [89.8% of rows]  |
| Final | 70.0%                | 64.5% (42.5% marginal)     | 1.14x | 394 [100.0% of rows] |
Baseline (home wins): 56.6%
Overall model accuracy: 65.0%
Lift = actual accuracy / naive home-win baseline

📈 CALIBRATION ANALYSIS
============================================================
Calibration by Probability Bins (after isotonic calibration):
| Bin range | Predicted | Actual | Count              | Calibration |
| --------- | --------- | ------ | ------------------ | ----------- |
| 0.0-0.1   | 0.033     | 0.000  | 2 [0.5% of rows]   | 0.000       |
| 0.1-0.2   | 0.144     | 0.258  | 31 [7.9% of rows]  | 1.796       |
| 0.2-0.3   | 0.219     | 0.385  | 26 [6.6% of rows]  | 1.757       |
| 0.3-0.4   | 0.327     | 0.421  | 57 [14.5% of rows] | 1.286       |
| 0.4-0.5   | 0.479     | 0.507  | 67 [17.0% of rows] | 1.059       |
| 0.5-0.6   | 0.518     | 0.478  | 23 [5.8% of rows]  | 0.924       |
| 0.6-0.7   | 0.626     | 0.672  | 67 [17.0% of rows] | 1.072       |
| 0.7-0.8   | 0.723     | 0.581  | 43 [10.9% of rows] | 0.804       |
| 0.8-0.9   | 0.863     | 0.828  | 64 [16.2% of rows] | 0.960       |
| 0.9-1.0   | 0.975     | 0.929  | 14 [3.6% of rows]  | 0.952       |

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5452
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0381

────────────────────────────────────────────────────────────
CALIBRATION METHOD COMPARISON
────────────────────────────────────────────────────────────
| Method       | ECE    | MCE    | Brier  | Log loss |
| ------------ | ------ | ------ | ------ | -------- |
| Uncalibrated | 0.0601 | 0.1154 | 0.1963 | 0.5752   |
| Isotonic     | 0.0000 | 0.0000 | 0.1881 | 0.5529   |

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
| away_team_travel                 | 0.0561   | team_strength_context |
| net_inexperience                 | 0.0378   | team_strength_context |
| net_team_won                     | 0.0352   | team_strength_context |
| net_team_margin                  | 0.0327   | finish                |
| net_team_more_shots              | 0.0324   | chance                |
| net_score_launch_plays           | 0.0312   | finish                |
| net_team_shot_margin             | 0.0283   | finish                |
| net_transition_score_involvement | 0.0281   | chance                |
| net_si6                          | 0.0241   | chance                |
| net_context_role_index           | 0.0240   | team_strength_context |
| net_advantage_count              | 0.0170   | team_strength_context |
| net_tackles_d50                  | 0.0158   | pressure_transition   |
| net_effective_rebound_50s        | 0.0112   | territory             |
| net_pressure_index               | 0.0104   | pressure_transition   |
| net_def_pressure_index           | 0.0097   | pressure_transition   |

PHASE FEATURE BREAKDOWN
============================================================
| Phase                 | Feature count | Columns                                                                                                                                                  |
| --------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| contest               | 6             | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6, net_kickin_efficiency                                                                                 |
| territory             | 6             | net_mg6, net_i50_6, net_r50_6, net_chain_possessions, net_progressive_carries, net_effective_rebound_50s                                                 |
| chance                | 3             | net_si6, net_team_more_shots, net_transition_score_involvement                                                                                           |
| finish                | 4             | net_score_launch_plays, net_team_shot_margin, net_team_margin, net_fantasy6                                                                              |
| pressure_transition   | 7             | net_tackles_d50, net_forced_turnovers, net_smothers, net_clangers_effective_disp_ratio, net_def_pressure_index, net_pressure_index, net_transition_index |
| team_strength_context | 6             | net_inexperience, net_context_role_index, home_team_dummy, away_team_travel, net_team_won, net_advantage_count                                           |
| TOTAL                 | 32            | of 67 total input features                                                                                                                               |

PHASE SCORE ANALYSIS (Test Set)
============================================================
Mean absolute phase score by phase (higher = more decisive predictions):
| Phase     | Mean abs score | Std   | Home adv% | Bar                                                     |
| --------- | -------------- | ----- | --------- | ------------------------------------------------------- |
| contest   | 0.612          | 0.339 | 6.1%      | ███████████████████████████████                         |
| territory | 0.488          | 0.288 | 91.9%     | ████████████████████████                                |
| chance    | 0.565          | 0.659 | 73.4%     | ████████████████████████████                            |
| finish    | 1.102          | 1.214 | 23.9%     | ███████████████████████████████████████████████████████ |
| context   | 0.000          | 0.000 | 0.0%      |                                                         |

MARGIN PREDICTION ANALYSIS (Test Set)
============================================================
Forecast Margin Uncertainty vs Realized Margin Error (test set):
Note: this table checks the model's margin-calibration logic. It compares the predicted margin spread (sigma) against the realized absolute error in the margin forecast.
| Sigma decile       | Mean predicted sigma | Realized MAE | Realized MedAE | N                 |
| ------------------ | -------------------- | ------------ | -------------- | ----------------- |
| 1 (lowest sigma)   | 27.5 pts             | 23.9         | 19.1           | 39 [9.9% of rows] |
| 2 (low sigma)      | 29.5 pts             | 20.0         | 16.2           | 39 [9.9% of rows] |
| 3 (mid sigma)      | 30.6 pts             | 30.7         | 25.5           | 39 [9.9% of rows] |
| 4 (mid sigma)      | 31.5 pts             | 27.6         | 19.9           | 39 [9.9% of rows] |
| 5 (mid sigma)      | 32.2 pts             | 22.5         | 19.5           | 39 [9.9% of rows] |
| 6 (mid sigma)      | 32.9 pts             | 23.7         | 18.1           | 39 [9.9% of rows] |
| 7 (mid sigma)      | 33.6 pts             | 26.0         | 20.1           | 39 [9.9% of rows] |
| 8 (mid sigma)      | 34.5 pts             | 24.9         | 20.5           | 39 [9.9% of rows] |
| 9 (high sigma)     | 35.9 pts             | 25.4         | 15.6           | 39 [9.9% of rows] |
| 10 (highest sigma) | 38.4 pts             | 25.2         | 16.6           | 39 [9.9% of rows] |

Overall margin stats (test set):
  MAE:              25.0 pts
  MedAE:            19.6 pts
  RMSE:             32.3 pts
  Avg sigma:        32.8 pts  (model's own uncertainty estimate)
  Actual std:       36.8 pts
  Mean actual:      +6.1 pts  (home advantage)

📊 CROSS-VALIDATION RESULTS
============================================================
Saved fold-level CV metrics were not found for this checkpoint.
Using holdout bootstrap (200 resamples) to provide a stability summary for the TEST split:
| Metric                  | Mean   | Std    | 90% interval     |
| ----------------------- | ------ | ------ | ---------------- |
| Accuracy (test)         | 0.6413 | 0.0247 | [0.5990, 0.6829] |
| Top 30% accuracy (test) | 0.7954 | 0.0380 | [0.7294, 0.8501] |
| Log loss (test)         | 0.6799 | 0.0606 | [0.6015, 0.7869] |

📅 TEST SET ACCURACY BY YEAR
============================================================
| Year  | Accuracy | Top 30% acc | Log loss | Matches |
| ----- | -------- | ----------- | -------- | ------- |
| 2017  | 0.6296   | 0.7500      | 0.6400   | 27      |
| 2018  | 0.6596   | 0.9286      | 0.5613   | 47      |
| 2019  | 0.6667   | 1.0000      | 0.5830   | 36      |
| 2020  | 0.7407   | 0.5000      | 0.6545   | 27      |
| 2021  | 0.5000   | 0.5000      | 0.7787   | 34      |
| 2022  | 0.7021   | 0.9286      | 0.5412   | 47      |
| 2023  | 0.7400   | 0.7333      | 0.6218   | 50      |
| 2024  | 0.5250   | 0.8333      | 0.6750   | 40      |
| 2025  | 0.6222   | 0.9286      | 0.5958   | 45      |
| 2026  | 0.6829   | 0.6923      | 0.6421   | 41      |
| Total | 0.6497   | 0.7712      | 0.6230   | 394     |

🏟️ TEST SET ACCURACY BY ROUND BUCKET
============================================================
| Bucket                        | Accuracy | Top 30% acc | Log loss | Matches |
| ----------------------------- | -------- | ----------- | -------- | ------- |
| Rounds 0-10                   | 0.6644   | 0.7333      | 0.6494   | 149     |
| Rounds 11+ (excluding finals) | 0.6682   | 0.8806      | 0.5942   | 223     |
| Finals                        | 0.3636   | 0.5714      | 0.7354   | 22      |
| Total                         | 0.6497   | 0.7712      | 0.6230   | 394     |

⚡ BENCHMARK SUMMARY
============================================================
Benchmark table: all metrics below are on the TEST split unless stated otherwise.
| Model              | Test accuracy | Top 30% acc |
| ------------------ | ------------- | ----------- |
| Phase NN (test)    | 64.97%        | 75.21%      |
| Logistic v1 (test) | 63.45%        | 77.78%      |
| Always Home (test) | 56.60%        | -           |
| Random (test)      | 50.00%        | -           |
| Always Away (test) | 43.40%        | -           |

Phase NN vs Logistic (test acc): +1.52 percentage points
Phase NN vs Always-Home baseline: +8.38 percentage points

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
  away_team_travel               abs_grad= 0.0561  phase=team_strength_context
  net_inexperience               abs_grad= 0.0378  phase=team_strength_context
  net_team_won                   abs_grad= 0.0352  phase=team_strength_context
  net_team_margin                abs_grad= 0.0327  phase=finish
  net_team_more_shots            abs_grad= 0.0324  phase=chance
  net_score_launch_plays         abs_grad= 0.0312  phase=finish
  net_team_shot_margin           abs_grad= 0.0283  phase=finish
  net_transition_score_involvement abs_grad= 0.0281  phase=chance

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
  CHECKPOINT_PROFILE:               context_momentum_meld
  CHECKPOINT_PHASES:                contest, territory, chance, finish, pressure_transition, team_strength_context
