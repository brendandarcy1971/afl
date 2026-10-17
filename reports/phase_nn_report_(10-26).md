Generated Timestamp: 2026-10-05 00:25:22

PHASE NN MODEL REPORT
================================================================================
Version: Phase NN v2
Metrics Source: data/processed/v2/phase_model_metrics.json
Generated: 2026-10-05 00:25:22

📊 DATASET OVERVIEW & COVERAGE
============================================================
Full Dataset:
  Total Matches:          1,970 [100.0% of rows]
  Year Range:             2017-2026

Train/Test Split:
  Training set:           1,576 [80.0% of rows]
  Test set:               394 [20.0% of rows]
  Test home wins:         223 [56.6% of rows]
  Test away wins:         171 [43.4% of rows]

🏗️ MODEL ARCHITECTURE
============================================================
Model Type:             Phase Neural Network
Architecture:           5-phase sub-networks + margin/sigma heads
Hidden Dim per Phase:   32
Hidden Layers per Phase:3
Fusion Head Dim:        16
Dropout:                0.211
Max Epochs:             500
Learning Rate:          0.000657
Weight Decay:           5.8e-05
BCE Lambda:             0.303
Early Stopping:         20 epochs patience
Rolling Window:         20 games
Exponential Decay:      True  (factor=0.9)
Total Input Features:   43
Margin Normalisation:   mean=6.04, std=39.21

Phase Sub-networks:
  contest         5 features: net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory       3 features: net_mg6, net_i50_6, net_r50_6
  chance          2 features: net_si6, net_team_more_shots
  finish          3 features: net_team_shot_margin, net_team_margin, net_fantasy6
  context         8 features: net_team_won, net_inexperience, away_team_travel, net_advantage_count

🎯 PERFORMANCE METRICS
============================================================
Training Set Performance:
  Accuracy:    0.6954
  Log Loss:    0.5753

Test Set Performance:
  Accuracy:    0.6396
  Log Loss:    0.6239

Model Generalization:
  Train-Test Accuracy Gap: +0.0558  ⚠️  Check for overfitting

High Confidence Predictions:
  Top 10% Accuracy: 94.87%
  Top 30% Accuracy: 77.78%

Margin Prediction:
  MAE:               25.1 pts
  RMSE:              32.4 pts
  Avg predicted sigma: 32.9 pts
  Sigma/RMSE ratio:  1.02  ✅ Well-matched

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
============================================================
  Always Home Wins    : 56.6%
  Majority Class      : 56.6%
  Random Prediction   : 50.0%
  Always Away Wins    : 43.4%

Lift over always-home baseline:
  Top 10% lift: +38.3 percentage points
  Top 30% lift: +21.2 percentage points

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Rows: 10 | Columns: 6
Top %  | Predicted  | Actual   | Lift | Volume  | Chart
-------|------------|----------|------|---------|-----------------------------------
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set.
   10%  |    95.0%   | 🟢  87.2%  |  1.54x | 39 [9.9% of rows]        | ██████████████████████████
   20%  |    90.8%   | 🟢  87.2%  |  1.54x | 78 [19.8% of rows]       | ██████████████████████████
   30%  |    86.6%   | 🟢  79.7%  |  1.41x | 118 [29.9% of rows]      | ████████████████████████
   40%  |    83.4%   | 🟢  73.9%  |  1.31x | 157 [39.8% of rows]      | ██████████████████████
   50%  |    81.2%   | 🟢  73.1%  |  1.29x | 197 [50.0% of rows]      | ██████████████████████
   60%  |    78.7%   | 🟢  72.0%  |  1.27x | 236 [59.9% of rows]      | ██████████████████████
   70%  |    76.2%   | 🟢  71.6%  |  1.27x | 275 [69.8% of rows]      | █████████████████████
   80%  |    74.1%   | 🟢  69.8%  |  1.23x | 315 [79.9% of rows]      | █████████████████████
   90%  |    71.8%   | 🟢  67.2%  |  1.19x | 354 [89.8% of rows]      | ████████████████████
 Final  |    69.8%   | 🟢  65.7%  |  1.16x | 394 [100.0% of rows]     | ████████████████████
-------|------------|----------|------|---------|-----------------------------------
Baseline (home wins): 56.6%
Overall model accuracy: 64.0%
Lift = actual accuracy / naive home-win baseline

📈 CALIBRATION ANALYSIS
============================================================
Calibration by Probability Bins (after isotonic calibration):
Rows: 9 | Columns: 5
Bin Range    | Predicted | Actual | Count | Calibration
-------------------------------------------------------
0.0-0.1    |     0.051 |  0.222 | 18 [4.6% of rows]        |       4.369
0.1-0.2    |     0.157 |  0.143 | 7 [1.8% of rows]         |       0.908
0.2-0.3    |     0.261 |  0.385 | 52 [13.2% of rows]       |       1.476
0.4-0.5    |     0.410 |  0.409 | 66 [16.8% of rows]       |       0.999
0.5-0.6    |     0.520 |  0.551 | 69 [17.5% of rows]       |       1.059
0.6-0.7    |     0.633 |  0.667 | 51 [12.9% of rows]       |       1.053
0.7-0.8    |     0.730 |  0.639 | 61 [15.5% of rows]       |       0.875
0.8-0.9    |     0.840 |  0.784 | 37 [9.4% of rows]        |       0.933
0.9-1.0    |     0.933 |  0.939 | 33 [8.4% of rows]        |       1.007

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5513
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0267

────────────────────────────────────────────────────────────
CALIBRATION METHOD COMPARISON
────────────────────────────────────────────────────────────
Method               ECE        MCE        Brier      Log Loss
────────────────────────────────────────────────────────────
Uncalibrated         0.0682     0.1132     0.1969     0.5753
Isotonic             0.0000     0.0000     0.1873     0.5491

Calibration Improvements (vs Uncalibrated):
  Isotonic: +100.0% reduction in ECE ✅

TRAINING CONVERGENCE
============================================================
  No training loss history was saved for this model.
  This is common when reusing a checkpoint without the training metadata.

📊 FEATURE ANALYSIS
============================================================
Raw Input Features:     43
  Continuous Features:  16
  Binary Features:      1

Model Features (After Transformation):
  Total Model Features: 43
  Continuous Features:  16
  Binary Features:      1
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
  team_metrics: 14 features
    - net_team_won
    - net_team_margin
    - net_team_more_shots
    - net_team_shot_margin
    - net_advantage_count
    - z_home_team_won
    - z_away_team_won
    - z_home_team_margin
    - ... and 6 more
  match_context: 1 features
    - away_team_travel

🏆 TOP FEATURES BY IMPORTANCE
============================================================
Rows: 15 | Columns: 3
Feature                            Abs grad  Phase
────────────────────────────────────────────────────────────
  net_inexperience                  0.0499  context
  net_team_shot_margin              0.0477  finish
  net_team_margin                   0.0441  finish
  away_team_travel                  0.0378  context
  phase_sig_h_s0p5_01001            0.0368  context
  phase_sig_h_s0p5_11001            0.0322  context
  net_si6                           0.0322  chance
  phase_sig_a_s0p5_01001            0.0273  context
  phase_sig_a_s0p5_11001            0.0238  context
  net_team_more_shots               0.0234  chance
  net_team_won                      0.0226  context
  net_advantage_count               0.0177  context
  net_fantasy6                      0.0169  finish
  net_i50_6                         0.0156  territory
  net_ed6                           0.0123  contest

PHASE FEATURE BREAKDOWN
============================================================
Rows: 6 | Columns: 3
Phase            Features  Columns
────────────────────────────────────────────────────────────
  contest           5 cols   net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory         3 cols   net_mg6, net_i50_6, net_r50_6
  chance            2 cols   net_si6, net_team_more_shots
  finish            3 cols   net_team_shot_margin, net_team_margin, net_fantasy6
  context           8 cols   net_team_won, net_inexperience, away_team_travel, net_advantage_count
  TOTAL            21 cols   (of 43 total input features)

PHASE SCORE ANALYSIS (Test Set)
============================================================
Mean absolute phase score by phase (higher = more decisive predictions):
Rows: 5 | Columns: 5
Phase            Mean |score|       Std   Home adv%  Bar
─────────────────────────────────────────────────────────────────
  contest              0.432      0.332       88.1%  ██████████████████████
  territory            0.491      0.255        1.3%  █████████████████████████
  chance               0.567      0.767       56.3%  ████████████████████████████
  finish               1.001      1.390       42.9%  ██████████████████████████████████████████████████
  context              0.762      0.894       34.8%  ██████████████████████████████████████

MARGIN PREDICTION ANALYSIS (Test Set)
============================================================
Predicted vs Actual Margin by Confidence Decile:
Rows: 10 | Columns: 5
Decile      Pred margin  Actual margin    Error      N
───────────────────────────────────────────────────────
   1 (top  10%)        +6.5          +14.4      30.0   39 [9.9% of rows]
   2 (top  20%)       +24.2          +25.7      27.0   39 [9.9% of rows]
   3 (top  30%)        +6.2          +12.5      27.0   39 [9.9% of rows]
   4 (top  40%)        +9.1          +14.1      30.6   39 [9.9% of rows]
   5 (top  50%)        -8.4          -10.2      20.4   39 [9.9% of rows]
   6 (top  60%)        +9.6           +8.3      22.6   39 [9.9% of rows]
   7 (top  70%)        +2.3           -2.7      23.6   39 [9.9% of rows]
   8 (top  80%)        -5.6           -6.4      24.5   39 [9.9% of rows]
   9 (top  90%)        +1.2           +3.3      24.1   39 [9.9% of rows]
  10 (top 100%)        +1.8           +2.0      21.4   39 [9.9% of rows]

Overall margin stats:
  MAE:              25.1 pts
  RMSE:             32.4 pts
  Avg sigma:        32.9 pts  (model's own uncertainty estimate)
  Actual std:       36.8 pts
  Mean actual:      +6.1 pts  (home advantage)

📊 CROSS-VALIDATION RESULTS
============================================================
Saved fold-level CV metrics were not found for this checkpoint.
Using holdout bootstrap (200 resamples) to provide a completeness stability summary:
Rows: 3 | Columns: 4
Metric                   Mean      Std         90% interval
------------------------------------------------------------
Accuracy               0.6619   0.0237 [0.6242, 0.6956]
Top 30% accuracy       0.7675   0.0369 [0.7070, 0.8232]
Log loss               0.7221   0.0787 [0.6122, 0.8552]

⚡ BENCHMARK SUMMARY
============================================================
Rows: 5 | Columns: 3
Model                  Test Acc    Top 30% Acc
------------------------------------------------
Phase NN                 63.96%         77.78%
Logistic v1              63.45%         77.78%
Always Home              56.60%              -
Random                   50.00%              -
Always Away              43.40%              -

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
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       158 [8.0% of rows] |     32.0%
  Q2              |      492 [25.0% of rows] |      254 [12.9% of rows] |     51.6%
  Q3              |      492 [25.0% of rows] |      314 [15.9% of rows] |     63.8%
  Q4              |      493 [25.0% of rows] |      387 [19.6% of rows] |     78.5%

net_team_margin:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       146 [7.4% of rows] |     29.6%
  Q2              |      492 [25.0% of rows] |      253 [12.8% of rows] |     51.4%
  Q3              |      492 [25.0% of rows] |      309 [15.7% of rows] |     62.8%
  Q4              |      493 [25.0% of rows] |      405 [20.6% of rows] |     82.2%

net_team_more_shots:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       160 [8.1% of rows] |     32.5%
  Q2              |      492 [25.0% of rows] |      251 [12.7% of rows] |     51.0%
  Q3              |      492 [25.0% of rows] |      300 [15.2% of rows] |     61.0%
  Q4              |      493 [25.0% of rows] |      402 [20.4% of rows] |     81.5%

net_team_shot_margin:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       142 [7.2% of rows] |     28.8%
  Q2              |      492 [25.0% of rows] |      254 [12.9% of rows] |     51.6%
  Q3              |      492 [25.0% of rows] |      312 [15.8% of rows] |     63.4%
  Q4              |      493 [25.0% of rows] |      405 [20.6% of rows] |     82.2%

net_advantage_count:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      497 [25.2% of rows] |       169 [8.6% of rows] |     34.0%
  Q2              |      575 [29.2% of rows] |      297 [15.1% of rows] |     51.7%
  Q3              |      451 [22.9% of rows] |      289 [14.7% of rows] |     64.1%
  Q4              |      447 [22.7% of rows] |      358 [18.2% of rows] |     80.1%

net_i50_6:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       196 [9.9% of rows] |     39.8%
  Q2              |      492 [25.0% of rows] |      246 [12.5% of rows] |     50.0%
  Q3              |      492 [25.0% of rows] |      302 [15.3% of rows] |     61.4%
  Q4              |      492 [25.0% of rows] |      369 [18.7% of rows] |     75.0%

net_si6:
Rows: 4 | Columns: 4
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  Q1              |      493 [25.0% of rows] |       170 [8.6% of rows] |     34.5%
  Q2              |      492 [25.0% of rows] |      249 [12.6% of rows] |     50.6%
  Q3              |      492 [25.0% of rows] |      303 [15.4% of rows] |     61.6%
  Q4              |      492 [25.0% of rows] |      391 [19.8% of rows] |     79.5%

away_team_travel:
Rows: 2 | Columns: 4
  Value           |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  No Travel       |      488 [24.8% of rows] |      253 [12.8% of rows] |     51.8%
  Travel          |    1,482 [75.2% of rows] |      860 [43.7% of rows] |     58.0%

Representative directional tendencies (background context):
  net_inexperience               abs_grad= 0.0499  phase=context
  net_team_shot_margin           abs_grad= 0.0477  phase=finish
  net_team_margin                abs_grad= 0.0441  phase=finish
  away_team_travel               abs_grad= 0.0378  phase=context
  phase_sig_h_s0p5_01001         abs_grad= 0.0368  phase=context
  phase_sig_h_s0p5_11001         abs_grad= 0.0322  phase=context
  net_si6                        abs_grad= 0.0322  phase=chance
  phase_sig_a_s0p5_01001         abs_grad= 0.0273  phase=context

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
