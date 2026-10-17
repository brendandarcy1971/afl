Generated Timestamp: 2026-10-05 02:53:34

PHASE NN MODEL REPORT
================================================================================
Version: Phase NN v2
Metrics Source: data/processed/v2/phase_model_metrics.json
Generated: 2026-10-05 02:53:34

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
Total Input Features:   66
Margin Normalisation:   mean=6.04, std=39.21
Interaction Features:   none

Phase Sub-networks:
  contest         5 features: net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory       3 features: net_mg6, net_i50_6, net_r50_6
  chance          2 features: net_si6, net_team_more_shots
  finish          3 features: net_team_shot_margin, net_team_margin, net_fantasy6
  context         4 features: net_team_won, net_inexperience, away_team_travel, net_advantage_count

🎯 PERFORMANCE METRICS
============================================================
Training Set Performance:
  Accuracy:    0.6999
  Log Loss:    0.5730

Test Set Performance:
  Accuracy:    0.6396
  Log Loss:    0.6263

Model Generalization:
  Train-Test Accuracy Gap: +0.0603  ⚠️  Check for overfitting

High Confidence Predictions:
  Top 10% Accuracy: 94.87%
  Top 30% Accuracy: 76.92%

Margin Prediction:
  MAE:               25.3 pts
  RMSE:              32.5 pts
  Avg predicted sigma: 33.6 pts
  Sigma/RMSE ratio:  1.03  ✅ Well-matched

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
============================================================
  Always Home Wins    : 56.6%
  Majority Class      : 56.6%
  Random Prediction   : 50.0%
  Always Away Wins    : 43.4%

Lift over always-home baseline:
  Top 10% lift: +38.3 percentage points
  Top 30% lift: +20.3 percentage points

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Rows: 10 | Columns: 6
Top %  | Predicted  | Actual   | Lift | Volume  | Chart
-------|------------|----------|------|---------|-----------------------------------
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set.
   10%  |    93.1%   | 🟢  89.7%  |  1.59x | 39 [9.9% of rows]        | ███████████████████████████
   20%  |    89.5%   | 🟢  84.6%  |  1.49x | 78 [19.8% of rows]       | █████████████████████████
   30%  |    86.9%   | 🟢  78.0%  |  1.38x | 118 [29.9% of rows]      | ███████████████████████
   40%  |    84.9%   | 🟢  76.4%  |  1.35x | 157 [39.8% of rows]      | ███████████████████████
   50%  |    81.7%   | 🟢  72.6%  |  1.28x | 197 [50.0% of rows]      | ██████████████████████
   60%  |    79.2%   | 🟢  70.8%  |  1.25x | 236 [59.9% of rows]      | █████████████████████
   70%  |    77.0%   | 🟢  68.4%  |  1.21x | 275 [69.8% of rows]      | █████████████████████
   80%  |    74.9%   | 🟢  66.7%  |  1.18x | 315 [79.9% of rows]      | ████████████████████
   90%  |    73.1%   | 🟢  65.0%  |  1.15x | 354 [89.8% of rows]      | ███████████████████
 Final  |    71.5%   | 🟢  62.9%  |  1.11x | 394 [100.0% of rows]     | ███████████████████
-------|------------|----------|------|---------|-----------------------------------
Baseline (home wins): 56.6%
Overall model accuracy: 64.0%
Lift = actual accuracy / naive home-win baseline

📈 CALIBRATION ANALYSIS
============================================================
Calibration by Probability Bins (after isotonic calibration):
Rows: 10 | Columns: 5
Bin Range    | Predicted | Actual | Count | Calibration
-------------------------------------------------------
0.0-0.1    |     0.023 |  0.333 | 6 [1.5% of rows]         |       14.500
0.1-0.2    |     0.145 |  0.276 | 29 [7.4% of rows]        |       1.898
0.2-0.3    |     0.200 |  0.000 | 2 [0.5% of rows]         |       0.000
0.3-0.4    |     0.340 |  0.430 | 93 [23.6% of rows]       |       1.266
0.4-0.5    |     0.429 |  0.544 | 57 [14.5% of rows]       |       1.269
0.5-0.6    |     0.595 |  0.558 | 43 [10.9% of rows]       |       0.938
0.6-0.7    |     0.636 |  0.583 | 36 [9.1% of rows]        |       0.918
0.7-0.8    |     0.780 |  0.688 | 48 [12.2% of rows]       |       0.882
0.8-0.9    |     0.829 |  0.689 | 45 [11.4% of rows]       |       0.831
0.9-1.0    |     0.922 |  0.943 | 35 [8.9% of rows]        |       1.023

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5488
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0314

────────────────────────────────────────────────────────────
CALIBRATION METHOD COMPARISON
────────────────────────────────────────────────────────────
Method               ECE        MCE        Brier      Log Loss
────────────────────────────────────────────────────────────
Uncalibrated         0.0530     0.1385     0.1953     0.5730
Isotonic             0.0000     0.0000     0.1874     0.5519

Calibration Improvements (vs Uncalibrated):
  Isotonic: +100.0% reduction in ECE ✅

TRAINING CONVERGENCE
============================================================
  No training loss history was saved for this model.
  This is common when reusing a checkpoint without the training metadata.

📊 FEATURE ANALYSIS
============================================================
Raw Input Features:     66
  Continuous Features:  43
  Binary Features:      1

Model Features (After Transformation):
  Total Model Features: 66
  Continuous Features:  43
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
  team_metrics: 16 features
    - net_team_won
    - net_team_margin
    - net_team_more_shots
    - net_team_shot_margin
    - net_advantage_count
    - net_kicks_to_advantage
    - net_team_pressure_load
    - z_home_team_won
    - ... and 8 more
  match_context: 1 features
    - away_team_travel

🏆 TOP FEATURES BY IMPORTANCE
============================================================
Rows: 15 | Columns: 3
Feature                            Abs grad  Phase
────────────────────────────────────────────────────────────
  net_si6                           0.0661  chance
  net_team_more_shots               0.0579  chance
  net_inexperience                  0.0461  context
  away_team_travel                  0.0281  context
  net_team_margin                   0.0234  finish
  net_team_shot_margin              0.0212  finish
  net_advantage_count               0.0200  context
  net_fantasy6                      0.0179  finish
  net_team_won                      0.0161  context
  net_cp6                           0.0136  contest
  net_ed6                           0.0136  contest
  net_i50_6                         0.0132  territory
  net_disposal6                     0.0128  contest
  net_cl6                           0.0126  contest
  net_to6                           0.0093  contest

PHASE FEATURE BREAKDOWN
============================================================
Rows: 6 | Columns: 3
Phase            Features  Columns
────────────────────────────────────────────────────────────
  contest           5 cols   net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory         3 cols   net_mg6, net_i50_6, net_r50_6
  chance            2 cols   net_si6, net_team_more_shots
  finish            3 cols   net_team_shot_margin, net_team_margin, net_fantasy6
  context           4 cols   net_team_won, net_inexperience, away_team_travel, net_advantage_count
  TOTAL            17 cols   (of 66 total input features)

PHASE SCORE ANALYSIS (Test Set)
============================================================
Mean absolute phase score by phase (higher = more decisive predictions):
Rows: 5 | Columns: 5
Phase            Mean |score|       Std   Home adv%  Bar
─────────────────────────────────────────────────────────────────
  contest              0.302      0.366       60.7%  ███████████████
  territory            0.324      0.342       69.3%  ████████████████
  chance               0.977      1.177       68.0%  █████████████████████████████████████████████████
  finish               0.467      0.712       50.5%  ███████████████████████
  context              0.667      0.872       44.2%  █████████████████████████████████

MARGIN PREDICTION ANALYSIS (Test Set)
============================================================
Predicted vs Actual Margin by Confidence Decile:
Rows: 10 | Columns: 5
Decile      Pred margin  Actual margin    Error      N
───────────────────────────────────────────────────────
   1 (top  10%)       +31.6          +37.3      27.9   39 [9.9% of rows]
   2 (top  20%)        -8.5           +0.4      25.7   39 [9.9% of rows]
   3 (top  30%)       +23.4          +16.8      27.0   39 [9.9% of rows]
   4 (top  40%)       +18.1          +16.5      25.0   39 [9.9% of rows]
   5 (top  50%)        -6.0          -12.2      28.2   39 [9.9% of rows]
   6 (top  60%)        -9.2           -7.1      24.4   39 [9.9% of rows]
   7 (top  70%)        +7.6           +5.7      23.1   39 [9.9% of rows]
   8 (top  80%)        +3.6           +3.7      21.0   39 [9.9% of rows]
   9 (top  90%)        +3.8           -5.0      29.5   39 [9.9% of rows]
  10 (top 100%)        +0.7           +5.3      22.9   39 [9.9% of rows]

Overall margin stats:
  MAE:              25.3 pts
  RMSE:             32.5 pts
  Avg sigma:        33.6 pts  (model's own uncertainty estimate)
  Actual std:       36.8 pts
  Mean actual:      +6.1 pts  (home advantage)

📊 CROSS-VALIDATION RESULTS
============================================================
Saved fold-level CV metrics were not found for this checkpoint.
Using holdout bootstrap (200 resamples) to provide a completeness stability summary:
Rows: 3 | Columns: 4
Metric                   Mean      Std         90% interval
------------------------------------------------------------
Accuracy               0.6257   0.0255 [0.5863, 0.6676]
Top 30% accuracy       0.7677   0.0359 [0.7058, 0.8228]
Log loss               0.6968   0.0619 [0.6112, 0.8144]

⚡ BENCHMARK SUMMARY
============================================================
Rows: 5 | Columns: 3
Model                  Test Acc    Top 30% Acc
------------------------------------------------
Phase NN                 63.96%         76.92%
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
  net_si6                        abs_grad= 0.0661  phase=chance
  net_team_more_shots            abs_grad= 0.0579  phase=chance
  net_inexperience               abs_grad= 0.0461  phase=context
  away_team_travel               abs_grad= 0.0281  phase=context
  net_team_margin                abs_grad= 0.0234  phase=finish
  net_team_shot_margin           abs_grad= 0.0212  phase=finish
  net_advantage_count            abs_grad= 0.0200  phase=context
  net_fantasy6                   abs_grad= 0.0179  phase=finish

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
