Generated Timestamp: 2026-10-05 02:55:38

PHASE NN MODEL REPORT
================================================================================
Version: Phase NN v5
Metrics Source: data/processed/v5/phase_model_metrics.json
Generated: 2026-10-05 02:55:38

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
Total Input Features:   67
Margin Normalisation:   mean=6.04, std=39.21
Interaction Features:   phase_cc_interaction_0p5sd

Phase Sub-networks:
  contest         5 features: net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory       5 features: net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency
  chance          4 features: net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions
  finish          4 features: net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays
  context         5 features: net_team_won, net_inexperience, away_team_travel, net_advantage_count, phase_cc_interaction_0p5sd

🎯 PERFORMANCE METRICS
============================================================
Training Set Performance:
  Accuracy:    0.6992
  Log Loss:    0.5733

Test Set Performance:
  Accuracy:    0.6523
  Log Loss:    0.6179

Model Generalization:
  Train-Test Accuracy Gap: +0.0470  ⚠️  Check for overfitting

High Confidence Predictions:
  Top 10% Accuracy: 92.31%
  Top 30% Accuracy: 77.78%

Margin Prediction:
  MAE:               24.9 pts
  RMSE:              32.0 pts
  Avg predicted sigma: 33.2 pts
  Sigma/RMSE ratio:  1.04  ✅ Well-matched

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
============================================================
  Always Home Wins    : 56.6%
  Majority Class      : 56.6%
  Random Prediction   : 50.0%
  Always Away Wins    : 43.4%

Lift over always-home baseline:
  Top 10% lift: +35.7 percentage points
  Top 30% lift: +21.2 percentage points

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Rows: 10 | Columns: 6
Top %  | Predicted  | Actual   | Lift | Volume  | Chart
-------|------------|----------|------|---------|-----------------------------------
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set.
   10%  |    92.9%   | 🟢  89.7%  |  1.59x | 39 [9.9% of rows]        | ███████████████████████████
   20%  |    90.2%   | 🟢  83.3%  |  1.47x | 78 [19.8% of rows]       | █████████████████████████
   30%  |    87.7%   | 🟢  80.5%  |  1.42x | 118 [29.9% of rows]      | ████████████████████████
   40%  |    84.7%   | 🟢  77.7%  |  1.37x | 157 [39.8% of rows]      | ███████████████████████
   50%  |    82.1%   | 🟢  73.1%  |  1.29x | 197 [50.0% of rows]      | ██████████████████████
   60%  |    79.7%   | 🟢  72.9%  |  1.29x | 236 [59.9% of rows]      | ██████████████████████
   70%  |    77.0%   | 🟢  72.0%  |  1.27x | 275 [69.8% of rows]      | ██████████████████████
   80%  |    74.9%   | 🟢  70.8%  |  1.25x | 315 [79.9% of rows]      | █████████████████████
   90%  |    72.5%   | 🟢  67.8%  |  1.20x | 354 [89.8% of rows]      | ████████████████████
 Final  |    70.3%   | 🟢  66.8%  |  1.18x | 394 [100.0% of rows]     | ████████████████████
-------|------------|----------|------|---------|-----------------------------------
Baseline (home wins): 56.6%
Overall model accuracy: 65.2%
Lift = actual accuracy / naive home-win baseline

📈 CALIBRATION ANALYSIS
============================================================
Calibration by Probability Bins (after isotonic calibration):
Rows: 9 | Columns: 5
Bin Range    | Predicted | Actual | Count | Calibration
-------------------------------------------------------
0.0-0.1    |     0.000 |  0.000 | 3 [0.8% of rows]         |       0.000
0.1-0.2    |     0.147 |  0.298 | 47 [11.9% of rows]       |       2.030
0.2-0.3    |     0.295 |  0.375 | 48 [12.2% of rows]       |       1.270
0.3-0.4    |     0.369 |  0.308 | 13 [3.3% of rows]        |       0.834
0.4-0.5    |     0.484 |  0.493 | 73 [18.5% of rows]       |       1.020
0.6-0.7    |     0.605 |  0.648 | 88 [22.3% of rows]       |       1.070
0.7-0.8    |     0.754 |  0.655 | 58 [14.7% of rows]       |       0.869
0.8-0.9    |     0.865 |  0.818 | 33 [8.4% of rows]        |       0.945
0.9-1.0    |     0.928 |  0.935 | 31 [7.9% of rows]        |       1.008

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5469
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0349

────────────────────────────────────────────────────────────
CALIBRATION METHOD COMPARISON
────────────────────────────────────────────────────────────
Method               ECE        MCE        Brier      Log Loss
────────────────────────────────────────────────────────────
Uncalibrated         0.0654     0.1243     0.1956     0.5733
Isotonic             0.0000     0.0000     0.1862     0.5479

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
  Binary Features:      1

Model Features (After Transformation):
  Total Model Features: 67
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
  away_team_travel                  0.0595  context
  net_inexperience                  0.0482  context
  net_team_margin                   0.0352  finish
  net_team_shot_margin              0.0312  finish
  net_team_won                      0.0302  context
  phase_cc_interaction_0p5sd        0.0274  context
  net_transition_score_involvement    0.0194  chance
  net_si6                           0.0180  chance
  net_cp6                           0.0169  contest
  net_score_launch_plays            0.0163  finish
  net_disposal6                     0.0161  contest
  net_fantasy6                      0.0152  finish
  net_to6                           0.0143  contest
  net_mg6                           0.0142  territory
  net_advantage_count               0.0141  context

PHASE FEATURE BREAKDOWN
============================================================
Rows: 6 | Columns: 3
Phase            Features  Columns
────────────────────────────────────────────────────────────
  contest           5 cols   net_disposal6, net_ed6, net_to6, net_cp6, net_cl6
  territory         5 cols   net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency
  chance            4 cols   net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions
  finish            4 cols   net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays
  context           5 cols   net_team_won, net_inexperience, away_team_travel, net_advantage_count, phase_cc_interaction_0p5sd
  TOTAL            23 cols   (of 67 total input features)

PHASE SCORE ANALYSIS (Test Set)
============================================================
Mean absolute phase score by phase (higher = more decisive predictions):
Rows: 5 | Columns: 5
Phase            Mean |score|       Std   Home adv%  Bar
─────────────────────────────────────────────────────────────────
  contest              0.478      0.478       11.4%  ████████████████████████
  territory            0.318      0.354       32.2%  ████████████████
  chance               0.553      0.727       34.3%  ████████████████████████████
  finish               0.931      1.366       48.2%  ███████████████████████████████████████████████
  context              0.731      0.911       50.0%  █████████████████████████████████████

MARGIN PREDICTION ANALYSIS (Test Set)
============================================================
Predicted vs Actual Margin by Confidence Decile:
Rows: 10 | Columns: 5
Decile      Pred margin  Actual margin    Error      N
───────────────────────────────────────────────────────
   1 (top  10%)       +25.1          +34.5      27.8   39 [9.9% of rows]
   2 (top  20%)        +5.6           +8.8      30.5   39 [9.9% of rows]
   3 (top  30%)        -6.6           -0.4      28.1   39 [9.9% of rows]
   4 (top  40%)       +18.1          +14.4      24.5   39 [9.9% of rows]
   5 (top  50%)        +0.1           +3.1      25.1   39 [9.9% of rows]
   6 (top  60%)        -9.2           -8.6      21.5   39 [9.9% of rows]
   7 (top  70%)        +9.7           +4.1      23.3   39 [9.9% of rows]
   8 (top  80%)        +8.1           +4.3      24.0   39 [9.9% of rows]
   9 (top  90%)        -0.1           +5.8      25.2   39 [9.9% of rows]
  10 (top 100%)        +0.9           -4.3      19.8   39 [9.9% of rows]

Overall margin stats:
  MAE:              24.9 pts
  RMSE:             32.0 pts
  Avg sigma:        33.2 pts  (model's own uncertainty estimate)
  Actual std:       36.8 pts
  Mean actual:      +6.1 pts  (home advantage)

📊 CROSS-VALIDATION RESULTS
============================================================
Saved fold-level CV metrics were not found for this checkpoint.
Using holdout bootstrap (200 resamples) to provide a completeness stability summary:
Rows: 3 | Columns: 4
Metric                   Mean      Std         90% interval
------------------------------------------------------------
Accuracy               0.6639   0.0237 [0.6269, 0.6980]
Top 30% accuracy       0.7694   0.0447 [0.7030, 0.8487]
Log loss               0.6740   0.0614 [0.5933, 0.7877]

⚡ BENCHMARK SUMMARY
============================================================
Rows: 5 | Columns: 3
Model                  Test Acc    Top 30% Acc
------------------------------------------------
Phase NN                 65.23%         77.78%
Logistic v1              63.45%         77.78%
Always Home              56.60%              -
Random                   50.00%              -
Always Away              43.40%              -

Phase NN vs Logistic (test acc): +1.78 percentage points
Phase NN vs Always-Home baseline: +8.63 percentage points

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
  away_team_travel               abs_grad= 0.0595  phase=context
  net_inexperience               abs_grad= 0.0482  phase=context
  net_team_margin                abs_grad= 0.0352  phase=finish
  net_team_shot_margin           abs_grad= 0.0312  phase=finish
  net_team_won                   abs_grad= 0.0302  phase=context
  phase_cc_interaction_0p5sd     abs_grad= 0.0274  phase=context
  net_transition_score_involvement abs_grad= 0.0194  phase=chance
  net_si6                        abs_grad= 0.0180  phase=chance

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
