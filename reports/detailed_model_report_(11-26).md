📊 DATASET OVERVIEW & COVERAGE
========================================
Full Dataset:
  Total Matches:          2,270
  Unique Players:         1,623
  Player Records:         154,266
  Year Range:             2016-2026

Train/Test Split:
  Training set:           1,576 matches (80.0%)
  Test set:               394 matches (20.0%)
  Test home wins:         223 (56.6%)
  Test away wins:         171 (43.4%)

🏗️ MODEL ARCHITECTURE
========================================
Model Type:             Custom Logistic Regression Pipeline
Feature Engineering:    PolynomialFeatures (degree=1)
Interaction Only:       False
Include Bias:           True
Regularization:         L1 (Lasso)
L1 Regularization:      0.01
Learning Rate (eta):    0.01
Batch Size:             512
Max Iterations:         5000
Confidence Percentile:  0.2
Rolling Window:         20 games
Exponential Decay:      True
Decay Factor:           0.9
Number of Features:     68
Non-zero Coefficients:  68 (100.0%)

📈 TRAINING CONVERGENCE
========================================
Epoch   | Loss     | Change   | Progress | Chart
--------|----------|----------|----------|-------------------------
    500 | 🟡 0.591414 |    --    |  10%     | ████████████████████
  1,000 | 🟡 0.592817 | 🟡+0.0014 |  20%     | ██████████████████
  1,500 | 🟡 0.599704 | 🟡+0.0069 |  30%     | ██████████
  2,000 | 🔴 0.604326 | 🟡+0.0046 |  40%     | ████
  2,500 | 🔴 0.605182 | 🟡+0.0009 |  50%     | ███
  3,000 | 🔴 0.606473 | 🟡+0.0013 |  60%     | ██
  3,500 | 🔴 0.604057 | 🟡-0.0024 |  70%     | █████
  4,000 | 🔴 0.608393 | 🟡+0.0043 |  80%     | 
  4,500 | 🔴 0.605181 | 🟡-0.0032 |  90%     | ███
  5,000 | 🔴 0.605658 | 🟡+0.0005 | Final    | ███
--------|----------|----------|----------|-------------------------
Summary & Analysis:
  Total Epochs:     5,000
  Initial Loss:     0.591414
  Final Loss:       0.605658
  Total Reduction:  -0.014244 (-2.4%)
  Status:           ✅ Converged (loss plateau — model has learned available signal)
  ✅ Learning rate appears appropriate
  📊 Final top-30% batch accuracy: 81.0%
  ✅ Strong accuracy improvement during training

🎯 PERFORMANCE METRICS
========================================
Training Set Performance:
  Accuracy:    0.6516
  Log Loss:    0.6057

Test Set Performance:
  Accuracy:    0.6548
  Log Loss:    0.6396

High Confidence Predictions:
  Top 10% Accuracy: 89.74%
  Top 30% Accuracy: 81.20%

Model Generalization:
  Train-Test Accuracy Gap: -0.0032 ✅ Excellent generalization

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
========================================
👑 Always Home Wins    : 56.6%
   Majority Class      : 56.6%
   Random Prediction   : 50.0%
   Always Away Wins    : 43.4%

📊 BEST SIMPLE MODEL (bias + net_context_role_index only)
----------------------------------------
   Overall Accuracy : 62.2%
   Top 30% Accuracy : 76.3%

📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Top %  | Predicted  | Actual   | Lift | Volume  | Chart
-------|------------|----------|------|---------|-----------------------------------
  10%  |  91.4% | 🟢 89.7%  |  1.59x |      39 | ██████████████████████████████
  20%  |  87.0% | 🟢 87.2%  |  1.54x |      78 | ████████████████████████████
  30%  |  82.0% | 🟢 81.4%  |  1.44x |     118 | ███████████████████████
  40%  |  76.9% | 🟢 73.9%  |  1.31x |     157 | ██████████████████
  50%  |  72.4% | 🟢 71.1%  |  1.26x |     197 | ███████████████
  60%  |  69.2% | 🟢 70.3%  |  1.24x |     236 | ███████████████
  70%  |  67.7% | 🟢 68.4%  |  1.21x |     275 | █████████████
  80%  |  67.4% | 🟢 66.3%  |  1.17x |     315 | ████████████
  90%  |  68.1% | 🟢 66.4%  |  1.17x |     354 | ████████████
 100%  |  69.7% | 🟢 65.5%  |  1.16x |     394 | ███████████
-------|--------|----------|------|---------|-----------------------------------
Baseline (home wins): 56.6%
Overall model accuracy: 65.5%
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set cached predictions.

Lift Analysis:
Top 10% lift: 1.59x over baseline
Top 30% lift: 1.44x over baseline

📈 CALIBRATION ANALYSIS
========================================
Calibration by Probability Bins:
Bin Range    | Predicted | Actual | Count | Calibration
-------------------------------------------------------
0.0-0.1    |     0.064 |  0.333 |     3 |       5.224
0.1-0.2    |     0.151 |  0.414 |    29 |       2.735
0.2-0.3    |     0.250 |  0.341 |    41 |       1.368
0.3-0.4    |     0.353 |  0.450 |    60 |       1.276
0.4-0.5    |     0.446 |  0.414 |    58 |       0.928
0.5-0.6    |     0.551 |  0.607 |    61 |       1.102
0.6-0.7    |     0.653 |  0.541 |    37 |       0.827
0.7-0.8    |     0.751 |  0.743 |    35 |       0.990
0.8-0.9    |     0.855 |  0.894 |    47 |       1.046
0.9-1.0    |     0.930 |  0.870 |    23 |       0.935

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5264
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0751 ⚠️ Calibration could be improved

------------------------------------------------------------
CALIBRATION METHOD COMPARISON
------------------------------------------------------------

Method               ECE        MCE        Brier      Log Loss  
------------------------------------------------------------
Isotonic             0.0000     0.0000     0.2030     0.5814    
Uncalibrated         0.0547     0.1034     0.2114     0.6057    

Calibration Improvements (vs Uncalibrated):
  Isotonic: +100.0% reduction in ECE ✅

Recommended Method: Isotonic (ECE: 0.0000)

Calibration Metrics Explained:
  ECE (Expected Calibration Error): Average calibration error across bins (lower is better)
  MCE (Maximum Calibration Error): Worst calibration error in any bin (lower is better)
  Brier Score: Mean squared error of probability predictions (lower is better)
  Log Loss: Negative log-likelihood (lower is better)

📊 FEATURE ANALYSIS
========================================
Raw Input Features:     10
  Continuous Features:  43
  Binary Features:      2

Model Features (After Transformation):
  Total Model Features: 68
  Continuous Features:  27
  Binned Features:      38 × 5 bins = 190
  Binary Features:      2
  Bias Term:            1

Raw Feature Categories:
  Player Stats: 10 features
    - net_disposal6
    - net_disposal_efficiency
    - net_fantasy6
    - net_inexperience
    - z_away_disposal6
    - z_away_fantasy6
    - z_away_inexperience
    - z_home_disposal6
    - z_home_fantasy6
    - z_home_inexperience
  Team Metrics: 14 features
    - net_advantage_count
    - net_team_margin
    - net_team_more_shots
    - net_team_pressure_load
    - net_team_shot_margin
    - net_team_won
    - z_away_team_margin
    - z_away_team_more_shots
    - z_away_team_shot_margin
    - z_away_team_won
    - z_home_team_margin
    - z_home_team_more_shots
    - z_home_team_shot_margin
    - z_home_team_won
  Match Context: 2 features
    - home_team_dummy
    - away_team_travel

🏆 TOP FEATURES BY IMPORTANCE
========================================
All Features by Importance:
Feature                                            Weight     Importance
----------------------------------------------------------------------
  net_score_launch_plays                             0.3470     0.3470
  net_game_state_context                             0.3351     0.3351
  z_away_team_won                                   -0.2280     0.2280
  bias_intercept                                     0.2053     0.2053
  z_away_inexperience                                0.1580     0.1580
  net_cp6                                            0.1208     0.1208
  z_home_to6                                        -0.1004     0.1004
  z_away_to6                                         0.0920     0.0920
  net_cl6                                            0.0598     0.0598
  z_away_team_margin                                -0.0586     0.0586
  net_transition_score_involvement                   0.0458     0.0458
  z_home_team_margin                                -0.0231     0.0231
  z_home_disposal6                                  -0.0192     0.0192
  net_advantage_count                               -0.0103     0.0103
  net_inexperience                                  -0.0073     0.0073
  net_r50_6                                          0.0026     0.0026
  z_home_fantasy6                                   -0.0025     0.0025
  z_home_team_more_shots                            -0.0019     0.0019
  z_away_fantasy6                                    0.0018     0.0018
  net_mg6                                           -0.0017     0.0017
  z_away_ed6                                        -0.0013     0.0013
  net_workload_adjusted_output                       0.0013     0.0013
  net_context_role_index                             0.0012     0.0012
  z_home_mg6                                        -0.0012     0.0012
  net_fantasy6                                       0.0011     0.0011
  net_pressure_acts                                  0.0010     0.0010
  z_home_si6                                         0.0010     0.0010
  net_ed6                                            0.0009     0.0009
  z_away_team_more_shots                            -0.0009     0.0009
  net_tackles_d50                                    0.0008     0.0008
  net_rebound_50s                                   -0.0007     0.0007
  z_home_ed6                                         0.0007     0.0007
  net_safe_handball_rate                             0.0007     0.0007
  net_role_usage_rate                                0.0007     0.0007
  net_clangers_effective_disp_ratio                  0.0007     0.0007
  z_home_inexperience                               -0.0006     0.0006
  net_disposal_efficiency                            0.0006     0.0006
  net_disposal6                                      0.0006     0.0006
  net_progression_index                              0.0006     0.0006
  net_def_pressure_index                             0.0005     0.0005
  net_pressure_index                                 0.0005     0.0005
  z_home_team_shot_margin                            0.0005     0.0005
  net_team_won                                       0.0005     0.0005
  net_team_pressure_load                             0.0005     0.0005
  net_decision_quality_index                         0.0004     0.0004
  net_position_adjusted_output                       0.0004     0.0004
  net_team_more_shots                                0.0004     0.0004
  net_si6                                            0.0004     0.0004
  net_forward_half_entries                           0.0004     0.0004
  net_chain_possessions                              0.0003     0.0003
  net_smothers                                       0.0003     0.0003
  net_transition_index                               0.0003     0.0003
  net_kickin_efficiency                              0.0003     0.0003
  away_team_travel                                   0.0003     0.0003
  net_effective_rebound_50s                          0.0002     0.0002
  z_home_team_won                                    0.0002     0.0002
  net_kicks_to_advantage                             0.0002     0.0002
  net_team_shot_margin                               0.0002     0.0002
  net_i50_6                                          0.0002     0.0002
  net_to6                                            0.0002     0.0002
  z_away_team_shot_margin                            0.0002     0.0002
  net_team_margin                                    0.0001     0.0001
  home_team_dummy                                    0.0001     0.0001
  z_away_si6                                        -0.0001     0.0001
  net_forced_turnovers                               0.0000     0.0000
  z_away_disposal6                                   0.0000     0.0000
  z_away_mg6                                         0.0000     0.0000
  net_progressive_carries                           -0.0000     0.0000

📊 CROSS-VALIDATION RESULTS
========================================
Cross-validation was not performed for this model.
Run training with cross-validation enabled to see CV results.

⚡ BENCHMARK SUMMARY
========================================
No benchmark results available. Run 'make benchmark' to generate.

🔧 HYPERPARAMETER TUNING RESULTS
========================================
Top 30% Accuracy Matrix (L1 Regularization vs Batch Size)
----------------------------------------------------------------------
L1\Batch      16      32      64     128     256     512
    0.0   0.780   0.771   0.771   0.754   0.763   0.754
  0.001   0.771   0.771   0.771   0.763   0.771   0.771
  0.005   0.788   0.780   0.797   0.771   0.754   0.754
   0.01   0.754   0.771   0.754   0.754   0.754   0.763
   0.05   0.763   0.780   0.754   0.568   0.593   0.746
    0.1   0.746   0.746   0.737   0.610   0.703   0.695
    0.5   0.653   0.636   0.492   0.686   0.576   0.695
----------------------------------------------------------------------
Best Hyperparameter Combination:
  L1 Regularization: 0.005
  Batch Size: 64
  Top 30% Accuracy: 0.7966

Hyperparameter Analysis:
  Best L1 regularization (avg across batch sizes): 0.005
  Best batch size (avg across L1 values): 16
  Current model uses: L1=0.01, Batch Size=512
  ⚠️  Current model is not using optimal hyperparameters

📊 FEATURE WIN RATE ANALYSIS
========================================
Home team win rate by feature value

Note: Imputation skipped - feature set changed (imputer trained on 65 features, xdf has 112 features)

CONTINUOUS FEATURES (by quartile)
----------------------------------------------------------------------

net_pressure_acts:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        247 |     43.5%
  Q2                   |      567 |        298 |     52.6%
  Q3                   |      567 |        347 |     61.2%
  Q4 (Top 25%)         |      567 |        399 |     70.4%

net_tackles_d50:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        250 |     44.0%
  Q2                   |      567 |        296 |     52.2%
  Q3                   |      567 |        342 |     60.3%
  Q4 (Top 25%)         |      567 |        403 |     71.1%

net_forced_turnovers:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        327 |     57.9%
  Q2                   |      565 |        329 |     58.2%
  Q3                   |      565 |        313 |     55.4%
  Q4 (Top 25%)         |      565 |        313 |     55.4%

net_smothers:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        198 |     34.9%
  Q2                   |      567 |        283 |     49.9%
  Q3                   |      567 |        359 |     63.3%
  Q4 (Top 25%)         |      567 |        451 |     79.5%

net_def_pressure_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        211 |     37.3%
  Q2                   |      565 |        275 |     48.7%
  Q3                   |      565 |        360 |     63.7%
  Q4 (Top 25%)         |      565 |        436 |     77.2%

net_rebound_50s:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        352 |     62.0%
  Q2                   |      567 |        327 |     57.7%
  Q3                   |      567 |        320 |     56.4%
  Q4 (Top 25%)         |      567 |        292 |     51.5%

net_effective_rebound_50s:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        287 |     50.8%
  Q2                   |      565 |        312 |     55.2%
  Q3                   |      565 |        330 |     58.4%
  Q4 (Top 25%)         |      565 |        353 |     62.5%

net_transition_score_involvement:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        208 |     36.8%
  Q2                   |      565 |        282 |     49.9%
  Q3                   |      565 |        354 |     62.7%
  Q4 (Top 25%)         |      565 |        438 |     77.5%

net_kickin_efficiency:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        276 |     48.8%
  Q2                   |      565 |        319 |     56.5%
  Q3                   |      565 |        318 |     56.3%
  Q4 (Top 25%)         |      565 |        369 |     65.3%

net_forward_half_entries:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        220 |     38.7%
  Q2                   |      567 |        286 |     50.4%
  Q3                   |      567 |        353 |     62.3%
  Q4 (Top 25%)         |      567 |        432 |     76.2%

net_chain_possessions:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        222 |     39.3%
  Q2                   |      565 |        287 |     50.8%
  Q3                   |      565 |        355 |     62.8%
  Q4 (Top 25%)         |      565 |        418 |     74.0%

net_progressive_carries:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        234 |     41.4%
  Q2                   |      565 |        301 |     53.3%
  Q3                   |      565 |        333 |     58.9%
  Q4 (Top 25%)         |      565 |        414 |     73.3%

net_score_launch_plays:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        164 |     29.0%
  Q2                   |      565 |        294 |     52.0%
  Q3                   |      565 |        361 |     63.9%
  Q4 (Top 25%)         |      565 |        463 |     81.9%

net_disposal_efficiency:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        267 |     47.3%
  Q2                   |      565 |        317 |     56.1%
  Q3                   |      565 |        323 |     57.2%
  Q4 (Top 25%)         |      565 |        375 |     66.4%

net_kicks_to_advantage:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        228 |     40.4%
  Q2                   |      565 |        304 |     53.8%
  Q3                   |      565 |        339 |     60.0%
  Q4 (Top 25%)         |      565 |        411 |     72.7%

net_clangers_effective_disp_ratio:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        268 |     47.4%
  Q2                   |      565 |        321 |     56.8%
  Q3                   |      565 |        316 |     55.9%
  Q4 (Top 25%)         |      565 |        377 |     66.7%

net_safe_handball_rate:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        227 |     40.2%
  Q2                   |      565 |        299 |     52.9%
  Q3                   |      565 |        343 |     60.7%
  Q4 (Top 25%)         |      565 |        413 |     73.1%

net_role_usage_rate:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        181 |     31.9%
  Q2                   |      567 |        279 |     49.2%
  Q3                   |      567 |        370 |     65.3%
  Q4 (Top 25%)         |      567 |        461 |     81.3%

net_position_adjusted_output:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        226 |     40.0%
  Q2                   |      565 |        281 |     49.7%
  Q3                   |      565 |        362 |     64.1%
  Q4 (Top 25%)         |      565 |        413 |     73.1%

net_team_pressure_load:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        249 |     43.8%
  Q2                   |      567 |        311 |     54.9%
  Q3                   |      567 |        343 |     60.5%
  Q4 (Top 25%)         |      567 |        388 |     68.4%

net_workload_adjusted_output:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        175 |     30.8%
  Q2                   |      567 |        279 |     49.2%
  Q3                   |      567 |        374 |     66.0%
  Q4 (Top 25%)         |      567 |        463 |     81.7%

net_game_state_context:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      568 |        165 |     29.0%
  Q2                   |      567 |        290 |     51.1%
  Q3                   |      566 |        369 |     65.2%
  Q4 (Top 25%)         |      568 |        467 |     82.2%

net_pressure_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        211 |     37.3%
  Q2                   |      565 |        275 |     48.7%
  Q3                   |      565 |        360 |     63.7%
  Q4 (Top 25%)         |      565 |        436 |     77.2%

net_transition_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        281 |     49.7%
  Q2                   |      565 |        301 |     53.3%
  Q3                   |      565 |        323 |     57.2%
  Q4 (Top 25%)         |      565 |        377 |     66.7%

net_progression_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        191 |     33.8%
  Q2                   |      565 |        291 |     51.5%
  Q3                   |      565 |        349 |     61.8%
  Q4 (Top 25%)         |      565 |        451 |     79.8%

net_decision_quality_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        223 |     39.5%
  Q2                   |      565 |        288 |     51.0%
  Q3                   |      565 |        360 |     63.7%
  Q4 (Top 25%)         |      565 |        411 |     72.7%

net_context_role_index:
  Quartile             |    Count |  Home Wins |   Win Rate
  ---------------------+----------+------------+-----------
  Q1 (Bottom 25%)      |      565 |        180 |     31.9%
  Q2                   |      565 |        279 |     49.4%
  Q3                   |      565 |        359 |     63.5%
  Q4 (Top 25%)         |      565 |        464 |     82.1%


BINNED FEATURES (by bin range)
----------------------------------------------------------------------

Using quantile-based bins (loaded from feature_bins.pkl)

net_fantasy6:
  Bins: ['-739.66', '-164.16', '-49.94', '45.14', '170.06', '661.35']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      469 |        177 |     37.7%
  -1              |      451 |        228 |     50.6%
  0               |      436 |        246 |     56.4%
  1               |      453 |        286 |     63.1%
  2               |      460 |        354 |     77.0%

net_disposal6:
  Bins: ['-114.85', '-28.45', '-8.50', '7.09', '27.10', '105.09']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      457 |        176 |     38.5%
  -1              |      464 |        237 |     51.1%
  0               |      438 |        253 |     57.8%
  1               |      452 |        287 |     63.5%
  2               |      458 |        338 |     73.8%

net_inexperience:
  Bins: ['-16.94', '-4.32', '-1.36', '1.17', '4.05', '18.24']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      460 |        358 |     77.8%
  -1              |      449 |        305 |     67.9%
  0               |      446 |        244 |     54.7%
  1               |      456 |        227 |     49.8%
  2               |      458 |        157 |     34.3%

net_team_won:
  Bins: ['-7.19', '-2.08', '-0.65', '0.53', '1.97', '7.31']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      454 |        136 |     30.0%
  -1              |      455 |        209 |     45.9%
  0               |      459 |        275 |     59.9%
  1               |      454 |        299 |     65.9%
  2               |      447 |        372 |     83.2%

net_team_margin:
  Bins: ['-700.28', '-186.30', '-55.95', '44.50', '168.78', '785.21']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      463 |        132 |     28.5%
  -1              |      447 |        204 |     45.6%
  0               |      449 |        257 |     57.2%
  1               |      454 |        315 |     69.4%
  2               |      456 |        383 |     84.0%

net_team_more_shots:
  Bins: ['-6.99', '-2.17', '-0.67', '0.51', '2.05', '8.12']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      451 |        140 |     31.0%
  -1              |      454 |        208 |     45.8%
  0               |      462 |        272 |     58.9%
  1               |      456 |        295 |     64.7%
  2               |      446 |        376 |     84.3%

net_team_shot_margin:
  Bins: ['-189.00', '-43.83', '-14.91', '11.40', '41.30', '198.95']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      463 |        131 |     28.3%
  -1              |      444 |        209 |     47.1%
  0               |      449 |        253 |     56.3%
  1               |      461 |        316 |     68.5%
  2               |      452 |        382 |     84.5%

net_advantage_count:
  Bins: ['-14.00', '-8.00', '-2.00', '2.00', '8.00', '14.00']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      578 |        196 |     33.9%
  -1              |      477 |        231 |     48.4%
  0               |      356 |        214 |     60.1%
  1               |      518 |        378 |     73.0%
  2               |      340 |        272 |     80.0%

net_mg6:
  Bins: ['-112.61', '-18.47', '-5.20', '5.20', '17.52', '116.58']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      475 |        189 |     39.8%
  -1              |      432 |        219 |     50.7%
  0               |      432 |        254 |     58.8%
  1               |      450 |        268 |     59.6%
  2               |      471 |        352 |     74.7%

net_si6:
  Bins: ['-1.80', '-0.46', '-0.16', '0.15', '0.48', '2.38']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      473 |        157 |     33.2%
  -1              |      433 |        217 |     50.1%
  0               |      437 |        229 |     52.4%
  1               |      437 |        290 |     66.4%
  2               |      469 |        383 |     81.7%

net_to6:
  Bins: ['-1.16', '-0.19', '-0.05', '0.06', '0.19', '0.70']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      457 |        252 |     55.1%
  -1              |      455 |        239 |     52.5%
  0               |      432 |        263 |     60.9%
  1               |      440 |        246 |     55.9%
  2               |      470 |        278 |     59.1%

net_ed6:
  Bins: ['-3.71', '-0.96', '-0.35', '0.23', '0.90', '3.42']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      456 |        225 |     49.3%
  -1              |      449 |        238 |     53.0%
  0               |      442 |        250 |     56.6%
  1               |      449 |        256 |     57.0%
  2               |      458 |        310 |     67.7%

net_cp6:
  Bins: ['-1.47', '-0.40', '-0.11', '0.14', '0.41', '1.80']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      471 |        197 |     41.8%
  -1              |      441 |        227 |     51.5%
  0               |      445 |        247 |     55.5%
  1               |      439 |        279 |     63.6%
  2               |      470 |        341 |     72.6%

net_cl6:
  Bins: ['-0.83', '-0.19', '-0.05', '0.06', '0.19', '0.74']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      457 |        233 |     51.0%
  -1              |      450 |        234 |     52.0%
  0               |      462 |        266 |     57.6%
  1               |      440 |        261 |     59.3%
  2               |      459 |        297 |     64.7%

net_i50_6:
  Bins: ['-0.68', '-0.18', '-0.05', '0.06', '0.18', '0.70']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      456 |        165 |     36.2%
  -1              |      455 |        230 |     50.5%
  0               |      443 |        240 |     54.2%
  1               |      450 |        296 |     65.8%
  2               |      463 |        359 |     77.5%

net_r50_6:
  Bins: ['-0.80', '-0.18', '-0.05', '0.05', '0.17', '0.77']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      451 |        291 |     64.5%
  -1              |      460 |        254 |     55.2%
  0               |      444 |        263 |     59.2%
  1               |      458 |        244 |     53.3%
  2               |      456 |        239 |     52.4%

z_home_fantasy6:
  Bins: ['-4.18', '-0.93', '-0.29', '0.30', '0.85', '2.87']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      442 |        183 |     41.4%
  -1              |      437 |        241 |     55.1%
  0               |      464 |        283 |     61.0%
  1               |      459 |        283 |     61.7%
  2               |      467 |        301 |     64.5%

z_away_fantasy6:
  Bins: ['-3.92', '-0.93', '-0.25', '0.26', '0.86', '2.50']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      440 |        325 |     73.9%
  -1              |      451 |        264 |     58.5%
  0               |      436 |        245 |     56.2%
  1               |      464 |        229 |     49.4%
  2               |      478 |        228 |     47.7%

z_home_disposal6:
  Bins: ['-4.37', '-0.96', '-0.28', '0.29', '0.88', '2.80']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      440 |        187 |     42.5%
  -1              |      435 |        239 |     54.9%
  0               |      470 |        280 |     59.6%
  1               |      461 |        294 |     63.8%
  2               |      462 |        290 |     62.8%

z_away_disposal6:
  Bins: ['-3.98', '-0.94', '-0.25', '0.27', '0.85', '2.56']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      440 |        319 |     72.5%
  -1              |      447 |        269 |     60.2%
  0               |      441 |        238 |     54.0%
  1               |      460 |        230 |     50.0%
  2               |      481 |        235 |     48.9%

z_home_inexperience:
  Bins: ['-2.47', '-0.93', '-0.33', '0.22', '0.86', '3.71']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      450 |        311 |     69.1%
  -1              |      455 |        288 |     63.3%
  0               |      458 |        279 |     60.9%
  1               |      460 |        239 |     52.0%
  2               |      446 |        174 |     39.0%

z_away_inexperience:
  Bins: ['-2.44', '-0.86', '-0.32', '0.22', '0.90', '4.14']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      454 |        218 |     48.0%
  -1              |      455 |        224 |     49.2%
  0               |      449 |        229 |     51.0%
  1               |      463 |        284 |     61.3%
  2               |      447 |        335 |     74.9%

z_home_team_won:
  Bins: ['-2.77', '-0.90', '-0.20', '0.32', '0.89', '2.64']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      423 |        149 |     35.2%
  -1              |      447 |        220 |     49.2%
  0               |      440 |        266 |     60.5%
  1               |      440 |        285 |     64.8%
  2               |      513 |        366 |     71.3%

z_away_team_won:
  Bins: ['-2.77', '-0.88', '-0.15', '0.40', '0.90', '2.52']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      417 |        324 |     77.7%
  -1              |      444 |        267 |     60.1%
  0               |      438 |        250 |     57.1%
  1               |      436 |        204 |     46.8%
  2               |      519 |        237 |     45.7%

z_home_team_margin:
  Bins: ['-4.01', '-0.81', '-0.13', '0.35', '0.83', '2.39']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      481 |        159 |     33.1%
  -1              |      438 |        230 |     52.5%
  0               |      441 |        268 |     60.8%
  1               |      426 |        286 |     67.1%
  2               |      479 |        345 |     72.0%

z_away_team_margin:
  Bins: ['-3.63', '-0.78', '-0.09', '0.39', '0.84', '2.31']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      468 |        367 |     78.4%
  -1              |      448 |        283 |     63.2%
  0               |      441 |        230 |     52.2%
  1               |      428 |        204 |     47.7%
  2               |      475 |        202 |     42.5%

z_home_team_more_shots:
  Bins: ['-2.83', '-0.90', '-0.22', '0.32', '0.87', '2.52']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      416 |        144 |     34.6%
  -1              |      448 |        229 |     51.1%
  0               |      450 |        255 |     56.7%
  1               |      438 |        296 |     67.6%
  2               |      506 |        358 |     70.8%

z_away_team_more_shots:
  Bins: ['-2.57', '-0.87', '-0.14', '0.39', '0.90', '2.49']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      412 |        313 |     76.0%
  -1              |      443 |        281 |     63.4%
  0               |      456 |        260 |     57.0%
  1               |      433 |        199 |     46.0%
  2               |      506 |        227 |     44.9%

z_home_team_shot_margin:
  Bins: ['-3.72', '-0.74', '-0.13', '0.32', '0.82', '2.66']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      487 |        160 |     32.9%
  -1              |      437 |        231 |     52.9%
  0               |      438 |        265 |     60.5%
  1               |      436 |        290 |     66.5%
  2               |      466 |        342 |     73.4%

z_away_team_shot_margin:
  Bins: ['-3.52', '-0.71', '-0.06', '0.35', '0.83', '2.51']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      479 |        378 |     78.9%
  -1              |      443 |        261 |     58.9%
  0               |      435 |        249 |     57.2%
  1               |      435 |        199 |     45.7%
  2               |      468 |        200 |     42.7%

z_home_mg6:
  Bins: ['-3.81', '-0.91', '-0.20', '0.36', '0.93', '3.44']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      444 |        180 |     40.5%
  -1              |      466 |        250 |     53.6%
  0               |      485 |        298 |     61.4%
  1               |      444 |        287 |     64.6%
  2               |      430 |        276 |     64.2%

z_away_mg6:
  Bins: ['-3.96', '-0.90', '-0.16', '0.38', '0.97', '3.09']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      453 |        323 |     71.3%
  -1              |      469 |        273 |     58.2%
  0               |      475 |        255 |     53.7%
  1               |      445 |        222 |     49.9%
  2               |      427 |        218 |     51.1%

z_home_si6:
  Bins: ['-3.89', '-0.87', '-0.25', '0.24', '0.82', '3.04']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      448 |        145 |     32.4%
  -1              |      460 |        261 |     56.7%
  0               |      491 |        305 |     62.1%
  1               |      447 |        289 |     64.7%
  2               |      423 |        291 |     68.8%

z_away_si6:
  Bins: ['-3.80', '-0.87', '-0.25', '0.23', '0.80', '2.82']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      438 |        336 |     76.7%
  -1              |      471 |        279 |     59.2%
  0               |      476 |        251 |     52.7%
  1               |      461 |        233 |     50.5%
  2               |      423 |        192 |     45.4%

z_home_to6:
  Bins: ['-3.54', '-0.97', '-0.31', '0.24', '0.88', '3.47']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      421 |        235 |     55.8%
  -1              |      464 |        254 |     54.7%
  0               |      479 |        295 |     61.6%
  1               |      460 |        252 |     54.8%
  2               |      445 |        255 |     57.3%

z_away_to6:
  Bins: ['-3.99', '-0.97', '-0.33', '0.22', '0.86', '3.90']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      416 |        239 |     57.5%
  -1              |      469 |        270 |     57.6%
  0               |      489 |        278 |     56.9%
  1               |      463 |        274 |     59.2%
  2               |      432 |        230 |     53.2%

z_home_ed6:
  Bins: ['-3.66', '-0.98', '-0.36', '0.20', '0.84', '2.81']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      425 |        213 |     50.1%
  -1              |      456 |        253 |     55.5%
  0               |      491 |        296 |     60.3%
  1               |      460 |        292 |     63.5%
  2               |      436 |        237 |     54.4%

z_away_ed6:
  Bins: ['-3.81', '-0.92', '-0.31', '0.24', '0.86', '2.90']
  Labels: [-2, -1, 0, 1, 2] (ordinal encoding)
  Bin             |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  -2              |      435 |        291 |     66.9%
  -1              |      442 |        249 |     56.3%
  0               |      486 |        275 |     56.6%
  1               |      468 |        249 |     53.2%
  2               |      438 |        227 |     51.8%


BINARY FEATURES
----------------------------------------------------------------------

away_team_travel:
  Value           |    Count |  Home Wins |   Win Rate
  ----------------+----------+------------+-----------
  No Travel       |      574 |        301 |     52.4%
  Travel          |     1695 |        990 |     58.4%

