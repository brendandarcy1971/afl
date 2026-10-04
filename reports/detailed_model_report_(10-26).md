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
L1 Regularization:      0.005
Learning Rate (eta):    0.01
Batch Size:             64
Max Iterations:         5000
Confidence Percentile:  0.2
Rolling Window:         20 games
Exponential Decay:      True
Decay Factor:           0.9
Number of Features:     40
Non-zero Coefficients:  40 (100.0%)

📈 TRAINING CONVERGENCE
========================================
Epoch   | Loss     | Change   | Progress | Chart
--------|----------|----------|----------|-------------------------
    500 | 🟡 0.593193 |    --    |  10%     | ████████████████████
  1,000 | 🔴 0.600748 | 🟡+0.0076 |  20%     | ██████████████
  1,500 | 🔴 0.600394 | 🟡-0.0004 |  30%     | ██████████████
  2,000 | 🔴 0.612695 | 🔴+0.0123 |  40%     | ██████
  2,500 | 🔴 0.608604 | 🟡-0.0041 |  50%     | █████████
  3,000 | 🔴 0.613740 | 🟡+0.0051 |  60%     | █████
  3,500 | 🔴 0.608735 | 🟡-0.0050 |  70%     | ████████
  4,000 | 🔴 0.614154 | 🟡+0.0054 |  80%     | █████
  4,500 | 🔴 0.621250 | 🟡+0.0071 |  90%     | 
  5,000 | 🔴 0.617568 | 🟡-0.0037 | Final    | ██
--------|----------|----------|----------|-------------------------
Summary & Analysis:
  Total Epochs:     5,000
  Initial Loss:     0.593193
  Final Loss:       0.617568
  Total Reduction:  -0.024374 (-4.1%)
  Status:           ✅ Converged (loss plateau — model has learned available signal)
  ✅ Learning rate appears appropriate
  📊 Final top-30% batch accuracy: 89.5%
  ✅ Strong accuracy improvement during training

🎯 PERFORMANCE METRICS
========================================
Training Set Performance:
  Accuracy:    0.6516
  Log Loss:    0.6176

Test Set Performance:
  Accuracy:    0.6345
  Log Loss:    0.6487

High Confidence Predictions:
  Top 10% Accuracy: 87.18%
  Top 30% Accuracy: 77.78%

Model Generalization:
  Train-Test Accuracy Gap: 0.0171 ✓ Good generalization

🎯 NAIVE BASELINE ESTIMATORS (Test Set)
========================================
👑 Always Home Wins    : 56.6%
   Majority Class      : 56.6%
   Random Prediction   : 50.0%
   Always Away Wins    : 43.4%


📊 CUMULATIVE ACCURACY LIFT CHART
=================================================================
Top %  | Predicted  | Actual   | Lift | Volume  | Chart
-------|------------|----------|------|---------|-----------------------------------
  10%  |  90.3% | 🟢 87.2%  |  1.54x |      39 | ██████████████████████████████
  20%  |  86.1% | 🟢 83.3%  |  1.47x |      78 | ██████████████████████████
  30%  |  81.9% | 🟢 78.0%  |  1.38x |     118 | ██████████████████████
  40%  |  78.3% | 🟢 72.0%  |  1.27x |     157 | █████████████████
  50%  |  74.6% | 🟢 68.5%  |  1.21x |     197 | ██████████████
  60%  |  71.2% | 🟢 66.5%  |  1.18x |     236 | █████████████
  70%  |  68.8% | 🟢 63.6%  |  1.12x |     275 | ███████████
  80%  |  68.1% | 🟢 64.8%  |  1.14x |     315 | ███████████
  90%  |  68.4% | 🟢 62.4%  |  1.10x |     354 | ██████████
 100%  |  69.8% | 🟢 63.5%  |  1.12x |     394 | ██████████
-------|--------|----------|------|---------|-----------------------------------
Baseline (home wins): 56.6%
Overall model accuracy: 63.5%
Lift = actual accuracy / naive home-win baseline
NOTE: this lift table uses the TEST set cached predictions.

Lift Analysis:
Top 10% lift: 1.54x over baseline
Top 30% lift: 1.38x over baseline

📈 CALIBRATION ANALYSIS
========================================
Calibration by Probability Bins:
Bin Range    | Predicted | Actual | Count | Calibration
-------------------------------------------------------
0.0-0.1    |     0.074 |  0.000 |     2 |       0.000
0.1-0.2    |     0.149 |  0.450 |    20 |       3.011
0.2-0.3    |     0.252 |  0.372 |    43 |       1.478
0.3-0.4    |     0.351 |  0.404 |    47 |       1.151
0.4-0.5    |     0.448 |  0.467 |    45 |       1.043
0.5-0.6    |     0.556 |  0.541 |    61 |       0.973
0.6-0.7    |     0.648 |  0.569 |    51 |       0.878
0.7-0.8    |     0.741 |  0.684 |    57 |       0.924
0.8-0.9    |     0.854 |  0.840 |    50 |       0.984
0.9-1.0    |     0.927 |  0.833 |    18 |       0.899

Overall Calibration Metrics:
  Mean Predicted Probability: 0.5562
  Mean Actual Win Rate:       0.5660
  Calibration Ratio:          1.0176 ✅ Well calibrated

------------------------------------------------------------
CALIBRATION METHOD COMPARISON
------------------------------------------------------------

Method               ECE        MCE        Brier      Log Loss  
------------------------------------------------------------
Isotonic             0.0000     0.0000     0.2075     0.5881    
Uncalibrated         0.0563     0.1369     0.2167     0.6176    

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
Raw Input Features:     9
  Continuous Features:  16
  Binary Features:      1

Model Features (After Transformation):
  Total Model Features: 40
  Continuous Features:  0
  Binned Features:      38 × 5 bins = 190
  Binary Features:      1
  Bias Term:            1

Raw Feature Categories:
  Player Stats: 9 features
    - net_disposal6
    - net_fantasy6
    - net_inexperience
    - z_away_disposal6
    - z_away_fantasy6
    - z_away_inexperience
    - z_home_disposal6
    - z_home_fantasy6
    - z_home_inexperience
  Team Metrics: 13 features
    - net_advantage_count
    - net_team_margin
    - net_team_more_shots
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
  Match Context: 1 features
    - away_team_travel

🏆 TOP FEATURES BY IMPORTANCE
========================================
All Features by Importance:
Feature                                            Weight     Importance
----------------------------------------------------------------------
  z_away_inexperience                                0.3040     0.3040
  z_away_team_margin                                -0.2537     0.2537
  net_si6                                            0.2116     0.2116
  away_team_travel                                   0.1968     0.1968
  z_away_fantasy6                                    0.1844     0.1844
  z_home_to6                                        -0.1809     0.1809
  z_away_team_won                                   -0.1746     0.1746
  bias_intercept                                     0.1675     0.1675
  z_home_team_won                                    0.1596     0.1596
  net_ed6                                            0.1388     0.1388
  net_cp6                                            0.1277     0.1277
  net_advantage_count                               -0.1255     0.1255
  net_r50_6                                          0.1038     0.1038
  z_home_team_shot_margin                            0.0751     0.0751
  z_home_mg6                                        -0.0749     0.0749
  net_team_margin                                    0.0597     0.0597
  net_inexperience                                  -0.0552     0.0552
  z_away_si6                                        -0.0544     0.0544
  z_home_ed6                                         0.0453     0.0453
  net_cl6                                            0.0439     0.0439
  z_away_to6                                        -0.0341     0.0341
  net_to6                                            0.0302     0.0302
  net_disposal6                                     -0.0245     0.0245
  net_fantasy6                                      -0.0218     0.0218
  z_away_disposal6                                   0.0217     0.0217
  z_home_disposal6                                  -0.0196     0.0196
  z_home_inexperience                               -0.0114     0.0114
  z_away_ed6                                        -0.0109     0.0109
  z_away_team_more_shots                             0.0091     0.0091
  z_home_si6                                         0.0075     0.0075
  z_home_fantasy6                                   -0.0054     0.0054
  net_mg6                                           -0.0046     0.0046
  z_away_team_shot_margin                            0.0043     0.0043
  z_home_team_more_shots                            -0.0043     0.0043
  net_team_more_shots                               -0.0032     0.0032
  z_home_team_margin                                 0.0026     0.0026
  net_i50_6                                         -0.0025     0.0025
  net_team_shot_margin                              -0.0023     0.0023
  net_team_won                                      -0.0009     0.0009
  z_away_mg6                                        -0.0002     0.0002

📊 CROSS-VALIDATION RESULTS
========================================
CV Type: Stratified
Number of Folds: 5

Cross-Validation Performance:
  Validation Accuracy: 0.6604 ± 0.0325
    Range: [0.6168, 0.7030]
    95% CI: [0.6193, 0.7020]
  Validation Log Loss: 0.6114 ± 0.0207
    Range: [0.5797, 0.6301]
  Top 10% Accuracy: 89.23% ± 1.92%
  Top 30% Accuracy: 80.68% ± 3.18%

Feature Stability Analysis:
  Overall Stability Score: 0.2294
  Stable Features: 38
  Unstable Features: 2

  Most Stable Features (low CV coefficient):
    feature_5: 0.0507
    feature_1: 0.0515
    feature_8: 0.0722
    feature_7: 0.0771
    feature_10: 0.0825

  Most Unstable Features (high CV coefficient):
    feature_21: 0.3515
    feature_37: 0.4386
    feature_16: 0.4870
    feature_19: 0.5400
    feature_35: 0.9894

Cross-Validation vs Single Split Comparison:
  Test Accuracy:
    Single Split: 0.6345
    CV Mean: 0.6604 ± 0.0325
    Difference: -0.0259
    Z-Score: -0.80
    Assessment: Within expected range
    ✓ Within 2 standard deviations

  Test Log Loss:
    Single Split: 0.6487
    CV Mean: 0.6114 ± 0.0207
    Difference: +0.0373
    Z-Score: +1.80
    Assessment: Slightly outside expected range
    ✓ Within 2 standard deviations

  Top 10 Percent Accuracy:
    Single Split: 87.1795
    CV Mean: 89.2308 ± 1.9188
    Difference: -2.0513
    Z-Score: -1.07
    Assessment: Slightly outside expected range
    ✓ Within 2 standard deviations

  Top 30 Percent Accuracy:
    Single Split: 77.7778
    CV Mean: 80.6838 ± 3.1797
    Difference: -2.9060
    Z-Score: -0.91
    Assessment: Within expected range
    ✓ Within 2 standard deviations

Overall Model Stability: Very Stable
Stability Score: 0.9640
Performance Consistency (CV coefficient): 0.0492
  ✓ Very consistent performance across folds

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
  Current model uses: L1=0.005, Batch Size=64
  ✅ Current model uses optimal hyperparameters

📊 FEATURE WIN RATE ANALYSIS
========================================
Home team win rate by feature value

Note: Imputation skipped - feature set changed (imputer trained on 38 features, xdf has 77 features)

CONTINUOUS FEATURES (by quartile)
----------------------------------------------------------------------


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

