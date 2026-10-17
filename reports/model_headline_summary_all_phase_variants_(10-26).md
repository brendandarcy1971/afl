# AFL Model Headline Summary (All Variants)

Generated: 2026-10-05 06:11:22

Model cache sources:
- Logistic v1: data/processed/v1/model_metrics.json
- Phase NN v2: data/processed/v2/phase_model_metrics.json
- Phase NN v3: data/processed/v3/phase_model_metrics.json
- Phase NN v4: data/processed/v4/phase_model_metrics.json
- Phase NN v5: data/processed/v5/phase_model_metrics.json

| Metric | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|---:|---:|
| Train Accuracy | 65.16% | 69.99% | 70.11% | 70.05% | 69.92% |
| Test Accuracy | 63.45% | 63.96% | 64.72% | 64.72% | 65.23% |
| Train Log Loss | 0.6176 | 0.5730 | 0.5775 | 0.5788 | 0.5733 |
| Test Log Loss | 0.6487 | 0.6263 | 0.6282 | 0.6166 | 0.6179 |
| Top 10% Accuracy | 87.18% | 94.87% | 92.31% | 94.87% | 92.31% |
| Top 30% Accuracy | 77.78% | 76.92% | 80.34% | 76.92% | 77.78% |
| Calibration ECE (iso) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Calibration Brier (iso) | 0.2075 | 0.1874 | 0.1869 | 0.1903 | 0.1862 |
| Calibration LogLoss (iso) | 0.5881 | 0.5519 | 0.5507 | 0.5574 | 0.5479 |
| Margin MAE (pts) | - | 25.32 | 25.02 | 24.95 | 24.87 |
| Margin RMSE (pts) | - | 32.51 | 32.32 | 32.33 | 32.02 |
| Avg Pred Sigma (pts) | - | 33.64 | 32.73 | 33.98 | 33.21 |

## Model Settings

| Parameter | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|---:|---:|
| Test Size | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| Random State | 42 | 42 | 42 | 42 | 42 |
| Learning Rate | 0.01 | 0.000657 | 0.000657 | 0.000657 | 0.000657 |
| Main Capacity | batch=512, iter=5000 | hidden=32, layers=3, fusion=16 | hidden=32, layers=3, fusion=16 | hidden=32, layers=3, fusion=16 | hidden=32, layers=3, fusion=16 |
| Regularization | L1=0.01, L2 intercept=0.01 | dropout=0.211, wd=5.8e-05, bce=0.303 | dropout=0.211, wd=5.8e-05, bce=0.303 | dropout=0.211, wd=5.8e-05, bce=0.303 | dropout=0.211, wd=5.8e-05, bce=0.303 |

## Validation and Optimization

| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|---:|---:|
| CV Accuracy | 66.04% ± 3.25% | 63.54% ± 2.52% | - | 64.41% ± 2.44% | - |
| CV Log Loss | 0.6114 ± 0.0207 | 0.6292 ± 0.0191 | - | 0.6197 ± 0.0175 | - |
| Tuning Artifact | found | checkpoint config | checkpoint config | checkpoint config | checkpoint config |
| Best Tuned Config | L1=0.005, batch=64, top30=79.66% | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 |
| Used Config | lr=0.01, batch=64, iter=5000, l1=0.005, l2i=0.01, conf_pct=0.2 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 | hidden=32, layers=3, fusion=16, drop=0.211, lr=0.000657, wd=5.8e-05, bce=0.303 |

## Algorithm and Training

| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|---:|---:|
| Core Algorithm | L1-regularized logistic regression | 5-phase neural network + fusion head | 5-phase neural network + fusion head + chance/context interaction | 5-phase neural network + fusion head + routed feature-family inputs | 5-phase neural network + fusion head + routed feature-family inputs + chance/context interaction |
| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping |
| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) |
| Calibration | isotonic | isotonic | isotonic | isotonic | isotonic |

## Data and Feature Scope

| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---:|---:|---:|---:|---:|
| Match Filter | mid > 300 | mid > 300 | mid > 300 | mid > 300 | mid > 300 |
| Samples (total/train/test) | 1,970/1,576/394 | 1,970/1,576/394 | 1,970/1,576/394 | 1,970/1,576/394 | 1,970/1,576/394 |
| Feature Counts | input=39, expanded=40 | total=66 (routed=17, unrouted=49, interaction_features=0) | total=67 (routed=18, unrouted=49, interaction_features=1) | total=66 (routed=22, unrouted=44, interaction_features=0) | total=67 (routed=23, unrouted=44, interaction_features=1) |
| Interaction Signal | - | inactive | active (phase_cc_interaction_0p5sd) | inactive | active (phase_cc_interaction_0p5sd) |
| Binning Strategy | quantile (5 quantile bins) for continuous features | nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning |
| Rolling Features | window=20, decay=0.9 | window=20, decay=0.9 | window=20, decay=0.9 | window=20, decay=0.9 | window=20, decay=0.9 |

## Interaction Details (Cache-Derived)

| Item | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---|---|---|---|
| Enabled (run config) | false | true | false | true |
| Passed Interaction Count | 0 | 1 | 0 | 1 |
| Passed Interaction Features | - | phase_cc_interaction_0p5sd | - | phase_cc_interaction_0p5sd |
| Interaction Type | - | chance-context thresholded ternary signal | - | chance-context thresholded ternary signal |
| Baseline Version | - | v2 | - | v4 |
| Threshold Scale | - | phase_cc_interaction_0p5sd=0.5 | - | phase_cc_interaction_0p5sd=0.5 |
| Train Non-zero Activation | - | phase_cc_interaction_0p5sd: 67/1576 | - | phase_cc_interaction_0p5sd: 83/1576 |
| Test Non-zero Activation | - | phase_cc_interaction_0p5sd: 12/394 | - | phase_cc_interaction_0p5sd: 16/394 |

## Feature Lists

Logistic v1 features:
not available as named list in v1 cache artifacts (count only from cached model.pkl)

Phase NN v2 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel

Phase NN v3 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel, phase_cc_interaction_0p5sd

Phase NN v4 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel

Phase NN v5 model features:
net_fantasy6, net_disposal6, net_inexperience, net_team_won, net_team_margin, net_team_more_shots, net_team_shot_margin, net_advantage_count, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6, net_pressure_acts, net_tackles_d50, net_forced_turnovers, net_smothers, net_def_pressure_index, net_rebound_50s, net_effective_rebound_50s, net_transition_score_involvement, net_kickin_efficiency, net_forward_half_entries, net_chain_possessions, net_progressive_carries, net_score_launch_plays, net_disposal_efficiency, net_kicks_to_advantage, net_clangers_effective_disp_ratio, net_safe_handball_rate, net_role_usage_rate, net_position_adjusted_output, net_team_pressure_load, net_workload_adjusted_output, net_game_state_context, net_pressure_index, net_transition_index, net_progression_index, net_decision_quality_index, net_context_role_index, z_home_fantasy6, z_away_fantasy6, z_home_disposal6, z_away_disposal6, z_home_inexperience, z_away_inexperience, z_home_team_won, z_away_team_won, z_home_team_margin, z_away_team_margin, z_home_team_more_shots, z_away_team_more_shots, z_home_team_shot_margin, z_away_team_shot_margin, z_home_mg6, z_away_mg6, z_home_si6, z_away_si6, z_home_to6, z_away_to6, z_home_ed6, z_away_ed6, away_team_travel, phase_cc_interaction_0p5sd

Phase group assignments (saved model artifacts):

| Phase | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |
|---|---|---|---|---|
| contest | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 | net_disposal6, net_ed6, net_to6, net_cp6, net_cl6 |
| territory | net_mg6, net_i50_6, net_r50_6 | net_mg6, net_i50_6, net_r50_6 | net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency | net_mg6, net_i50_6, net_r50_6, net_effective_rebound_50s, net_kickin_efficiency |
| chance | net_si6, net_team_more_shots | net_si6, net_team_more_shots | net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions | net_si6, net_team_more_shots, net_transition_score_involvement, net_chain_possessions |
| finish | net_team_shot_margin, net_team_margin, net_fantasy6 | net_team_shot_margin, net_team_margin, net_fantasy6 | net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays | net_team_shot_margin, net_team_margin, net_fantasy6, net_score_launch_plays |
| context | net_team_won, net_inexperience, away_team_travel, net_advantage_count | net_team_won, net_inexperience, away_team_travel, net_advantage_count, phase_cc_interaction_0p5sd | net_team_won, net_inexperience, away_team_travel, net_advantage_count | net_team_won, net_inexperience, away_team_travel, net_advantage_count, phase_cc_interaction_0p5sd |

## Feature Glossary (Deduped, Alphabetical)

| Feature | Family | Definition | Calc (one-liner) | Present In Phase Variants |
|---|---|---|---|---|
| away_team_travel | binary/context | Binary travel context flag for away-side travel load. Source: AFL fixture context. | 1 if away side has travel disadvantage, else 0 | v2, v3, v4, v5 |
| net_advantage_count | net differential | Signed edge count across core matchup metrics; positive means home leads on more dimensions (with turnovers inverted so fewer turnovers is better). Source: model engineered. | sum(sign(net_m)) over selected metrics; for net_to6 use inverted sign | v2, v3, v4, v5 |
| net_chain_possessions | net differential | Ball-movement chain quality proxy from metres gained, disposal volume, and effective use. Source: model engineered. | 0.45*net_mg6 + 0.30*net_disposal6 + 0.25*net_ed6 | v2, v3, v4, v5 |
| net_cl6 | net differential | Home-minus-away differential of Clearances (CL). Source: AFL Tables + FootyWire. | net_cl6=cl6_home-cl6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_clangers_effective_disp_ratio | net differential | Clean-vs-risky use proxy: effective disposals against turnover/clanger pressure. Source: model engineered. | 0.60*net_ed6 - 0.40*net_to6 | v2, v3, v4, v5 |
| net_context_role_index | net differential | Top-level context/role summary index from role, output, pressure load, workload, and game-state proxies. Source: model engineered. | 0.20*net_role_usage_rate + 0.20*net_position_adjusted_output + 0.20*net_team_pressure_load + 0.20*net_workload_adjusted_output + 0.20*net_game_state_context | v2, v3, v4, v5 |
| net_cp6 | net differential | Home-minus-away differential of Contested possessions (CP). Source: AFL Tables + FootyWire. | net_cp6=cp6_home-cp6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_decision_quality_index | net differential | Top-level decision-making quality index from disposal-risk composite proxies. Source: model engineered. | 0.30*net_disposal_efficiency + 0.25*net_kicks_to_advantage + 0.25*net_clangers_effective_disp_ratio + 0.20*net_safe_handball_rate | v2, v3, v4, v5 |
| net_def_pressure_index | net differential | Aggregate defensive pressure index from pressure acts, d50 tackles, forced turnovers, and smothers. Source: model engineered. | 0.30*net_pressure_acts + 0.25*net_tackles_d50 + 0.25*net_forced_turnovers + 0.20*net_smothers | v2, v3, v4, v5 |
| net_disposal6 | net differential | Home-minus-away differential of Disposals (D = kicks + handballs). Source: AFL Tables + FootyWire. | net_disposal6=disposal6_home-disposal6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_disposal_efficiency | net differential | Decision quality proxy rewarding effective disposals and penalizing turnovers. Source: model engineered. | 0.70*net_ed6 - 0.30*net_to6 | v2, v3, v4, v5 |
| net_ed6 | net differential | Home-minus-away differential of Effective disposals (ED). Source: FootyWire advanced stats. | net_ed6=ed6_home-ed6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_effective_rebound_50s | net differential | Rebound quality proxy mixing rebound volume and effective disposal differential. Source: model engineered. | 0.65*net_r50_6 + 0.35*net_ed6 | v2, v3, v4, v5 |
| net_fantasy6 | net differential | Home-minus-away differential of AFL Fantasy score aggregate (AF). Source: AFL Tables + FootyWire. | net_fantasy6=fantasy6_home-fantasy6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_forced_turnovers | net differential | Proxy for pressure-generated forced turnovers; positive means home is forcing more opponent turnovers than it concedes (implemented by flipping the turnover differential sign). Source: model engineered. | -1.0*net_to6 | v2, v3, v4, v5 |
| net_forward_half_entries | net differential | Direct forward-entry pressure proxy via inside-50 differential. Source: model engineered. | net_i50_6 | v2, v3, v4, v5 |
| net_game_state_context | net differential | Game-state context proxy combining win/shot pressure with travel penalty. Source: model engineered. | 0.45*net_team_won + 0.35*net_team_shot_margin - 0.20*away_team_travel | v2, v3, v4, v5 |
| net_i50_6 | net differential | Home-minus-away differential of Inside 50s (I50). Source: AFL Tables + FootyWire. | net_i50_6=i50_6_home-i50_6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_inexperience | net differential | Home-minus-away differential of Average lineup inexperience proxy from games played. Source: model engineered. | net_inexperience=inexperience_home-inexperience_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_kickin_efficiency | net differential | Defensive restart efficiency proxy rewarding clean exits and penalizing turnovers. Source: model engineered. | 0.45*net_r50_6 + 0.35*net_ed6 - 0.20*net_to6 | v2, v3, v4, v5 |
| net_kicks_to_advantage | net differential | Field-position execution proxy combining effective use, metres gained, and score involvements. Source: model engineered. | 0.40*net_ed6 + 0.35*net_mg6 + 0.25*net_si6 | v2, v3, v4, v5 |
| net_mg6 | net differential | Home-minus-away differential of Metres gained (MG). Source: FootyWire advanced stats. | net_mg6=mg6_home-mg6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_position_adjusted_output | net differential | General output proxy combining disposal volume, effectiveness, and territory gain. Source: model engineered. | 0.45*net_disposal6 + 0.35*net_ed6 + 0.20*net_mg6 | v2, v3, v4, v5 |
| net_pressure_acts | net differential | Pressure proxy blending contested-possession and clearance differential. Source: model engineered. | 0.55*net_cp6 + 0.45*net_cl6 | v2, v3, v4, v5 |
| net_pressure_index | net differential | Top-level pressure summary index (alias of defensive pressure index). Source: model engineered. | = net_def_pressure_index | v2, v3, v4, v5 |
| net_progression_index | net differential | Top-level ball-progression summary index across entries, chains, carries, and launch plays. Source: model engineered. | 0.30*net_forward_half_entries + 0.25*net_chain_possessions + 0.25*net_progressive_carries + 0.20*net_score_launch_plays | v2, v3, v4, v5 |
| net_progressive_carries | net differential | Territory gain proxy emphasizing metres gained plus inside-50 progression. Source: model engineered. | 0.70*net_mg6 + 0.30*net_i50_6 | v2, v3, v4, v5 |
| net_r50_6 | net differential | Home-minus-away differential of Rebound 50s (R50). Source: AFL Tables + FootyWire. | net_r50_6=r50_6_home-r50_6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_rebound_50s | net differential | Direct rebound-50 differential proxy for defensive exits. Source: model engineered. | net_r50_6 | v2, v3, v4, v5 |
| net_role_usage_rate | net differential | Role execution proxy balancing advantage/win signals against lineup inexperience. Source: model engineered. | 0.50*net_advantage_count + 0.30*net_team_won - 0.20*net_inexperience | v2, v3, v4, v5 |
| net_safe_handball_rate | net differential | Low-risk possession retention proxy from disposal volume/effectiveness minus turnovers. Source: model engineered. | 0.40*net_disposal6 + 0.35*net_ed6 - 0.25*net_to6 | v2, v3, v4, v5 |
| net_score_launch_plays | net differential | Launch-to-score proxy combining score involvements with shot-margin pressure. Source: model engineered. | 0.60*net_si6 + 0.40*net_team_shot_margin | v2, v3, v4, v5 |
| net_si6 | net differential | Home-minus-away differential of Score involvements (SI). Source: FootyWire advanced stats. | net_si6=si6_home-si6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_smothers | net differential | Pressure-event proxy combining contest differential and overall advantage tilt. Source: model engineered. | 0.50*net_cp6 + 0.30*net_cl6 + 0.20*net_advantage_count | v2, v3, v4, v5 |
| net_tackles_d50 | net differential | Defensive-half pressure proxy emphasizing contest wins and rebounds. Source: model engineered. | 0.60*net_cp6 + 0.25*net_cl6 + 0.15*net_r50_6 | v2, v3, v4, v5 |
| net_team_margin | net differential | Home-minus-away differential of Exponentially weighted recent scoring margin (points for - points against). Source: AFL Tables match scoring. | net_team_margin=team_margin_home-team_margin_away; base team-outcome stat uses rolling window=20 with exponential decay=0.9 | v2, v3, v4, v5 |
| net_team_more_shots | net differential | Home-minus-away differential of Exponentially weighted recent scoring-shot advantage. Source: AFL Tables match scoring. | net_team_more_shots=team_more_shots_home-team_more_shots_away; base team-outcome stat uses rolling window=20 with exponential decay=0.9 | v2, v3, v4, v5 |
| net_team_pressure_load | net differential | Context-adjusted pressure load proxy with travel penalty. Source: model engineered. | 0.50*net_pressure_acts + 0.30*net_tackles_d50 - 0.20*away_team_travel | v2, v3, v4, v5 |
| net_team_shot_margin | net differential | Home-minus-away differential of Exponentially weighted recent scoring-shot margin. Source: AFL Tables match scoring. | net_team_shot_margin=team_shot_margin_home-team_shot_margin_away; base team-outcome stat uses rolling window=20 with exponential decay=0.9 | v2, v3, v4, v5 |
| net_team_won | net differential | Home-minus-away differential of Exponentially weighted recent win balance. Source: model engineered. | net_team_won=team_won_home-team_won_away; base team-outcome stat uses rolling window=20 with exponential decay=0.9 | v2, v3, v4, v5 |
| net_to6 | net differential | Home-minus-away differential of Turnovers (TO). Source: FootyWire advanced stats. | net_to6=to6_home-to6_away; base player stat uses rolling window=20 with historical shift(1) | v2, v3, v4, v5 |
| net_transition_index | net differential | Top-level transition summary index across rebound and restart quality proxies. Source: model engineered. | 0.35*net_rebound_50s + 0.25*net_effective_rebound_50s + 0.20*net_transition_score_involvement + 0.20*net_kickin_efficiency | v2, v3, v4, v5 |
| net_transition_score_involvement | net differential | Transition threat proxy combining score involvements and rebound differential. Source: model engineered. | 0.55*net_si6 + 0.45*net_r50_6 | v2, v3, v4, v5 |
| net_workload_adjusted_output | net differential | Context-adjusted performance output balancing wins/advantages vs inexperience. Source: model engineered. | 0.40*net_team_won + 0.35*net_advantage_count - 0.25*net_inexperience | v2, v3, v4, v5 |
| phase_cc_interaction_0p5sd | interaction | Chance-context interaction signal passed from baseline-model thresholds. Source: model engineered. | ternary signal in {-1,0,1} using chance/context threshold scale 0.5 | v3, v5 |
| z_away_disposal6 | team z-score | Away-team z-score of Disposals (D = kicks + handballs). Source: AFL Tables + FootyWire. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_ed6 | team z-score | Away-team z-score of Effective disposals (ED). Source: FootyWire advanced stats. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_fantasy6 | team z-score | Away-team z-score of AFL Fantasy score aggregate (AF). Source: AFL Tables + FootyWire. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_inexperience | team z-score | Away-team z-score of Average lineup inexperience proxy from games played. Source: model engineered. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_mg6 | team z-score | Away-team z-score of Metres gained (MG). Source: FootyWire advanced stats. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_si6 | team z-score | Away-team z-score of Score involvements (SI). Source: FootyWire advanced stats. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_team_margin | team z-score | Away-team z-score of Exponentially weighted recent scoring margin (points for - points against). Source: AFL Tables match scoring. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_team_more_shots | team z-score | Away-team z-score of Exponentially weighted recent scoring-shot advantage. Source: AFL Tables match scoring. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_team_shot_margin | team z-score | Away-team z-score of Exponentially weighted recent scoring-shot margin. Source: AFL Tables match scoring. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_team_won | team z-score | Away-team z-score of Exponentially weighted recent win balance. Source: model engineered. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_away_to6 | team z-score | Away-team z-score of Turnovers (TO). Source: FootyWire advanced stats. | z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_disposal6 | team z-score | Home-team z-score of Disposals (D = kicks + handballs). Source: AFL Tables + FootyWire. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_ed6 | team z-score | Home-team z-score of Effective disposals (ED). Source: FootyWire advanced stats. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_fantasy6 | team z-score | Home-team z-score of AFL Fantasy score aggregate (AF). Source: AFL Tables + FootyWire. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_inexperience | team z-score | Home-team z-score of Average lineup inexperience proxy from games played. Source: model engineered. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_mg6 | team z-score | Home-team z-score of Metres gained (MG). Source: FootyWire advanced stats. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_si6 | team z-score | Home-team z-score of Score involvements (SI). Source: FootyWire advanced stats. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_team_margin | team z-score | Home-team z-score of Exponentially weighted recent scoring margin (points for - points against). Source: AFL Tables match scoring. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_team_more_shots | team z-score | Home-team z-score of Exponentially weighted recent scoring-shot advantage. Source: AFL Tables match scoring. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_team_shot_margin | team z-score | Home-team z-score of Exponentially weighted recent scoring-shot margin. Source: AFL Tables match scoring. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_team_won | team z-score | Home-team z-score of Exponentially weighted recent win balance. Source: model engineered. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |
| z_home_to6 | team z-score | Home-team z-score of Turnovers (TO). Source: FootyWire advanced stats. | z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds | v2, v3, v4, v5 |

Notes:
- All Phase NN metrics/metadata are loaded from model cache under data/processed/<version>/ only.
- No Phase NN values are derived from prior markdown report files.
- Accuracy metrics are percentage values.
- Calibration values are from isotonic-calibrated outputs when available.
- Phase margin metrics are point-based and not available for logistic v1.
- When fold-level Phase NN CV metrics are absent in cached metrics JSON, CV rows use source-aware bootstrap from cached checkpoints.

## Glossary

| Term | Definition |
|---|---|
| CV | Cross-validation; reported directly from cached metrics or bootstrap fallback when missing. |
| Feature Counts | Count of modeled features and their composition. |
| Interaction Signal | Whether the explicit phase interaction feature is active for that model version. |
| Test Accuracy | Share of correctly predicted outcomes on the held-out test split, reported in percent (%). |
| Test Log Loss | Average probabilistic cross-entropy error on the test split, unitless on log scale. |
| Top 10% Accuracy | Accuracy on the 10% most confident predictions only, reported in percent (%). |
| Top 30% Accuracy | Accuracy on the 30% most confident predictions only, reported in percent (%). |
| Train Accuracy | Share of correctly predicted outcomes on the training split, reported in percent (%). |
| Train Log Loss | Average probabilistic cross-entropy error on the training split, unitless on log scale. |

