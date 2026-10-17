# Phase Feature Exploration Report

Generated: 2026-10-05 02:05:11
Plan: docs/phase_feature_exploration_plan.md

## Stage 1: Feature Screening

| Family | Feature | Missing | Modern Coverage | Std | Max |corr| vs base | Recommend |
|---|---|---:|---:|---:|---:|---:|
| context_role | away_team_travel | 0.000 | 1.000 | 0.4318 | 0.038 | yes |
| context_role | net_advantage_count | 0.000 | 1.000 | 1.0003 | 0.755 | yes |
| context_role | net_game_state_context | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| context_role | net_inexperience | 0.000 | 1.000 | 1.0003 | 0.782 | yes |
| context_role | net_position_adjusted_output | 0.000 | 1.000 | 1.0003 | 0.977 | yes |
| context_role | net_role_usage_rate | 0.000 | 1.000 | 1.0003 | 0.979 | yes |
| context_role | net_team_pressure_load | 0.000 | 1.000 | 1.0003 | 0.933 | yes |
| context_role | net_team_won | 0.000 | 1.000 | 1.0003 | 0.897 | yes |
| context_role | net_workload_adjusted_output | 0.000 | 1.000 | 1.0003 | 0.952 | yes |
| decision_quality | net_clangers_effective_disp_ratio | 0.000 | 1.000 | 1.0003 | 0.990 | yes |
| decision_quality | net_disposal6 | 0.000 | 1.000 | 1.0003 | 0.979 | yes |
| decision_quality | net_disposal_efficiency | 0.000 | 1.000 | 1.0003 | 0.996 | yes |
| decision_quality | net_ed6 | 0.000 | 1.000 | 1.0003 | 0.746 | yes |
| decision_quality | net_kicks_to_advantage | 0.000 | 1.000 | 1.0003 | 0.999 | yes |
| decision_quality | net_safe_handball_rate | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| decision_quality | net_team_won | 0.000 | 1.000 | 1.0003 | 0.897 | yes |
| decision_quality | net_to6 | 0.000 | 1.000 | 1.0003 | 0.556 | yes |
| pressure | net_advantage_count | 0.000 | 1.000 | 1.0003 | 0.755 | yes |
| pressure | net_cl6 | 0.000 | 1.000 | 1.0003 | 0.655 | yes |
| pressure | net_cp6 | 0.000 | 1.000 | 1.0003 | 0.655 | yes |
| pressure | net_def_pressure_index | 0.000 | 1.000 | 1.0003 | 0.928 | yes |
| pressure | net_forced_turnovers | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| pressure | net_pressure_acts | 0.000 | 1.000 | 1.0003 | 0.973 | yes |
| pressure | net_smothers | 0.000 | 1.000 | 1.0003 | 0.991 | yes |
| pressure | net_tackles_d50 | 0.000 | 1.000 | 1.0003 | 0.987 | yes |
| pressure | net_to6 | 0.000 | 1.000 | 1.0003 | 0.556 | yes |
| progression | net_chain_possessions | 0.000 | 1.000 | 1.0003 | 0.890 | yes |
| progression | net_forward_half_entries | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| progression | net_i50_6 | 0.000 | 1.000 | 1.0003 | 0.697 | yes |
| progression | net_mg6 | 0.000 | 1.000 | 1.0003 | 0.655 | yes |
| progression | net_progressive_carries | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| progression | net_score_launch_plays | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| progression | net_si6 | 0.000 | 1.000 | 1.0003 | 0.736 | yes |
| progression | net_team_shot_margin | 0.000 | 1.000 | 1.0003 | 0.956 | yes |
| transition | net_effective_rebound_50s | 0.000 | 1.000 | 1.0003 | 0.944 | yes |
| transition | net_i50_6 | 0.000 | 1.000 | 1.0003 | 0.697 | yes |
| transition | net_kickin_efficiency | 0.000 | 1.000 | 1.0003 | 0.971 | yes |
| transition | net_mg6 | 0.000 | 1.000 | 1.0003 | 0.655 | yes |
| transition | net_r50_6 | 0.000 | 1.000 | 1.0003 | 0.318 | yes |
| transition | net_rebound_50s | 0.000 | 1.000 | 1.0003 | 1.000 | yes |
| transition | net_team_more_shots | 0.000 | 1.000 | 1.0003 | 0.913 | yes |
| transition | net_transition_score_involvement | 0.000 | 1.000 | 1.0003 | 0.954 | yes |

## Stage 2: Single-Family Add-On Tests

| Variant | Test Log Loss | Test Accuracy | Top 30% Acc | Iso ECE |
|---|---:|---:|---:|---:|
| baseline | 0.6244 | 64.21% | 75.21% | 0.0000 |
| pressure | 0.6245 | 65.74% | 77.78% | 0.0000 |
| transition | 0.6166 | 64.47% | 77.78% | 0.0000 |
| progression | 0.6214 | 64.47% | 77.78% | 0.0000 |

## Stage 3: Composite Add-On

| Variant | Test Log Loss | Test Accuracy | Top 30% Acc | Iso ECE |
|---|---:|---:|---:|---:|
| composite (transition+progression) | 0.6185 | 63.96% | 78.63% | 0.0000 |

## Stage 4: Hard Decision Gate

| Family | Δ Test LogLoss | Δ Test Accuracy (pp) | Δ Top30 | Δ Iso ECE | Keep |
|---|---:|---:|---:|---:|---:|
| pressure | +0.0000 | +1.52 | +2.56 | -0.0000 | no |
| transition | -0.0079 | +0.25 | +2.56 | -0.0000 | yes |
| progression | -0.0030 | +0.25 | +2.56 | -0.0000 | yes |

Retained families:
- transition, progression

Artifacts:
- reports/phase_feature_exploration_results_(10-26).json
- reports/phase_feature_exploration_report_(10-26).md

