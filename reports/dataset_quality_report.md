# Dataset Quality Report

## Executive Summary

- Raw player rows: 711011
- Raw match rows: 17056
- Processed player rows: 154266
- Processed match rows: 2270
- Processed feature rows: 2270

## Raw Dataset Summary

### raw_player_summary
- exists: True
- rows: 711011
- columns: 44
- completeness: 31.52%

### raw_match_summary
- exists: True
- rows: 17056
- columns: 23
- completeness: 96.13%

## Processed Dataset Summary

### pldf_processed
- exists: True
- rows: 154266
- columns: 54
- completeness: 74.97%

### mdf_processed
- exists: True
- rows: 2270
- columns: 29
- completeness: 97.63%

### ydf
- exists: True
- rows: 2270
- columns: 6
- completeness: 99.97%

### ldf_processed
- exists: True
- rows: 436
- columns: 10
- completeness: 100.0%

### xdf
- exists: True
- rows: 2270
- columns: 79
- completeness: 99.92%

## Column-wise Dataset Tables

Each table shows per-column counts for non-null, non-compliant, null, and zero values.

### raw_player_csvs
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 697640 | 0 | 13371 | 0 |
| year | float64 | 697640 | 0 | 13371 | 0 |
| games_played | object | 697640 | 7560 | 13371 | 0 |
| opponent | object | 697640 | 0 | 13371 | 0 |
| round | object | 697625 | 29934 | 13386 | 0 |
| result | object | 697640 | 0 | 13371 | 0 |
| jersey_num | float64 | 653612 | 0 | 57399 | 0 |
| kicks | float64 | 442553 | 0 | 268458 | 11 |
| marks | float64 | 414410 | 0 | 296601 | 109 |
| handballs | float64 | 422024 | 0 | 288987 | 22 |
| disposals | float64 | 444945 | 0 | 266066 | 0 |
| goals | float64 | 231580 | 0 | 479431 | 1183 |
| behinds | float64 | 145258 | 0 | 565753 | 1243 |
| hit_outs | float64 | 78883 | 0 | 632128 | 1524 |
| tackles | float64 | 265026 | 0 | 445985 | 256 |
| rebound_50s | float64 | 161682 | 0 | 549329 | 629 |
| inside_50s | float64 | 207608 | 0 | 503403 | 312 |
| clearances | float64 | 152088 | 0 | 558923 | 786 |
| clangers | float64 | 210752 | 0 | 500259 | 185 |
| free_kicks_for | float64 | 276630 | 0 | 434381 | 764 |
| free_kicks_against | float64 | 279390 | 0 | 431621 | 841 |
| brownlow_votes | float64 | 25779 | 0 | 685232 | 1669 |
| contested_possessions | float64 | 241785 | 0 | 469226 | 36 |
| uncontested_possessions | float64 | 244244 | 0 | 466767 | 5 |
| contested_marks | float64 | 82595 | 0 | 628416 | 1302 |
| marks_inside_50 | float64 | 79571 | 0 | 631440 | 1208 |
| one_percenters | float64 | 184393 | 0 | 526618 | 547 |
| bounces | float64 | 60042 | 0 | 650969 | 1310 |
| goal_assist | float64 | 64145 | 0 | 646866 | 1191 |
| percentage_of_game_played | float64 | 213893 | 0 | 497118 | 0 |
| first_name | object | 13371 | 0 | 697640 | 0 |
| last_name | object | 13371 | 0 | 697640 | 0 |
| born_date | object | 13371 | 0 | 697640 | 0 |
| debut_date | object | 13371 | 0 | 697640 | 0 |
| height | float64 | 13371 | 0 | 697640 | 0 |
| weight | float64 | 13371 | 0 | 697640 | 1579 |
| effective_disposals | float64 | 1645 | 0 | 709366 | 2 |
| disposal_efficiency | float64 | 1645 | 0 | 709366 | 2 |
| score_involvements | float64 | 1645 | 0 | 709366 | 79 |
| metres_gained | float64 | 1645 | 0 | 709366 | 2 |
| turnovers | float64 | 1645 | 0 | 709366 | 147 |
| intercepts | float64 | 1645 | 0 | 709366 | 239 |
| tackles_inside_50 | float64 | 1645 | 0 | 709366 | 1144 |
| supercoach_score | float64 | 1645 | 0 | 709366 | 1 |

Anomalies: high null (>20%): kicks, marks, handballs, disposals, goals, behinds, hit_outs, tackles, rebound_50s, inside_50s, clearances, clangers, free_kicks_for, free_kicks_against, brownlow_votes, contested_possessions, uncontested_possessions, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist, percentage_of_game_played, first_name, last_name, born_date, debut_date, height, weight, effective_disposals, disposal_efficiency, score_involvements, metres_gained, turnovers, intercepts, tackles_inside_50, supercoach_score; non-compliant values: games_played (7560), round (29934).

### raw_match_csvs
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | object | 17056 | 729 | 0 | 0 |
| venue | object | 17056 | 0 | 0 | 0 |
| date | object | 17056 | 0 | 0 | 0 |
| year | int64 | 17056 | 0 | 0 | 0 |
| attendance | object | 1945 | 0 | 15111 | 0 |
| team_1_team_name | object | 17053 | 0 | 3 | 0 |
| team_1_q1_goals | float64 | 17053 | 0 | 3 | 1047 |
| team_1_q1_behinds | float64 | 17053 | 0 | 3 | 1004 |
| team_1_q2_goals | float64 | 17053 | 0 | 3 | 100 |
| team_1_q2_behinds | float64 | 17053 | 0 | 3 | 65 |
| team_1_q3_goals | float64 | 17053 | 0 | 3 | 18 |
| team_1_q3_behinds | float64 | 17053 | 0 | 3 | 11 |
| team_1_final_goals | float64 | 17053 | 0 | 3 | 8 |
| team_1_final_behinds | float64 | 17053 | 0 | 3 | 1 |
| team_2_team_name | object | 17053 | 0 | 3 | 0 |
| team_2_q1_goals | float64 | 17053 | 0 | 3 | 1365 |
| team_2_q1_behinds | float64 | 17053 | 0 | 3 | 1221 |
| team_2_q2_goals | float64 | 17053 | 0 | 3 | 159 |
| team_2_q2_behinds | float64 | 17053 | 0 | 3 | 100 |
| team_2_q3_goals | float64 | 17053 | 0 | 3 | 44 |
| team_2_q3_behinds | float64 | 17053 | 0 | 3 | 15 |
| team_2_final_goals | float64 | 17053 | 0 | 3 | 16 |
| team_2_final_behinds | float64 | 17053 | 0 | 3 | 4 |

Anomalies: high null (>20%): attendance; non-compliant values: round_num (729).

### pldf_processed
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 154266 | 0 | 0 | 0 |
| year | Int64 | 154266 | 0 | 0 | 0 |
| games_played | Int64 | 154266 | 0 | 0 | 0 |
| opponent | object | 154266 | 0 | 0 | 0 |
| round | float64 | 154251 | 0 | 15 | 34 |
| result | object | 154266 | 0 | 0 | 0 |
| jersey_num | Int64 | 152597 | 0 | 1669 | 0 |
| kicks | Int64 | 152988 | 0 | 1278 | 11 |
| marks | Int64 | 146383 | 0 | 7883 | 109 |
| handballs | Int64 | 151184 | 0 | 3082 | 22 |
| disposals | Int64 | 153651 | 0 | 615 | 0 |
| goals | Int64 | 54699 | 0 | 99567 | 1183 |
| behinds | Int64 | 46550 | 0 | 107716 | 1243 |
| hit_outs | Int64 | 23084 | 0 | 131182 | 1524 |
| tackles | Int64 | 135102 | 0 | 19164 | 256 |
| rebound_50s | Int64 | 99247 | 0 | 55019 | 629 |
| inside_50s | Int64 | 127306 | 0 | 26960 | 312 |
| clearances | Int64 | 90410 | 0 | 63856 | 786 |
| clangers | Int64 | 134408 | 0 | 19858 | 185 |
| free_kicks_for | Int64 | 84146 | 0 | 70120 | 764 |
| free_kicks_against | Int64 | 83883 | 0 | 70383 | 841 |
| brownlow_votes | Int64 | 12010 | 0 | 142256 | 1669 |
| contested_possessions | Int64 | 151454 | 0 | 2812 | 36 |
| uncontested_possessions | Int64 | 152886 | 0 | 1380 | 5 |
| contested_marks | Int64 | 50656 | 0 | 103610 | 1302 |
| marks_inside_50 | Int64 | 49216 | 0 | 105050 | 1208 |
| one_percenters | Int64 | 116348 | 0 | 37918 | 547 |
| bounces | Int64 | 33018 | 0 | 121248 | 1310 |
| goal_assist | Int64 | 47146 | 0 | 107120 | 1191 |
| percentage_of_game_played | Int64 | 153432 | 0 | 834 | 0 |
| player_id | object | 154266 | 0 | 0 | 0 |
| player_name | object | 154266 | 0 | 0 | 0 |
| effective_disposals | float64 | 87219 | 0 | 67047 | 120 |
| disposal_efficiency | float64 | 87219 | 0 | 67047 | 120 |
| score_involvements | float64 | 87219 | 0 | 67047 | 4377 |
| metres_gained | float64 | 87219 | 0 | 67047 | 138 |
| turnovers | float64 | 87219 | 0 | 67047 | 6191 |
| intercepts | float64 | 87219 | 0 | 67047 | 11973 |
| tackles_inside_50 | float64 | 87219 | 0 | 67047 | 59200 |
| supercoach_score | float64 | 87219 | 0 | 67047 | 23 |
| rid_c | Float64 | 154251 | 0 | 15 | 0 |
| rid | Int64 | 154251 | 0 | 15 | 0 |
| fantasy_score | float64 | 154266 | 0 | 0 | 401 |
| inexperience | Int64 | 154266 | 0 | 0 | 96273 |
| fantasy6 | float64 | 152550 | 0 | 1716 | 8 |
| disposal6 | float64 | 152535 | 0 | 1731 | 0 |
| mg6 | float64 | 97401 | 0 | 56865 | 6 |
| si6 | float64 | 97401 | 0 | 56865 | 139 |
| to6 | float64 | 97401 | 0 | 56865 | 253 |
| ed6 | float64 | 97401 | 0 | 56865 | 5 |
| cp6 | float64 | 152437 | 0 | 1829 | 3 |
| cl6 | float64 | 148317 | 0 | 5949 | 194 |
| i50_6 | float64 | 151818 | 0 | 2448 | 40 |
| r50_6 | float64 | 147565 | 0 | 6701 | 199 |

Anomalies: high null (>20%): goals, behinds, hit_outs, rebound_50s, clearances, free_kicks_for, free_kicks_against, brownlow_votes, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist, effective_disposals, disposal_efficiency, score_involvements, metres_gained, turnovers, intercepts, tackles_inside_50, supercoach_score, mg6, si6, to6, ed6.

### pldf_model_window
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 104122 | 0 | 0 | 0 |
| year | Int64 | 104122 | 0 | 0 | 0 |
| games_played | Int64 | 104122 | 0 | 0 | 0 |
| opponent | object | 104122 | 0 | 0 | 0 |
| round | float64 | 104107 | 0 | 15 | 34 |
| result | object | 104122 | 0 | 0 | 0 |
| jersey_num | Int64 | 102453 | 0 | 1669 | 0 |
| kicks | Int64 | 103159 | 0 | 963 | 11 |
| marks | Int64 | 98482 | 0 | 5640 | 109 |
| handballs | Int64 | 101800 | 0 | 2322 | 22 |
| disposals | Int64 | 103572 | 0 | 550 | 0 |
| goals | Int64 | 35679 | 0 | 68443 | 1183 |
| behinds | Int64 | 30602 | 0 | 73520 | 1243 |
| hit_outs | Int64 | 13492 | 0 | 90630 | 1524 |
| tackles | Int64 | 90438 | 0 | 13684 | 256 |
| rebound_50s | Int64 | 66612 | 0 | 37510 | 629 |
| inside_50s | Int64 | 85625 | 0 | 18497 | 312 |
| clearances | Int64 | 58909 | 0 | 45213 | 786 |
| clangers | Int64 | 92092 | 0 | 12030 | 185 |
| free_kicks_for | Int64 | 56839 | 0 | 47283 | 764 |
| free_kicks_against | Int64 | 56913 | 0 | 47209 | 841 |
| brownlow_votes | Int64 | 8177 | 0 | 95945 | 1669 |
| contested_possessions | Int64 | 102037 | 0 | 2085 | 36 |
| uncontested_possessions | Int64 | 103078 | 0 | 1044 | 5 |
| contested_marks | Int64 | 33559 | 0 | 70563 | 1302 |
| marks_inside_50 | Int64 | 32842 | 0 | 71280 | 1208 |
| one_percenters | Int64 | 77591 | 0 | 26531 | 547 |
| bounces | Int64 | 18591 | 0 | 85531 | 1310 |
| goal_assist | Int64 | 31309 | 0 | 72813 | 1191 |
| percentage_of_game_played | Int64 | 103722 | 0 | 400 | 0 |
| player_id | object | 104122 | 0 | 0 | 0 |
| player_name | object | 104122 | 0 | 0 | 0 |
| effective_disposals | float64 | 87219 | 0 | 16903 | 120 |
| disposal_efficiency | float64 | 87219 | 0 | 16903 | 120 |
| score_involvements | float64 | 87219 | 0 | 16903 | 4377 |
| metres_gained | float64 | 87219 | 0 | 16903 | 138 |
| turnovers | float64 | 87219 | 0 | 16903 | 6191 |
| intercepts | float64 | 87219 | 0 | 16903 | 11973 |
| tackles_inside_50 | float64 | 87219 | 0 | 16903 | 59200 |
| supercoach_score | float64 | 87219 | 0 | 16903 | 23 |
| rid_c | Float64 | 104107 | 0 | 15 | 0 |
| rid | Int64 | 104107 | 0 | 15 | 0 |
| fantasy_score | float64 | 104122 | 0 | 0 | 400 |
| inexperience | Int64 | 104122 | 0 | 0 | 68643 |
| fantasy6 | float64 | 103018 | 0 | 1104 | 8 |
| disposal6 | float64 | 103007 | 0 | 1115 | 0 |
| mg6 | float64 | 97401 | 0 | 6721 | 6 |
| si6 | float64 | 97401 | 0 | 6721 | 139 |
| to6 | float64 | 97401 | 0 | 6721 | 253 |
| ed6 | float64 | 97401 | 0 | 6721 | 5 |
| cp6 | float64 | 102973 | 0 | 1149 | 3 |
| cl6 | float64 | 99911 | 0 | 4211 | 194 |
| i50_6 | float64 | 102620 | 0 | 1502 | 40 |
| r50_6 | float64 | 99692 | 0 | 4430 | 199 |

Anomalies: high null (>20%): goals, behinds, hit_outs, rebound_50s, clearances, free_kicks_for, free_kicks_against, brownlow_votes, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist.

### mdf_processed
#### Table 1
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | Int64 | 2270 | 0 | 0 | 0 |
| venue | object | 2270 | 0 | 0 | 0 |
| date | datetime64[ns] | 2270 | 0 | 0 | 0 |
| year | Int64 | 2270 | 0 | 0 | 0 |
| attendance | Int64 | 730 | 0 | 1540 | 0 |
| team_1_team_name | object | 2269 | 0 | 1 | 0 |
| team_1_q1_goals | Int64 | 2269 | 0 | 1 | 102 |
| team_1_q1_behinds | Int64 | 2269 | 0 | 1 | 142 |
| team_1_q2_goals | Int64 | 2269 | 0 | 1 | 9 |
| team_1_q2_behinds | Int64 | 2269 | 0 | 1 | 11 |
| team_1_q3_goals | Int64 | 2269 | 0 | 1 | 0 |
| team_1_q3_behinds | Int64 | 2269 | 0 | 1 | 0 |

Anomalies: high null (>20%): attendance.

#### Table 2
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team_1_final_goals | Int64 | 2269 | 0 | 1 | 0 |
| team_1_final_behinds | Int64 | 2269 | 0 | 1 | 0 |
| team_2_team_name | object | 2269 | 0 | 1 | 0 |
| team_2_q1_goals | Int64 | 2269 | 0 | 1 | 140 |
| team_2_q1_behinds | Int64 | 2269 | 0 | 1 | 203 |
| team_2_q2_goals | Int64 | 2269 | 0 | 1 | 7 |
| team_2_q2_behinds | Int64 | 2269 | 0 | 1 | 23 |
| team_2_q3_goals | Int64 | 2269 | 0 | 1 | 0 |
| team_2_q3_behinds | Int64 | 2269 | 0 | 1 | 0 |
| team_2_final_goals | Int64 | 2269 | 0 | 1 | 0 |
| team_2_final_behinds | Int64 | 2269 | 0 | 1 | 0 |
| rid_c | int64 | 2270 | 0 | 0 | 0 |

Anomalies: no major gaps detected in this table chunk.

#### Table 3
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 2270 | 0 | 0 | 0 |
| game_num | int64 | 2270 | 0 | 0 | 0 |
| mid_c | int64 | 2270 | 0 | 0 | 0 |
| mid | int64 | 2270 | 0 | 0 | 0 |
| away_team_travel | bool | 2270 | 0 | 0 | 575 |

Anomalies: no major gaps detected in this table chunk.

### mdf_model_window
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | Int64 | 1970 | 0 | 0 | 0 |
| venue | object | 1970 | 0 | 0 | 0 |
| date | datetime64[ns] | 1970 | 0 | 0 | 0 |
| year | Int64 | 1970 | 0 | 0 | 0 |
| attendance | Int64 | 642 | 0 | 1328 | 0 |
| team_1_team_name | object | 1969 | 0 | 1 | 0 |
| team_1_q1_goals | Int64 | 1969 | 0 | 1 | 94 |
| team_1_q1_behinds | Int64 | 1969 | 0 | 1 | 128 |
| team_1_q2_goals | Int64 | 1969 | 0 | 1 | 8 |
| team_1_q2_behinds | Int64 | 1969 | 0 | 1 | 10 |
| team_1_q3_goals | Int64 | 1969 | 0 | 1 | 0 |
| team_1_q3_behinds | Int64 | 1969 | 0 | 1 | 0 |
| team_1_final_goals | Int64 | 1969 | 0 | 1 | 0 |
| team_1_final_behinds | Int64 | 1969 | 0 | 1 | 0 |
| team_2_team_name | object | 1969 | 0 | 1 | 0 |
| team_2_q1_goals | Int64 | 1969 | 0 | 1 | 125 |
| team_2_q1_behinds | Int64 | 1969 | 0 | 1 | 178 |
| team_2_q2_goals | Int64 | 1969 | 0 | 1 | 5 |
| team_2_q2_behinds | Int64 | 1969 | 0 | 1 | 20 |
| team_2_q3_goals | Int64 | 1969 | 0 | 1 | 0 |
| team_2_q3_behinds | Int64 | 1969 | 0 | 1 | 0 |
| team_2_final_goals | Int64 | 1969 | 0 | 1 | 0 |
| team_2_final_behinds | Int64 | 1969 | 0 | 1 | 0 |
| rid_c | int64 | 1970 | 0 | 0 | 0 |
| rid | Int64 | 1970 | 0 | 0 | 0 |
| game_num | int64 | 1970 | 0 | 0 | 0 |
| mid_c | int64 | 1970 | 0 | 0 | 0 |
| mid | int64 | 1970 | 0 | 0 | 0 |
| away_team_travel | bool | 1970 | 0 | 0 | 488 |

Anomalies: high null (>20%): attendance.

### ydf
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 2270 | 0 | 0 | 0 |
| mid | int64 | 2270 | 0 | 0 | 0 |
| home_team_won | boolean | 2269 | 0 | 1 | 978 |
| home_team_margin | Int64 | 2269 | 0 | 1 | 19 |
| home_team_more_shots | boolean | 2269 | 0 | 1 | 1017 |
| home_team_shot_margin | Int64 | 2269 | 0 | 1 | 105 |

Anomalies: no major gaps detected in this table chunk.

### ydf_model_window
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 1970 | 0 | 0 | 0 |
| mid | int64 | 1970 | 0 | 0 | 0 |
| home_team_won | boolean | 1969 | 0 | 1 | 856 |
| home_team_margin | Int64 | 1969 | 0 | 1 | 19 |
| home_team_more_shots | boolean | 1969 | 0 | 1 | 880 |
| home_team_shot_margin | Int64 | 1969 | 0 | 1 | 93 |

Anomalies: no major gaps detected in this table chunk.

### ldf_processed
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| year | int64 | 436 | 0 | 0 | 0 |
| date | datetime64[ns] | 436 | 0 | 0 | 0 |
| round_num | int64 | 436 | 0 | 0 | 0 |
| team_name | object | 436 | 0 | 0 | 0 |
| players | object | 436 | 0 | 0 | 0 |
| rid_c | int64 | 436 | 0 | 0 | 0 |
| rid | Int64 | 436 | 0 | 0 | 0 |
| lineup_num | int64 | 436 | 0 | 0 | 0 |
| lid_c | int64 | 436 | 0 | 0 | 0 |
| lid | int64 | 436 | 0 | 0 | 0 |

Anomalies: no major gaps detected in this table chunk.

### xdf
#### Table 1
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | int64 | 2270 | 0 | 0 | 0 |
| mid | int64 | 2270 | 0 | 0 | 0 |
| net_fantasy6 | float64 | 2269 | 0 | 1 | 0 |
| net_disposal6 | float64 | 2269 | 0 | 1 | 2 |
| net_inexperience | Float64 | 2269 | 0 | 1 | 8 |
| net_team_won | float64 | 2270 | 0 | 0 | 13 |
| net_team_margin | float64 | 2270 | 0 | 0 | 10 |
| net_team_more_shots | float64 | 2270 | 0 | 0 | 20 |
| net_team_shot_margin | float64 | 2270 | 0 | 0 | 10 |
| net_mg6 | float64 | 2260 | 0 | 10 | 0 |
| net_si6 | float64 | 2260 | 0 | 10 | 0 |
| net_to6 | float64 | 2260 | 0 | 10 | 1 |

Anomalies: no major gaps detected in this table chunk.

#### Table 2
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| net_ed6 | float64 | 2260 | 0 | 10 | 0 |
| net_cp6 | float64 | 2269 | 0 | 1 | 0 |
| net_cl6 | float64 | 2269 | 0 | 1 | 0 |
| net_i50_6 | float64 | 2269 | 0 | 1 | 0 |
| net_r50_6 | float64 | 2269 | 0 | 1 | 0 |
| net_advantage_count | int64 | 2270 | 0 | 0 | 180 |
| fantasy6_home | float64 | 2269 | 0 | 1 | 0 |
| fantasy6_away | float64 | 2269 | 0 | 1 | 0 |
| disposal6_home | float64 | 2269 | 0 | 1 | 0 |
| disposal6_away | float64 | 2269 | 0 | 1 | 0 |
| inexperience_home | Float64 | 2269 | 0 | 1 | 0 |
| inexperience_away | Float64 | 2269 | 0 | 1 | 0 |

Anomalies: no major gaps detected in this table chunk.

#### Table 3
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team_won_home | float64 | 2270 | 0 | 0 | 27 |
| team_won_away | float64 | 2270 | 0 | 0 | 18 |
| team_margin_home | float64 | 2270 | 0 | 0 | 10 |
| team_margin_away | float64 | 2270 | 0 | 0 | 10 |
| team_more_shots_home | float64 | 2270 | 0 | 0 | 31 |
| team_more_shots_away | float64 | 2270 | 0 | 0 | 29 |
| team_shot_margin_home | float64 | 2270 | 0 | 0 | 12 |
| team_shot_margin_away | float64 | 2270 | 0 | 0 | 12 |
| mg6_home | float64 | 2260 | 0 | 10 | 0 |
| mg6_away | float64 | 2260 | 0 | 10 | 0 |
| si6_home | float64 | 2260 | 0 | 10 | 0 |
| si6_away | float64 | 2260 | 0 | 10 | 0 |

Anomalies: no major gaps detected in this table chunk.

#### Table 4
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| to6_home | float64 | 2260 | 0 | 10 | 0 |
| to6_away | float64 | 2260 | 0 | 10 | 0 |
| ed6_home | float64 | 2260 | 0 | 10 | 0 |
| ed6_away | float64 | 2260 | 0 | 10 | 0 |
| cp6_home | float64 | 2269 | 0 | 1 | 0 |
| cp6_away | float64 | 2269 | 0 | 1 | 0 |
| cl6_home | float64 | 2269 | 0 | 1 | 0 |
| cl6_away | float64 | 2269 | 0 | 1 | 0 |
| i50_6_home | float64 | 2269 | 0 | 1 | 0 |
| i50_6_away | float64 | 2269 | 0 | 1 | 0 |
| r50_6_home | float64 | 2269 | 0 | 1 | 0 |
| r50_6_away | float64 | 2269 | 0 | 1 | 0 |

Anomalies: no major gaps detected in this table chunk.

#### Table 5
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| away_team_travel | bool | 2270 | 0 | 0 | 575 |
| z_home_fantasy6 | float64 | 2270 | 0 | 0 | 6 |
| z_away_fantasy6 | float64 | 2270 | 0 | 0 | 6 |
| z_home_disposal6 | float64 | 2270 | 0 | 0 | 6 |
| z_away_disposal6 | float64 | 2270 | 0 | 0 | 6 |
| z_home_inexperience | float64 | 2270 | 0 | 0 | 6 |
| z_away_inexperience | float64 | 2270 | 0 | 0 | 6 |
| z_home_team_won | float64 | 2270 | 0 | 0 | 10 |
| z_away_team_won | float64 | 2270 | 0 | 0 | 10 |
| z_home_team_margin | float64 | 2270 | 0 | 0 | 10 |
| z_away_team_margin | float64 | 2270 | 0 | 0 | 10 |
| z_home_team_more_shots | float64 | 2270 | 0 | 0 | 10 |

Anomalies: no major gaps detected in this table chunk.

#### Table 6
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| z_away_team_more_shots | float64 | 2270 | 0 | 0 | 10 |
| z_home_team_shot_margin | float64 | 2270 | 0 | 0 | 10 |
| z_away_team_shot_margin | float64 | 2270 | 0 | 0 | 10 |
| z_home_mg6 | float64 | 2270 | 0 | 0 | 15 |
| z_away_mg6 | float64 | 2270 | 0 | 0 | 15 |
| z_home_si6 | float64 | 2270 | 0 | 0 | 15 |
| z_away_si6 | float64 | 2270 | 0 | 0 | 15 |
| z_home_to6 | float64 | 2270 | 0 | 0 | 15 |
| z_away_to6 | float64 | 2270 | 0 | 0 | 15 |
| z_home_ed6 | float64 | 2270 | 0 | 0 | 15 |
| z_away_ed6 | float64 | 2270 | 0 | 0 | 15 |
| z_home_cp6 | float64 | 2270 | 0 | 0 | 6 |

Anomalies: no major gaps detected in this table chunk.

#### Table 7
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| z_away_cp6 | float64 | 2270 | 0 | 0 | 6 |
| z_home_cl6 | float64 | 2270 | 0 | 0 | 6 |
| z_away_cl6 | float64 | 2270 | 0 | 0 | 6 |
| z_home_i50_6 | float64 | 2270 | 0 | 0 | 6 |
| z_away_i50_6 | float64 | 2270 | 0 | 0 | 6 |
| z_home_r50_6 | float64 | 2270 | 0 | 0 | 6 |
| z_away_r50_6 | float64 | 2270 | 0 | 0 | 6 |

Anomalies: no major gaps detected in this table chunk.

### xdf_model_window
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | int64 | 1970 | 0 | 0 | 0 |
| mid | int64 | 1970 | 0 | 0 | 0 |
| net_fantasy6 | float64 | 1969 | 0 | 1 | 0 |
| net_disposal6 | float64 | 1969 | 0 | 1 | 2 |
| net_inexperience | Float64 | 1969 | 0 | 1 | 7 |
| net_team_won | float64 | 1970 | 0 | 0 | 1 |
| net_team_margin | float64 | 1970 | 0 | 0 | 1 |
| net_team_more_shots | float64 | 1970 | 0 | 0 | 2 |
| net_team_shot_margin | float64 | 1970 | 0 | 0 | 1 |
| net_mg6 | float64 | 1969 | 0 | 1 | 0 |
| net_si6 | float64 | 1969 | 0 | 1 | 0 |
| net_to6 | float64 | 1969 | 0 | 1 | 1 |
| net_ed6 | float64 | 1969 | 0 | 1 | 0 |
| net_cp6 | float64 | 1969 | 0 | 1 | 0 |
| net_cl6 | float64 | 1969 | 0 | 1 | 0 |
| net_i50_6 | float64 | 1969 | 0 | 1 | 0 |
| net_r50_6 | float64 | 1969 | 0 | 1 | 0 |
| net_advantage_count | int64 | 1970 | 0 | 0 | 164 |
| fantasy6_home | float64 | 1969 | 0 | 1 | 0 |
| fantasy6_away | float64 | 1969 | 0 | 1 | 0 |
| disposal6_home | float64 | 1969 | 0 | 1 | 0 |
| disposal6_away | float64 | 1969 | 0 | 1 | 0 |
| inexperience_home | Float64 | 1969 | 0 | 1 | 0 |
| inexperience_away | Float64 | 1969 | 0 | 1 | 0 |
| team_won_home | float64 | 1970 | 0 | 0 | 2 |
| team_won_away | float64 | 1970 | 0 | 0 | 1 |
| team_margin_home | float64 | 1970 | 0 | 0 | 1 |
| team_margin_away | float64 | 1970 | 0 | 0 | 1 |
| team_more_shots_home | float64 | 1970 | 0 | 0 | 6 |
| team_more_shots_away | float64 | 1970 | 0 | 0 | 6 |
| team_shot_margin_home | float64 | 1970 | 0 | 0 | 1 |
| team_shot_margin_away | float64 | 1970 | 0 | 0 | 1 |
| mg6_home | float64 | 1969 | 0 | 1 | 0 |
| mg6_away | float64 | 1969 | 0 | 1 | 0 |
| si6_home | float64 | 1969 | 0 | 1 | 0 |
| si6_away | float64 | 1969 | 0 | 1 | 0 |
| to6_home | float64 | 1969 | 0 | 1 | 0 |
| to6_away | float64 | 1969 | 0 | 1 | 0 |
| ed6_home | float64 | 1969 | 0 | 1 | 0 |
| ed6_away | float64 | 1969 | 0 | 1 | 0 |
| cp6_home | float64 | 1969 | 0 | 1 | 0 |
| cp6_away | float64 | 1969 | 0 | 1 | 0 |
| cl6_home | float64 | 1969 | 0 | 1 | 0 |
| cl6_away | float64 | 1969 | 0 | 1 | 0 |
| i50_6_home | float64 | 1969 | 0 | 1 | 0 |
| i50_6_away | float64 | 1969 | 0 | 1 | 0 |
| r50_6_home | float64 | 1969 | 0 | 1 | 0 |
| r50_6_away | float64 | 1969 | 0 | 1 | 0 |
| away_team_travel | bool | 1970 | 0 | 0 | 488 |
| z_home_fantasy6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_fantasy6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_disposal6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_disposal6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_inexperience | float64 | 1970 | 0 | 0 | 1 |
| z_away_inexperience | float64 | 1970 | 0 | 0 | 1 |
| z_home_team_won | float64 | 1970 | 0 | 0 | 0 |
| z_away_team_won | float64 | 1970 | 0 | 0 | 0 |
| z_home_team_margin | float64 | 1970 | 0 | 0 | 0 |
| z_away_team_margin | float64 | 1970 | 0 | 0 | 0 |
| z_home_team_more_shots | float64 | 1970 | 0 | 0 | 0 |
| z_away_team_more_shots | float64 | 1970 | 0 | 0 | 0 |
| z_home_team_shot_margin | float64 | 1970 | 0 | 0 | 0 |
| z_away_team_shot_margin | float64 | 1970 | 0 | 0 | 0 |
| z_home_mg6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_mg6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_si6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_si6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_to6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_to6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_ed6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_ed6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_cp6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_cp6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_cl6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_cl6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_i50_6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_i50_6 | float64 | 1970 | 0 | 0 | 1 |
| z_home_r50_6 | float64 | 1970 | 0 | 0 | 1 |
| z_away_r50_6 | float64 | 1970 | 0 | 0 | 1 |

Anomalies: no major gaps detected in this table chunk.

## Integrity Checks

- player data has 50 duplicate rows on key player_id+year+round+team+opponent

## Data Diagnostics

- xdf has 1/2270 rows with all core player-derived net features null (net_fantasy6, net_disposal6, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6).
- ldf_processed coverage years: 2026 to 2026 (unique years=1).
- Lineup data currently exists for one season only; historical xdf rows can miss player-derived team aggregates when lineup records are absent.

