# Dataset Quality Report

Generated: 2026-10-04 10:05:50

## Executive Summary

- Raw player rows: 711011 (100.0% of rows)
- Raw match rows: 17056 (100.0% of rows)
- Processed player rows: 154266 (100.0% of rows)
- Processed match rows: 2270 (100.0% of rows)
- Processed feature rows: 2270 (100.0% of rows)

## Raw Dataset Summary

### raw_player_summary
- exists: True
- rows: 711011
- columns: 44
- completeness: 46.91%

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
Rows x Columns: 711011 x 44 (for 711011 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 697640 (98.1% of rows) | 0 (0.0% of rows) | 13371 (1.9% of rows) | 0 (0.0% of rows) |
| year | float64 | 697640 (98.1% of rows) | 0 (0.0% of rows) | 13371 (1.9% of rows) | 0 (0.0% of rows) |
| games_played | object | 697640 (98.1% of rows) | 7560 (1.1% of rows) | 13371 (1.9% of rows) | 0 (0.0% of rows) |
| opponent | object | 697640 (98.1% of rows) | 0 (0.0% of rows) | 13371 (1.9% of rows) | 0 (0.0% of rows) |
| round | object | 697625 (98.1% of rows) | 29934 (4.2% of rows) | 13386 (1.9% of rows) | 0 (0.0% of rows) |
| result | object | 697640 (98.1% of rows) | 0 (0.0% of rows) | 13371 (1.9% of rows) | 0 (0.0% of rows) |
| jersey_num | float64 | 653612 (91.9% of rows) | 0 (0.0% of rows) | 57399 (8.1% of rows) | 0 (0.0% of rows) |
| kicks | float64 | 442553 (62.2% of rows) | 0 (0.0% of rows) | 268458 (37.8% of rows) | 11 (0.0% of rows) |
| marks | float64 | 414410 (58.3% of rows) | 0 (0.0% of rows) | 296601 (41.7% of rows) | 109 (0.0% of rows) |
| handballs | float64 | 422024 (59.4% of rows) | 0 (0.0% of rows) | 288987 (40.6% of rows) | 22 (0.0% of rows) |
| disposals | float64 | 444945 (62.6% of rows) | 0 (0.0% of rows) | 266066 (37.4% of rows) | 0 (0.0% of rows) |
| goals | float64 | 231580 (32.6% of rows) | 0 (0.0% of rows) | 479431 (67.4% of rows) | 1183 (0.2% of rows) |
| behinds | float64 | 145258 (20.4% of rows) | 0 (0.0% of rows) | 565753 (79.6% of rows) | 1243 (0.2% of rows) |
| hit_outs | float64 | 78883 (11.1% of rows) | 0 (0.0% of rows) | 632128 (88.9% of rows) | 1524 (0.2% of rows) |
| tackles | float64 | 265026 (37.3% of rows) | 0 (0.0% of rows) | 445985 (62.7% of rows) | 256 (0.0% of rows) |
| rebound_50s | float64 | 161682 (22.7% of rows) | 0 (0.0% of rows) | 549329 (77.3% of rows) | 629 (0.1% of rows) |
| inside_50s | float64 | 207608 (29.2% of rows) | 0 (0.0% of rows) | 503403 (70.8% of rows) | 312 (0.0% of rows) |
| clearances | float64 | 152088 (21.4% of rows) | 0 (0.0% of rows) | 558923 (78.6% of rows) | 786 (0.1% of rows) |
| clangers | float64 | 210752 (29.6% of rows) | 0 (0.0% of rows) | 500259 (70.4% of rows) | 185 (0.0% of rows) |
| free_kicks_for | float64 | 276630 (38.9% of rows) | 0 (0.0% of rows) | 434381 (61.1% of rows) | 764 (0.1% of rows) |
| free_kicks_against | float64 | 279390 (39.3% of rows) | 0 (0.0% of rows) | 431621 (60.7% of rows) | 841 (0.1% of rows) |
| brownlow_votes | float64 | 25779 (3.6% of rows) | 0 (0.0% of rows) | 685232 (96.4% of rows) | 1669 (0.2% of rows) |
| contested_possessions | float64 | 241785 (34.0% of rows) | 0 (0.0% of rows) | 469226 (66.0% of rows) | 36 (0.0% of rows) |
| uncontested_possessions | float64 | 244244 (34.4% of rows) | 0 (0.0% of rows) | 466767 (65.6% of rows) | 5 (0.0% of rows) |
| contested_marks | float64 | 82595 (11.6% of rows) | 0 (0.0% of rows) | 628416 (88.4% of rows) | 1302 (0.2% of rows) |
| marks_inside_50 | float64 | 79571 (11.2% of rows) | 0 (0.0% of rows) | 631440 (88.8% of rows) | 1208 (0.2% of rows) |
| one_percenters | float64 | 184393 (25.9% of rows) | 0 (0.0% of rows) | 526618 (74.1% of rows) | 547 (0.1% of rows) |
| bounces | float64 | 60042 (8.4% of rows) | 0 (0.0% of rows) | 650969 (91.6% of rows) | 1310 (0.2% of rows) |
| goal_assist | float64 | 64145 (9.0% of rows) | 0 (0.0% of rows) | 646866 (91.0% of rows) | 1191 (0.2% of rows) |
| percentage_of_game_played | float64 | 213893 (30.1% of rows) | 0 (0.0% of rows) | 497118 (69.9% of rows) | 0 (0.0% of rows) |
| first_name | object | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 0 (0.0% of rows) |
| last_name | object | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 0 (0.0% of rows) |
| born_date | object | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 0 (0.0% of rows) |
| debut_date | object | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 0 (0.0% of rows) |
| height | float64 | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 0 (0.0% of rows) |
| weight | float64 | 13371 (1.9% of rows) | 0 (0.0% of rows) | 697640 (98.1% of rows) | 1579 (0.2% of rows) |
| effective_disposals | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 2 (0.0% of rows) |
| disposal_efficiency | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 2 (0.0% of rows) |
| score_involvements | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 79 (0.0% of rows) |
| metres_gained | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 2 (0.0% of rows) |
| turnovers | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 147 (0.0% of rows) |
| intercepts | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 239 (0.0% of rows) |
| tackles_inside_50 | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 1144 (0.2% of rows) |
| supercoach_score | float64 | 1645 (0.2% of rows) | 0 (0.0% of rows) | 709366 (99.8% of rows) | 1 (0.0% of rows) |

Anomalies: high null (>20%): kicks, marks, handballs, disposals, goals, behinds, hit_outs, tackles, rebound_50s, inside_50s, clearances, clangers, free_kicks_for, free_kicks_against, brownlow_votes, contested_possessions, uncontested_possessions, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist, percentage_of_game_played, first_name, last_name, born_date, debut_date, height, weight, effective_disposals, disposal_efficiency, score_involvements, metres_gained, turnovers, intercepts, tackles_inside_50, supercoach_score; non-compliant values: games_played (7560), round (29934).

### raw_match_csvs
Rows x Columns: 17056 x 23 (for 17056 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | object | 17056 (100.0% of rows) | 729 (4.3% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| venue | object | 17056 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| date | object | 17056 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| year | int64 | 17056 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| attendance | object | 1945 (11.4% of rows) | 0 (0.0% of rows) | 15111 (88.6% of rows) | 0 (0.0% of rows) |
| team_1_team_name | object | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 0 (0.0% of rows) |
| team_1_q1_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 1047 (6.1% of rows) |
| team_1_q1_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 1004 (5.9% of rows) |
| team_1_q2_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 100 (0.6% of rows) |
| team_1_q2_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 65 (0.4% of rows) |
| team_1_q3_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 18 (0.1% of rows) |
| team_1_q3_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 11 (0.1% of rows) |
| team_1_final_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 8 (0.0% of rows) |
| team_1_final_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 1 (0.0% of rows) |
| team_2_team_name | object | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_q1_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 1365 (8.0% of rows) |
| team_2_q1_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 1221 (7.2% of rows) |
| team_2_q2_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 159 (0.9% of rows) |
| team_2_q2_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 100 (0.6% of rows) |
| team_2_q3_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 44 (0.3% of rows) |
| team_2_q3_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 15 (0.1% of rows) |
| team_2_final_goals | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 16 (0.1% of rows) |
| team_2_final_behinds | float64 | 17053 (100.0% of rows) | 0 (0.0% of rows) | 3 (0.0% of rows) | 4 (0.0% of rows) |

Anomalies: high null (>20%): attendance; non-compliant values: round_num (729).

### pldf_processed
Rows x Columns: 154266 x 54 (for 154266 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| year | Int64 | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| games_played | Int64 | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| opponent | object | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| round | float64 | 154251 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 34 (0.0% of rows) |
| result | object | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| jersey_num | Int64 | 152597 (98.9% of rows) | 0 (0.0% of rows) | 1669 (1.1% of rows) | 0 (0.0% of rows) |
| kicks | Int64 | 152988 (99.2% of rows) | 0 (0.0% of rows) | 1278 (0.8% of rows) | 11 (0.0% of rows) |
| marks | Int64 | 146383 (94.9% of rows) | 0 (0.0% of rows) | 7883 (5.1% of rows) | 109 (0.1% of rows) |
| handballs | Int64 | 151184 (98.0% of rows) | 0 (0.0% of rows) | 3082 (2.0% of rows) | 22 (0.0% of rows) |
| disposals | Int64 | 153651 (99.6% of rows) | 0 (0.0% of rows) | 615 (0.4% of rows) | 0 (0.0% of rows) |
| goals | Int64 | 54699 (35.5% of rows) | 0 (0.0% of rows) | 99567 (64.5% of rows) | 1183 (0.8% of rows) |
| behinds | Int64 | 46550 (30.2% of rows) | 0 (0.0% of rows) | 107716 (69.8% of rows) | 1243 (0.8% of rows) |
| hit_outs | Int64 | 23084 (15.0% of rows) | 0 (0.0% of rows) | 131182 (85.0% of rows) | 1524 (1.0% of rows) |
| tackles | Int64 | 135102 (87.6% of rows) | 0 (0.0% of rows) | 19164 (12.4% of rows) | 256 (0.2% of rows) |
| rebound_50s | Int64 | 99247 (64.3% of rows) | 0 (0.0% of rows) | 55019 (35.7% of rows) | 629 (0.4% of rows) |
| inside_50s | Int64 | 127306 (82.5% of rows) | 0 (0.0% of rows) | 26960 (17.5% of rows) | 312 (0.2% of rows) |
| clearances | Int64 | 90410 (58.6% of rows) | 0 (0.0% of rows) | 63856 (41.4% of rows) | 786 (0.5% of rows) |
| clangers | Int64 | 134408 (87.1% of rows) | 0 (0.0% of rows) | 19858 (12.9% of rows) | 185 (0.1% of rows) |
| free_kicks_for | Int64 | 84146 (54.5% of rows) | 0 (0.0% of rows) | 70120 (45.5% of rows) | 764 (0.5% of rows) |
| free_kicks_against | Int64 | 83883 (54.4% of rows) | 0 (0.0% of rows) | 70383 (45.6% of rows) | 841 (0.5% of rows) |
| brownlow_votes | Int64 | 12010 (7.8% of rows) | 0 (0.0% of rows) | 142256 (92.2% of rows) | 1669 (1.1% of rows) |
| contested_possessions | Int64 | 151454 (98.2% of rows) | 0 (0.0% of rows) | 2812 (1.8% of rows) | 36 (0.0% of rows) |
| uncontested_possessions | Int64 | 152886 (99.1% of rows) | 0 (0.0% of rows) | 1380 (0.9% of rows) | 5 (0.0% of rows) |
| contested_marks | Int64 | 50656 (32.8% of rows) | 0 (0.0% of rows) | 103610 (67.2% of rows) | 1302 (0.8% of rows) |
| marks_inside_50 | Int64 | 49216 (31.9% of rows) | 0 (0.0% of rows) | 105050 (68.1% of rows) | 1208 (0.8% of rows) |
| one_percenters | Int64 | 116348 (75.4% of rows) | 0 (0.0% of rows) | 37918 (24.6% of rows) | 547 (0.4% of rows) |
| bounces | Int64 | 33018 (21.4% of rows) | 0 (0.0% of rows) | 121248 (78.6% of rows) | 1310 (0.8% of rows) |
| goal_assist | Int64 | 47146 (30.6% of rows) | 0 (0.0% of rows) | 107120 (69.4% of rows) | 1191 (0.8% of rows) |
| percentage_of_game_played | Int64 | 153432 (99.5% of rows) | 0 (0.0% of rows) | 834 (0.5% of rows) | 0 (0.0% of rows) |
| player_id | object | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| player_name | object | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| effective_disposals | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 120 (0.1% of rows) |
| disposal_efficiency | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 120 (0.1% of rows) |
| score_involvements | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 4377 (2.8% of rows) |
| metres_gained | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 138 (0.1% of rows) |
| turnovers | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 6191 (4.0% of rows) |
| intercepts | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 11973 (7.8% of rows) |
| tackles_inside_50 | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 59200 (38.4% of rows) |
| supercoach_score | float64 | 87219 (56.5% of rows) | 0 (0.0% of rows) | 67047 (43.5% of rows) | 23 (0.0% of rows) |
| rid_c | Float64 | 154251 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 0 (0.0% of rows) |
| rid | Int64 | 154251 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 0 (0.0% of rows) |
| fantasy_score | float64 | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 401 (0.3% of rows) |
| inexperience | Int64 | 154266 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 96273 (62.4% of rows) |
| fantasy6 | float64 | 152550 (98.9% of rows) | 0 (0.0% of rows) | 1716 (1.1% of rows) | 8 (0.0% of rows) |
| disposal6 | float64 | 152535 (98.9% of rows) | 0 (0.0% of rows) | 1731 (1.1% of rows) | 0 (0.0% of rows) |
| mg6 | float64 | 97401 (63.1% of rows) | 0 (0.0% of rows) | 56865 (36.9% of rows) | 6 (0.0% of rows) |
| si6 | float64 | 97401 (63.1% of rows) | 0 (0.0% of rows) | 56865 (36.9% of rows) | 139 (0.1% of rows) |
| to6 | float64 | 97401 (63.1% of rows) | 0 (0.0% of rows) | 56865 (36.9% of rows) | 253 (0.2% of rows) |
| ed6 | float64 | 97401 (63.1% of rows) | 0 (0.0% of rows) | 56865 (36.9% of rows) | 5 (0.0% of rows) |
| cp6 | float64 | 152437 (98.8% of rows) | 0 (0.0% of rows) | 1829 (1.2% of rows) | 3 (0.0% of rows) |
| cl6 | float64 | 148317 (96.1% of rows) | 0 (0.0% of rows) | 5949 (3.9% of rows) | 194 (0.1% of rows) |
| i50_6 | float64 | 151818 (98.4% of rows) | 0 (0.0% of rows) | 2448 (1.6% of rows) | 40 (0.0% of rows) |
| r50_6 | float64 | 147565 (95.7% of rows) | 0 (0.0% of rows) | 6701 (4.3% of rows) | 199 (0.1% of rows) |

Anomalies: high null (>20%): goals, behinds, hit_outs, rebound_50s, clearances, free_kicks_for, free_kicks_against, brownlow_votes, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist, effective_disposals, disposal_efficiency, score_involvements, metres_gained, turnovers, intercepts, tackles_inside_50, supercoach_score, mg6, si6, to6, ed6.

### pldf_model_window
Rows x Columns: 104122 x 54 (for 104122 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team | object | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| year | Int64 | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| games_played | Int64 | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| opponent | object | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| round | float64 | 104107 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 34 (0.0% of rows) |
| result | object | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| jersey_num | Int64 | 102453 (98.4% of rows) | 0 (0.0% of rows) | 1669 (1.6% of rows) | 0 (0.0% of rows) |
| kicks | Int64 | 103159 (99.1% of rows) | 0 (0.0% of rows) | 963 (0.9% of rows) | 11 (0.0% of rows) |
| marks | Int64 | 98482 (94.6% of rows) | 0 (0.0% of rows) | 5640 (5.4% of rows) | 109 (0.1% of rows) |
| handballs | Int64 | 101800 (97.8% of rows) | 0 (0.0% of rows) | 2322 (2.2% of rows) | 22 (0.0% of rows) |
| disposals | Int64 | 103572 (99.5% of rows) | 0 (0.0% of rows) | 550 (0.5% of rows) | 0 (0.0% of rows) |
| goals | Int64 | 35679 (34.3% of rows) | 0 (0.0% of rows) | 68443 (65.7% of rows) | 1183 (1.1% of rows) |
| behinds | Int64 | 30602 (29.4% of rows) | 0 (0.0% of rows) | 73520 (70.6% of rows) | 1243 (1.2% of rows) |
| hit_outs | Int64 | 13492 (13.0% of rows) | 0 (0.0% of rows) | 90630 (87.0% of rows) | 1524 (1.5% of rows) |
| tackles | Int64 | 90438 (86.9% of rows) | 0 (0.0% of rows) | 13684 (13.1% of rows) | 256 (0.2% of rows) |
| rebound_50s | Int64 | 66612 (64.0% of rows) | 0 (0.0% of rows) | 37510 (36.0% of rows) | 629 (0.6% of rows) |
| inside_50s | Int64 | 85625 (82.2% of rows) | 0 (0.0% of rows) | 18497 (17.8% of rows) | 312 (0.3% of rows) |
| clearances | Int64 | 58909 (56.6% of rows) | 0 (0.0% of rows) | 45213 (43.4% of rows) | 786 (0.8% of rows) |
| clangers | Int64 | 92092 (88.4% of rows) | 0 (0.0% of rows) | 12030 (11.6% of rows) | 185 (0.2% of rows) |
| free_kicks_for | Int64 | 56839 (54.6% of rows) | 0 (0.0% of rows) | 47283 (45.4% of rows) | 764 (0.7% of rows) |
| free_kicks_against | Int64 | 56913 (54.7% of rows) | 0 (0.0% of rows) | 47209 (45.3% of rows) | 841 (0.8% of rows) |
| brownlow_votes | Int64 | 8177 (7.9% of rows) | 0 (0.0% of rows) | 95945 (92.1% of rows) | 1669 (1.6% of rows) |
| contested_possessions | Int64 | 102037 (98.0% of rows) | 0 (0.0% of rows) | 2085 (2.0% of rows) | 36 (0.0% of rows) |
| uncontested_possessions | Int64 | 103078 (99.0% of rows) | 0 (0.0% of rows) | 1044 (1.0% of rows) | 5 (0.0% of rows) |
| contested_marks | Int64 | 33559 (32.2% of rows) | 0 (0.0% of rows) | 70563 (67.8% of rows) | 1302 (1.3% of rows) |
| marks_inside_50 | Int64 | 32842 (31.5% of rows) | 0 (0.0% of rows) | 71280 (68.5% of rows) | 1208 (1.2% of rows) |
| one_percenters | Int64 | 77591 (74.5% of rows) | 0 (0.0% of rows) | 26531 (25.5% of rows) | 547 (0.5% of rows) |
| bounces | Int64 | 18591 (17.9% of rows) | 0 (0.0% of rows) | 85531 (82.1% of rows) | 1310 (1.3% of rows) |
| goal_assist | Int64 | 31309 (30.1% of rows) | 0 (0.0% of rows) | 72813 (69.9% of rows) | 1191 (1.1% of rows) |
| percentage_of_game_played | Int64 | 103722 (99.6% of rows) | 0 (0.0% of rows) | 400 (0.4% of rows) | 0 (0.0% of rows) |
| player_id | object | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| player_name | object | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| effective_disposals | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 120 (0.1% of rows) |
| disposal_efficiency | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 120 (0.1% of rows) |
| score_involvements | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 4377 (4.2% of rows) |
| metres_gained | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 138 (0.1% of rows) |
| turnovers | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 6191 (5.9% of rows) |
| intercepts | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 11973 (11.5% of rows) |
| tackles_inside_50 | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 59200 (56.9% of rows) |
| supercoach_score | float64 | 87219 (83.8% of rows) | 0 (0.0% of rows) | 16903 (16.2% of rows) | 23 (0.0% of rows) |
| rid_c | Float64 | 104107 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 0 (0.0% of rows) |
| rid | Int64 | 104107 (100.0% of rows) | 0 (0.0% of rows) | 15 (0.0% of rows) | 0 (0.0% of rows) |
| fantasy_score | float64 | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 400 (0.4% of rows) |
| inexperience | Int64 | 104122 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 68643 (65.9% of rows) |
| fantasy6 | float64 | 103018 (98.9% of rows) | 0 (0.0% of rows) | 1104 (1.1% of rows) | 8 (0.0% of rows) |
| disposal6 | float64 | 103007 (98.9% of rows) | 0 (0.0% of rows) | 1115 (1.1% of rows) | 0 (0.0% of rows) |
| mg6 | float64 | 97401 (93.5% of rows) | 0 (0.0% of rows) | 6721 (6.5% of rows) | 6 (0.0% of rows) |
| si6 | float64 | 97401 (93.5% of rows) | 0 (0.0% of rows) | 6721 (6.5% of rows) | 139 (0.1% of rows) |
| to6 | float64 | 97401 (93.5% of rows) | 0 (0.0% of rows) | 6721 (6.5% of rows) | 253 (0.2% of rows) |
| ed6 | float64 | 97401 (93.5% of rows) | 0 (0.0% of rows) | 6721 (6.5% of rows) | 5 (0.0% of rows) |
| cp6 | float64 | 102973 (98.9% of rows) | 0 (0.0% of rows) | 1149 (1.1% of rows) | 3 (0.0% of rows) |
| cl6 | float64 | 99911 (96.0% of rows) | 0 (0.0% of rows) | 4211 (4.0% of rows) | 194 (0.2% of rows) |
| i50_6 | float64 | 102620 (98.6% of rows) | 0 (0.0% of rows) | 1502 (1.4% of rows) | 40 (0.0% of rows) |
| r50_6 | float64 | 99692 (95.7% of rows) | 0 (0.0% of rows) | 4430 (4.3% of rows) | 199 (0.2% of rows) |

Anomalies: high null (>20%): goals, behinds, hit_outs, rebound_50s, clearances, free_kicks_for, free_kicks_against, brownlow_votes, contested_marks, marks_inside_50, one_percenters, bounces, goal_assist.

### mdf_processed
#### Table 1
Rows x Columns: 2270 x 29 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | Int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| venue | object | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| date | datetime64[ns] | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| year | Int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| attendance | Int64 | 730 (32.2% of rows) | 0 (0.0% of rows) | 1540 (67.8% of rows) | 0 (0.0% of rows) |
| team_1_team_name | object | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_1_q1_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 102 (4.5% of rows) |
| team_1_q1_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 142 (6.3% of rows) |
| team_1_q2_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 9 (0.4% of rows) |
| team_1_q2_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 11 (0.5% of rows) |
| team_1_q3_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_1_q3_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |

Anomalies: high null (>20%): attendance.

#### Table 2
Rows x Columns: 2270 x 29 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team_1_final_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_1_final_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_team_name | object | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_q1_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 140 (6.2% of rows) |
| team_2_q1_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 203 (8.9% of rows) |
| team_2_q2_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 7 (0.3% of rows) |
| team_2_q2_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 23 (1.0% of rows) |
| team_2_q3_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_q3_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_final_goals | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| team_2_final_behinds | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| rid_c | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 3
Rows x Columns: 2270 x 29 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| game_num | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid_c | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| away_team_travel | bool | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 575 (25.3% of rows) |

Anomalies: no major gaps detected in this table chunk.

### mdf_model_window
Rows x Columns: 1970 x 29 (for 1970 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| round_num | Int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| venue | object | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| date | datetime64[ns] | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| year | Int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| attendance | Int64 | 642 (32.6% of rows) | 0 (0.0% of rows) | 1328 (67.4% of rows) | 0 (0.0% of rows) |
| team_1_team_name | object | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_1_q1_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 94 (4.8% of rows) |
| team_1_q1_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 128 (6.5% of rows) |
| team_1_q2_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 8 (0.4% of rows) |
| team_1_q2_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 10 (0.5% of rows) |
| team_1_q3_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_1_q3_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_1_final_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_1_final_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_2_team_name | object | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_2_q1_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 125 (6.3% of rows) |
| team_2_q1_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 178 (9.0% of rows) |
| team_2_q2_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 5 (0.3% of rows) |
| team_2_q2_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 20 (1.0% of rows) |
| team_2_q3_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_2_q3_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_2_final_goals | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_2_final_behinds | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| rid_c | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| rid | Int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| game_num | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid_c | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| away_team_travel | bool | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 488 (24.8% of rows) |

Anomalies: high null (>20%): attendance.

### ydf
Rows x Columns: 2270 x 6 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| home_team_won | boolean | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 978 (43.1% of rows) |
| home_team_margin | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 19 (0.8% of rows) |
| home_team_more_shots | boolean | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 1017 (44.8% of rows) |
| home_team_shot_margin | Int64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 105 (4.6% of rows) |

Anomalies: no major gaps detected in this table chunk.

### ydf_model_window
Rows x Columns: 1970 x 6 (for 1970 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | Int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| home_team_won | boolean | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 856 (43.5% of rows) |
| home_team_margin | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 19 (1.0% of rows) |
| home_team_more_shots | boolean | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 880 (44.7% of rows) |
| home_team_shot_margin | Int64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 93 (4.7% of rows) |

Anomalies: no major gaps detected in this table chunk.

### ldf_processed
Rows x Columns: 436 x 10 (for 436 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| year | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| date | datetime64[ns] | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| round_num | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| team_name | object | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| players | object | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| rid_c | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| rid | Int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| lineup_num | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| lid_c | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| lid | int64 | 436 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

### xdf
#### Table 1
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| net_fantasy6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| net_disposal6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 2 (0.1% of rows) |
| net_inexperience | Float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 8 (0.4% of rows) |
| net_team_won | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 13 (0.6% of rows) |
| net_team_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| net_team_more_shots | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 20 (0.9% of rows) |
| net_team_shot_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| net_mg6 | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| net_si6 | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| net_to6 | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 1 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 2
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| net_ed6 | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| net_cp6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| net_cl6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| net_i50_6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| net_r50_6 | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| net_advantage_count | int64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 180 (7.9% of rows) |
| fantasy6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| fantasy6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| disposal6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| disposal6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| inexperience_home | Float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| inexperience_away | Float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 3
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| team_won_home | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 27 (1.2% of rows) |
| team_won_away | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 18 (0.8% of rows) |
| team_margin_home | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| team_margin_away | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| team_more_shots_home | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 31 (1.4% of rows) |
| team_more_shots_away | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 29 (1.3% of rows) |
| team_shot_margin_home | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 12 (0.5% of rows) |
| team_shot_margin_away | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 12 (0.5% of rows) |
| mg6_home | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| mg6_away | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| si6_home | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| si6_away | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 4
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| to6_home | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| to6_away | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| ed6_home | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| ed6_away | float64 | 2260 (99.6% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) | 0 (0.0% of rows) |
| cp6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| cp6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| cl6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| cl6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| i50_6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| i50_6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| r50_6_home | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |
| r50_6_away | float64 | 2269 (100.0% of rows) | 0 (0.0% of rows) | 1 (0.0% of rows) | 0 (0.0% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 5
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| away_team_travel | bool | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 575 (25.3% of rows) |
| z_home_fantasy6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_fantasy6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_disposal6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_disposal6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_inexperience | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_inexperience | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_team_won | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_away_team_won | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_home_team_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_away_team_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_home_team_more_shots | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 6
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| z_away_team_more_shots | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_home_team_shot_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_away_team_shot_margin | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 10 (0.4% of rows) |
| z_home_mg6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_away_mg6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_home_si6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_away_si6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_home_to6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_away_to6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_home_ed6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_away_ed6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 15 (0.7% of rows) |
| z_home_cp6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |

Anomalies: no major gaps detected in this table chunk.

#### Table 7
Rows x Columns: 2270 x 79 (for 2270 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| z_away_cp6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_cl6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_cl6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_i50_6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_i50_6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_home_r50_6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| z_away_r50_6 | float64 | 2270 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |

Anomalies: no major gaps detected in this table chunk.

### xdf_model_window
Rows x Columns: 1970 x 79 (for 1970 rows)
| Column | Dtype | Non-null | Non-compliant | Null | Zero |
|---|---|---:|---:|---:|---:|
| rid | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| mid | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| net_fantasy6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_disposal6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 2 (0.1% of rows) |
| net_inexperience | Float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 7 (0.4% of rows) |
| net_team_won | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| net_team_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| net_team_more_shots | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 2 (0.1% of rows) |
| net_team_shot_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| net_mg6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_si6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_to6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 1 (0.1% of rows) |
| net_ed6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_cp6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_cl6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_i50_6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_r50_6 | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| net_advantage_count | int64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 164 (8.3% of rows) |
| fantasy6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| fantasy6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| disposal6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| disposal6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| inexperience_home | Float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| inexperience_away | Float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| team_won_home | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 2 (0.1% of rows) |
| team_won_away | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| team_margin_home | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| team_margin_away | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| team_more_shots_home | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| team_more_shots_away | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 6 (0.3% of rows) |
| team_shot_margin_home | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| team_shot_margin_away | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| mg6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| mg6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| si6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| si6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| to6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| to6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| ed6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| ed6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| cp6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| cp6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| cl6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| cl6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| i50_6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| i50_6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| r50_6_home | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| r50_6_away | float64 | 1969 (99.9% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) | 0 (0.0% of rows) |
| away_team_travel | bool | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 488 (24.8% of rows) |
| z_home_fantasy6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_fantasy6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_disposal6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_disposal6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_inexperience | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_inexperience | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_team_won | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_away_team_won | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_home_team_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_away_team_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_home_team_more_shots | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_away_team_more_shots | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_home_team_shot_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_away_team_shot_margin | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) |
| z_home_mg6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_mg6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_si6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_si6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_to6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_to6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_ed6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_ed6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_cp6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_cp6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_cl6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_cl6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_i50_6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_i50_6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_home_r50_6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |
| z_away_r50_6 | float64 | 1970 (100.0% of rows) | 0 (0.0% of rows) | 0 (0.0% of rows) | 1 (0.1% of rows) |

Anomalies: no major gaps detected in this table chunk.

## Integrity Checks

- player data has 50 duplicate rows on key player_id+year+round+team+opponent

## Data Diagnostics

- xdf has 1/2270 rows with all core player-derived net features null (net_fantasy6, net_disposal6, net_mg6, net_si6, net_to6, net_ed6, net_cp6, net_cl6, net_i50_6, net_r50_6).
- ldf_processed coverage years: 2026 to 2026 (unique years=1).
- Lineup data currently exists for one season only; historical xdf rows can miss player-derived team aggregates when lineup records are absent.

