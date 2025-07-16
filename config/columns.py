"""Column definitions and schemas for AFL data."""

# Expected columns for player performance data
EXPECTED_COLUMNS = [
    'team', 'year', 'games_played', 'opponent', 'round', 'result', 'jersey_num',
    'kicks', 'marks', 'handballs', 'disposals', 'goals', 'behinds', 'hit_outs',
    'tackles', 'rebound_50s', 'inside_50s', 'clearances', 'clangers',
    'free_kicks_for', 'free_kicks_against', 'brownlow_votes',
    'contested_possessions', 'uncontested_possessions', 'contested_marks',
    'marks_inside_50', 'one_percenters', 'bounces', 'goal_assist',
    'percentage_of_game_played'
]

# Numeric columns in player data
NUMERIC_COLS = [
    "year", "games_played", "jersey_num", "kicks", "marks", "handballs", "disposals",
    "goals", "behinds", "hit_outs", "tackles", "rebound_50s", "inside_50s",
    "clearances", "clangers", "free_kicks_for", "free_kicks_against",
    "brownlow_votes", "contested_possessions", "uncontested_possessions",
    "contested_marks", "marks_inside_50", "one_percenters", "bounces",
    "goal_assist", "percentage_of_game_played"
]

# Integer columns in match data
MATCH_INTEGER_COLS = [
    'round_num', 'year', 'attendance',
    'team_1_q1_goals', 'team_1_q1_behinds',
    'team_1_q2_goals', 'team_1_q2_behinds',
    'team_1_q3_goals', 'team_1_q3_behinds',
    'team_1_final_goals', 'team_1_final_behinds',
    'team_2_q1_goals', 'team_2_q1_behinds',
    'team_2_q2_goals', 'team_2_q2_behinds',
    'team_2_q3_goals', 'team_2_q3_behinds',
    'team_2_final_goals', 'team_2_final_behinds'
]

# Model feature columns
FEATURE_COLS = [
    'net_fantasy6',
    'net_disposal6',
    'net_inexperience',
    'net_team_won',
    'net_team_margin',
    'net_team_more_shots',
    'net_team_shot_margin',
    'away_team_travel'
]

# Binary features
FEATURE_BINARY = ['away_team_travel']

# Continuous features
FEATURE_CONTINUOUS = [
    'net_fantasy6',
    'net_disposal6',
    'net_inexperience',
    'net_team_won',
    'net_team_margin',
    'net_team_more_shots',
    'net_team_shot_margin'
]