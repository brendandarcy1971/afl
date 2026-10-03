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

# Model feature columns (dynamically includes z-scores if enabled)
def get_feature_cols():
    """Get feature columns, optionally including z-score features."""
    from config.settings import Settings
    settings = Settings()

    base_features = FEATURE_CONTINUOUS + FEATURE_BINARY

    if settings.USE_ZSCORE_FEATURES:
        return base_features + FEATURE_ZSCORE
    else:
        return base_features

# Legacy static list (for backwards compatibility)
FEATURE_COLS = [
    'net_fantasy6',
    'net_disposal6',
    'net_inexperience',
    'net_team_won',
    'net_team_margin',
    'net_team_more_shots',
    'net_team_shot_margin',
    'away_team_travel',
    'net_advantage_count'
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
    'net_team_shot_margin',
    'net_advantage_count',
    'net_mg6',
    'net_si6',
    'net_to6',
    'net_ed6',
    'net_cp6',
    'net_cl6',
    'net_i50_6',
    'net_r50_6',
]

# Phase groupings for the Phase NN model.
# We use a TipJar-inspired domain decomposition: contest, territory, chance,
# finishing, and context/form. These are intentionally aligned with AFL tactical
# concepts rather than legacy project names.
PHASE_FEATURES = {
    'contest':  ['net_disposal6', 'net_ed6', 'net_to6', 'net_cp6', 'net_cl6'],
    'territory': ['net_mg6', 'net_i50_6', 'net_r50_6'],
    'chance': ['net_si6', 'net_team_more_shots'],
    'finish': ['net_team_shot_margin', 'net_team_margin', 'net_fantasy6'],
    'context': ['net_team_won', 'net_inexperience', 'away_team_travel', 'net_advantage_count'],
}

# Backward-compatibility aliases for older notebooks/reports and any cached
# metadata that still references the earlier names.
LEGACY_PHASE_ALIASES = {
    'accumulation': 'contest',
    'conversion': 'finish',
    'momentum': 'context',
}

# Z-score features (experimental)
FEATURE_ZSCORE = [
    'z_home_fantasy6',
    'z_away_fantasy6',
    'z_home_disposal6',
    'z_away_disposal6',
    'z_home_inexperience',
    'z_away_inexperience',
    'z_home_team_won',
    'z_away_team_won',
    'z_home_team_margin',
    'z_away_team_margin',
    'z_home_team_more_shots',
    'z_away_team_more_shots',
    'z_home_team_shot_margin',
    'z_away_team_shot_margin',
    'z_home_mg6',
    'z_away_mg6',
    'z_home_si6',
    'z_away_si6',
    'z_home_to6',
    'z_away_to6',
    'z_home_ed6',
    'z_away_ed6',
]