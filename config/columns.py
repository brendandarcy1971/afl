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
    'home_team_dummy',
    'away_team_travel',
    'net_advantage_count'
]

# Binary features
FEATURE_BINARY = ['home_team_dummy', 'away_team_travel']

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
    'net_pressure_acts',
    'net_tackles_d50',
    'net_forced_turnovers',
    'net_smothers',
    'net_def_pressure_index',
    'net_rebound_50s',
    'net_effective_rebound_50s',
    'net_transition_score_involvement',
    'net_kickin_efficiency',
    'net_forward_half_entries',
    'net_chain_possessions',
    'net_progressive_carries',
    'net_score_launch_plays',
    'net_disposal_efficiency',
    'net_kicks_to_advantage',
    'net_clangers_effective_disp_ratio',
    'net_safe_handball_rate',
    'net_role_usage_rate',
    'net_position_adjusted_output',
    'net_team_pressure_load',
    'net_workload_adjusted_output',
    'net_game_state_context',
    # Gate 2 candidate family proxy features
    'net_pressure_index',
    'net_transition_index',
    'net_progression_index',
    'net_decision_quality_index',
    'net_context_role_index',
]

# Phase groupings for legacy Phase NN profile (v2/v3 family).
PHASE_FEATURES_LEGACY = {
    'contest':  ['net_disposal6', 'net_ed6', 'net_to6', 'net_cp6', 'net_cl6'],
    'territory': ['net_mg6', 'net_i50_6', 'net_r50_6'],
    'chance': ['net_si6', 'net_team_more_shots'],
    'finish': ['net_team_shot_margin', 'net_team_margin', 'net_fantasy6'],
    'context': ['net_team_won', 'net_inexperience', 'home_team_dummy', 'away_team_travel', 'net_advantage_count'],
}

# Phase groupings for routed-family profile (v4/v5 family).
# Keeps the same 5-phase architecture while promoting retained transition /
# progression features from exploration.
PHASE_FEATURES_NEW = {
    'contest':  ['net_disposal6', 'net_ed6', 'net_to6', 'net_cp6', 'net_cl6'],
    'territory': [
        'net_mg6',
        'net_i50_6',
        'net_r50_6',
        'net_effective_rebound_50s',
        'net_kickin_efficiency',
    ],
    'chance': [
        'net_si6',
        'net_team_more_shots',
        'net_transition_score_involvement',
        'net_chain_possessions',
    ],
    'finish': ['net_team_shot_margin', 'net_team_margin', 'net_fantasy6', 'net_score_launch_plays'],
    'context': ['net_team_won', 'net_inexperience', 'home_team_dummy', 'away_team_travel', 'net_advantage_count'],
}

# Explicit experiment profile for a home-context/momentum test while preserving the
# 5-phase architecture used by the current PhaseNN implementation.
PHASE_FEATURES_HOME_CONTEXT_TEST = {
    'contest': ['net_disposal6', 'net_ed6', 'net_to6', 'net_cp6', 'net_cl6', 'net_kickin_efficiency'],
    'territory': ['net_mg6', 'net_i50_6', 'net_r50_6', 'net_chain_possessions', 'net_progressive_carries', 'net_effective_rebound_50s'],
    'chance': ['net_si6', 'net_team_more_shots', 'net_transition_score_involvement'],
    'finish': ['net_score_launch_plays', 'net_team_shot_margin', 'net_team_margin', 'net_fantasy6'],
    'context': ['net_team_won', 'net_advantage_count', 'home_team_dummy', 'away_team_travel', 'net_inexperience', 'net_tackles_d50', 'net_forced_turnovers', 'net_smothers', 'net_clangers_effective_disp_ratio', 'net_def_pressure_index', 'net_pressure_index'],
}

# Six-phase configuration aligned to the brief: contest, territory, chance,
# finish, pressure/transition, and team-strength/context.
# Tightened to features with at least ~70% availability in the processed feature
# matrix and no placeholder names that are not actually generated.
PHASE_FEATURES_CONTEXT_MOMENTUM = {
    'contest': [
        'net_disposal6',
        'net_ed6',
        'net_to6',
        'net_cp6',
        'net_cl6',
        'net_kickin_efficiency',
    ],
    'territory': [
        'net_mg6',
        'net_i50_6',
        'net_r50_6',
        'net_chain_possessions',
        'net_progressive_carries',
        'net_effective_rebound_50s',
    ],
    'chance': [
        'net_transition_score_involvement',
    ],
    'finish': [
        'net_si6',
        'net_team_more_shots',
        'net_score_launch_plays',
    ],
    'pressure_transition': [
        'net_tackles_d50',
        'net_forced_turnovers',
        'net_smothers',
        'net_clangers_effective_disp_ratio',
        'net_def_pressure_index',
        'net_pressure_index',
        'net_transition_index',
    ],
    'team_strength_context': [
        'net_inexperience',
        'net_context_role_index',
        'net_fantasy6',
        'net_disposal6',
        'net_team_shot_margin',
        'net_team_margin',
        'home_team_dummy',
        'away_team_travel',
        'net_team_won',
        'net_advantage_count',
    ],
}

# Targeted pruning of the six-phase setup: remove duplicated or weak proxies while
# keeping the same football semantics in each phase bucket.
PHASE_FEATURES_CONTEXT_MOMENTUM_PRUNED = {
    'contest': [
        'net_disposal6',
        'net_ed6',
        'net_to6',
        'net_cp6',
        'net_cl6',
    ],
    'territory': [
        'net_mg6',
        'net_i50_6',
        'net_r50_6',
        'net_chain_possessions',
        'net_effective_rebound_50s',
    ],
    'chance': [
        'net_transition_score_involvement',
    ],
    'finish': [
        'net_si6',
        'net_score_launch_plays',
    ],
    'pressure_transition': [
        'net_tackles_d50',
        'net_forced_turnovers',
        'net_smothers',
        'net_def_pressure_index',
        'net_transition_index',
    ],
    'team_strength_context': [
        'net_inexperience',
        'net_fantasy6',
        'net_team_shot_margin',
        'net_team_margin',
        'home_team_dummy',
        'away_team_travel',
        'net_team_won',
        'net_advantage_count',
    ],
}

# Mixed profile: six phases with the v4 predictive signal mix retained, but the
# clearly misplaced pressure/context features moved into their correct phase
# buckets. This is the closest compromise between the brief-aligned six-phase
# structure and the stronger v4 signal composition.
PHASE_FEATURES_CONTEXT_MOMENTUM_MELD = {
    'contest': [
        'net_disposal6',
        'net_ed6',
        'net_to6',
        'net_cp6',
        'net_cl6',
        'net_kickin_efficiency',
    ],
    'territory': [
        'net_mg6',
        'net_i50_6',
        'net_r50_6',
        'net_chain_possessions',
        'net_progressive_carries',
        'net_effective_rebound_50s',
    ],
    'chance': [
        'net_si6',
        'net_team_more_shots',
        'net_transition_score_involvement',
    ],
    'finish': [
        'net_score_launch_plays',
        'net_team_shot_margin',
        'net_team_margin',
        'net_fantasy6',
    ],
    'pressure_transition': [
        'net_tackles_d50',
        'net_forced_turnovers',
        'net_smothers',
        'net_clangers_effective_disp_ratio',
        'net_def_pressure_index',
        'net_pressure_index',
        'net_transition_index',
    ],
    'team_strength_context': [
        'net_inexperience',
        'net_context_role_index',
        'home_team_dummy',
        'away_team_travel',
        'net_team_won',
        'net_advantage_count',
    ],
}

# v13 hybrid: explicit Elo-style team-strength stream layered into the six-phase
# architecture, while keeping the same football semantics as v12.
PHASE_FEATURES_V13_HYBRID = {
    'contest': PHASE_FEATURES_CONTEXT_MOMENTUM['contest'],
    'territory': PHASE_FEATURES_CONTEXT_MOMENTUM['territory'],
    'chance': PHASE_FEATURES_CONTEXT_MOMENTUM['chance'],
    'finish': PHASE_FEATURES_CONTEXT_MOMENTUM['finish'],
    'pressure_transition': PHASE_FEATURES_CONTEXT_MOMENTUM['pressure_transition'],
    'team_strength_context': [
        'net_inexperience',
        'net_context_role_index',
        'net_fantasy6',
        'net_team_shot_margin',
        'net_team_margin',
        'net_team_won',
        'net_advantage_count',
        'home_team_dummy',
        'away_team_travel',
        'home_team_rating',
        'away_team_rating',
        'team_rating_diff',
        'home_recent_form_5',
        'away_recent_form_5',
        'home_recent_form_20',
        'away_recent_form_20',
        'team_rating_trend',
    ],
}


def get_phase_features(profile: str) -> dict:
    """Return phase feature mapping for a named profile.

    Args:
        profile: One of "legacy", "new", "home_context_test",
            "context_momentum", "context_momentum_pruned",
            "context_momentum_meld", or "v13_hybrid".
    """
    p = (profile or '').strip().lower()
    if p == 'legacy':
        return PHASE_FEATURES_LEGACY
    if p == 'new':
        return PHASE_FEATURES_NEW
    if p == 'home_context_test':
        return PHASE_FEATURES_HOME_CONTEXT_TEST
    if p == 'context_momentum':
        return PHASE_FEATURES_CONTEXT_MOMENTUM
    if p == 'context_momentum_pruned':
        return PHASE_FEATURES_CONTEXT_MOMENTUM_PRUNED
    if p == 'context_momentum_meld':
        return PHASE_FEATURES_CONTEXT_MOMENTUM_MELD
    if p == 'v13_hybrid':
        return PHASE_FEATURES_V13_HYBRID
    if p == 'team_strength_context':
        return PHASE_FEATURES_CONTEXT_MOMENTUM
    raise ValueError(f"Unknown phase feature profile: {profile!r}")


# Backward-compatible default mapping used by older callers.
PHASE_FEATURES = PHASE_FEATURES_NEW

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