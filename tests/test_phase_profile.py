import numpy as np
import torch

from config import Settings
from src.models.phase_nn import PhaseNN
from config.columns import get_phase_features
from src.models.elo_team_strength import build_dynamic_elo_features
import pandas as pd


def test_v13_hybrid_profile_has_six_phases_and_context_routing():
    profile = get_phase_features('v13_hybrid')
    assert len(profile) == 6
    assert set(profile.keys()) == {
        'contest',
        'territory',
        'chance',
        'finish',
        'pressure_transition',
        'team_strength_context',
    }
    assert 'home_team_dummy' in profile['team_strength_context']
    assert 'away_team_travel' in profile['team_strength_context']


def test_context_momentum_profile_has_six_phases():
    profile = get_phase_features('context_momentum')
    assert len(profile) == 6
    assert set(profile.keys()) == {
        'contest',
        'territory',
        'chance',
        'finish',
        'pressure_transition',
        'team_strength_context',
    }


def test_context_momentum_pruned_profile_has_six_phases():
    profile = get_phase_features('context_momentum_pruned')
    assert len(profile) == 6
    assert set(profile.keys()) == {
        'contest',
        'territory',
        'chance',
        'finish',
        'pressure_transition',
        'team_strength_context',
    }


def test_context_momentum_meld_profile_has_six_phases():
    profile = get_phase_features('context_momentum_meld')
    assert len(profile) == 6
    assert set(profile.keys()) == {
        'contest',
        'territory',
        'chance',
        'finish',
        'pressure_transition',
        'team_strength_context',
    }


def test_phase_nn_supports_six_phase_routing():
    phase_features = get_phase_features('context_momentum')
    phase_indices = {
        phase: list(range(start, start + len(cols)))
        for start, (phase, cols) in enumerate(phase_features.items())
    }

    model = PhaseNN(phase_feature_indices=phase_indices)
    assert len(model.PHASE_NAMES) == 6
    x = np.random.randn(4, sum(len(v) for v in phase_indices.values())).astype(np.float32)
    win_prob, margin, sigma = model(torch.tensor(x))

    assert win_prob.shape == (4,)
    assert margin.shape == (4,)
    assert sigma.shape == (4,)


def test_default_phase_model_version_uses_v13():
    assert Settings().PHASE_MODEL_VERSION == 'v13'


def test_v13_hybrid_profile_contains_dynamic_elo_rating_features():
    profile = get_phase_features('v13_hybrid')
    required = {
        'home_team_rating',
        'away_team_rating',
        'team_rating_diff',
        'home_recent_form_5',
        'away_recent_form_5',
        'home_recent_form_20',
        'away_recent_form_20',
        'team_rating_trend',
    }
    assert required.issubset(profile['team_strength_context'])


def test_dynamic_elo_features_are_chronological_and_signed():
    matches = pd.DataFrame([
        {'mid': 1, 'year': 2024, 'date': '2024-03-01', 'team_1_team_name': 'A', 'team_2_team_name': 'B', 'team_1_final_goals': 10, 'team_1_final_behinds': 5, 'team_2_final_goals': 8, 'team_2_final_behinds': 7},
        {'mid': 2, 'year': 2024, 'date': '2024-03-08', 'team_1_team_name': 'A', 'team_2_team_name': 'C', 'team_1_final_goals': 12, 'team_1_final_behinds': 10, 'team_2_final_goals': 9, 'team_2_final_behinds': 7},
        {'mid': 3, 'year': 2024, 'date': '2024-03-15', 'team_1_team_name': 'B', 'team_2_team_name': 'C', 'team_1_final_goals': 8, 'team_1_final_behinds': 8, 'team_2_final_goals': 11, 'team_2_final_behinds': 5},
    ])
    features = build_dynamic_elo_features(matches)
    assert set(['mid', 'home_team_rating', 'away_team_rating', 'team_rating_diff']).issubset(features.columns)
    assert features.loc[features['mid'] == 1, 'team_rating_diff'].iat[0] > 0
    assert features.loc[features['mid'] == 3, 'team_rating_diff'].iat[0] != 0.0
    assert features['home_team_rating'].notna().all()
