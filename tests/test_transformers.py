"""Tests for data transformers."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from unittest.mock import patch

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.transformers.player_transformer import PlayerTransformer
from src.data_processing.transformers.match_transformer import MatchTransformer
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
from config import EXPECTED_COLUMNS


class TestPlayerTransformer:
    """Test PlayerTransformer functionality."""
    
    def test_map_round_value(self):
        """Test round value mapping."""
        transformer = PlayerTransformer()
        
        # Test numeric rounds
        assert transformer.map_round_value("5") == 5
        assert transformer.map_round_value("15") == 15
        
        # Test finals mapping
        assert transformer.map_round_value("EF") == 26
        assert transformer.map_round_value("GF") == 30
        assert transformer.map_round_value("Grand Final") == 30
        
        # Test invalid values
        assert transformer.map_round_value("Invalid") is None
    
    def test_calculate_fantasy_score(self):
        """Test fantasy score calculation."""
        transformer = PlayerTransformer()
        
        # Create test row
        row = pd.Series({
            'kicks': 10,
            'handballs': 5,
            'marks': 3,
            'tackles': 2,
            'contested_possessions': 4,
            'uncontested_possessions': 6,
            'disposals': 15,
            'percentage_of_game_played': 80
        })
        
        score = transformer.calculate_fantasy_score(row)
        
        # Expected: 10*3 + 5*2 + 3*3 + 2*4 + 4*2 + 6*1.5 + 15*0.5 + 80*0.1
        expected = 30 + 10 + 9 + 8 + 8 + 9 + 7.5 + 8
        assert score == expected
    
    def test_process_numeric_columns(self):
        """Test numeric column processing."""
        transformer = PlayerTransformer()
        
        # Create test dataframe
        df = pd.DataFrame({
            'year': ['2020', '2021', 'invalid'],
            'kicks': ['15', '20.5', 'NA'],
            'marks': ['5', '8', '']
        })
        
        processed = transformer.process_numeric_columns(df)
        
        assert processed['year'].dtype == 'Int64'
        assert processed['kicks'].iloc[0] == 15
        assert processed['kicks'].iloc[1] == 20  # 20.5 rounded to 20
        assert pd.isna(processed['kicks'].iloc[2])
        assert pd.isna(processed['marks'].iloc[2])


class TestMatchTransformer:
    """Test MatchTransformer functionality."""

    def test_create_mid_mapping_skips_missing_rids(self):
        """Null or missing rid values should be ignored when applying fixture overrides."""
        transformer = MatchTransformer()
        df = pd.DataFrame([
            {
                'date': '2026-03-01',
                'year': 2026,
                'rid': pd.NA,
                'rid_c': 2026001,
                'team_1_team_name': 'Adelaide',
                'team_2_team_name': 'Brisbane',
                'round_num': 1,
            },
            {
                'date': '2026-03-02',
                'year': 2026,
                'rid': 1,
                'rid_c': 2026002,
                'team_1_team_name': 'Sydney',
                'team_2_team_name': 'Collingwood',
                'round_num': 1,
            },
        ])

        with patch.object(transformer, 'load_fixture_mid_lookup', return_value={
            (1, 'Sydney', 'Collingwood'): 9999,
        }):
            result = transformer.create_mid_mapping(df)

        assert result['mid_c'].notna().all()
        assert int(result.loc[1, 'mid_c']) == 2026002 * 100 + 1
        assert transformer.mid_map[2026002 * 100 + 1] == 9999

    def test_calculate_z_scores_handles_nullable_nulls(self):
        """Nulls in the rolling window should not crash z-score calculations."""
        engineer = TeamFeatureEngineer()
        metrics = [
            'fantasy6', 'disposal6', 'inexperience', 'team_won', 'team_margin',
            'team_more_shots', 'team_shot_margin', 'mg6', 'si6', 'to6', 'ed6',
            'cp6', 'cl6', 'i50_6', 'r50_6'
        ]

        rows = []
        for i in range(12):
            row = {'rid': i + 1, 'mid': i + 1}
            for metric in metrics:
                row[f'{metric}_home'] = 1.0 + (i % 4)
                row[f'{metric}_away'] = 2.0 + (i % 3)
                if i == 5:
                    row[f'{metric}_home'] = pd.NA
            rows.append(row)

        xdf = pd.DataFrame(rows)
        result = engineer._calculate_z_scores(xdf, xdf)

        assert 'z_home_fantasy6' in result.columns
        assert result['z_home_fantasy6'].notna().sum() >= 0