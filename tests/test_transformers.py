"""Tests for data transformers."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.transformers.player_transformer import PlayerTransformer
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
        assert processed['kicks'].iloc[1] == 20  # Extracts integer part
        assert pd.isna(processed['kicks'].iloc[2])
        assert pd.isna(processed['marks'].iloc[2])