"""Configuration module for AFL Data Analysis."""

from .settings import Settings
from .mappings import (
    venue_cities,
    team_cities,
    needs_travel,
    non_numeric_map
)
from .columns import (
    EXPECTED_COLUMNS,
    NUMERIC_COLS,
    MATCH_INTEGER_COLS,
    FEATURE_COLS,
    FEATURE_BINARY,
    FEATURE_CONTINUOUS,
    FEATURE_ZSCORE
)

__all__ = [
    'Settings',
    'venue_cities',
    'team_cities',
    'needs_travel',
    'non_numeric_map',
    'EXPECTED_COLUMNS',
    'NUMERIC_COLS',
    'MATCH_INTEGER_COLS',
    'FEATURE_COLS',
    'FEATURE_BINARY',
    'FEATURE_CONTINUOUS',
    'FEATURE_ZSCORE'
]