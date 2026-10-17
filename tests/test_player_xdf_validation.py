"""Validation tests for player-linked xdf cumulative measures."""

from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from src.utils.player_xdf_validation import validate_player_xdf_against_pldf


def test_nate_caddy_xdf_cumulative_metrics_match_pldf_team_aggregates():
    result = validate_player_xdf_against_pldf("Nate Caddy")

    assert result.summary["match_count"] > 0
    assert result.summary["comparison_rows"] == result.summary["match_count"] * len(result.summary["metrics_checked"])
    assert np.isclose(result.summary["max_abs_diffs"]["home_diff"], 0.0, atol=1e-10)
    assert np.isclose(result.summary["max_abs_diffs"]["away_diff"], 0.0, atol=1e-10)
    assert np.isclose(result.summary["max_abs_diffs"]["net_diff"], 0.0, atol=1e-10)


def test_nate_caddy_validation_has_no_missing_actual_values():
    result = validate_player_xdf_against_pldf("Nate Caddy")
    assert result.comparison_df[["home_actual", "away_actual", "net_actual"]].notna().all().all()