import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.generate_dataset_quality_report import (
    check_feature_health,
    check_missing_dates_and_rounds,
    check_missing_matches,
    check_missing_player_games,
    df_summary,
    generate_dataset_quality_report,
)


def test_df_summary_and_complete_values():
    df = pd.DataFrame({
        "player_name": ["A", "B", None],
        "year": [2024, 2025, 2026],
        "round": [1, None, 3],
    })
    summary = df_summary(df, "demo")

    assert summary["dataset"] == "demo"
    assert summary["rows"] == 3
    assert summary["columns"] == 3
    assert summary["exists"] is True
    assert summary["completeness"] > 0


def test_missing_dates_and_rounds_detection():
    df = pd.DataFrame({
        "date": [None, "2026-04-01"],
        "round_num": [None, 1],
        "year": [2026, 2026],
    })
    issues = check_missing_dates_and_rounds(df, "match")

    assert any("missing date values" in issue for issue in issues)
    assert any("missing round numbers" in issue for issue in issues)


def test_missing_matches_detects_null_mid_and_dates():
    df = pd.DataFrame({
        "mid": [1, None, 3],
        "year": [2026, 2026, 2026],
        "date": ["2026-04-01", "2026-04-02", None],
        "team_1_team_name": ["A", "B", "C"],
        "team_2_team_name": ["D", "E", "F"],
    })
    issues = check_missing_matches(df)

    assert any("null MID values" in issue for issue in issues)
    assert any("null dates" in issue for issue in issues)


def test_missing_player_games_detects_duplicates():
    pldf = pd.DataFrame({
        "player_name": ["A", "A"],
        "year": [2026, 2026],
        "round": [1, 1],
        "team": ["Carlton", "Carlton"],
        "opponent": ["Essendon", "Essendon"],
    })
    mdf = pd.DataFrame({
        "mid": [10, 11],
        "year": [2026, 2026],
        "date": ["2026-04-01", "2026-04-02"],
        "team_1_team_name": ["Carlton", "Essendon"],
        "team_2_team_name": ["Essendon", "Carlton"],
    })

    issues = check_missing_player_games(pldf, mdf)
    assert any("duplicate rows on key" in issue for issue in issues)


def test_feature_health_detects_constant_and_all_null_columns():
    xdf = pd.DataFrame({
        "f1": [1.0, 1.0, 1.0],
        "f2": [None, None, None],
        "f3": [0.5, 1.5, 2.5],
    })

    issues = check_feature_health(xdf)
    assert any("constant columns" in issue for issue in issues)
    assert any("all-null columns" in issue for issue in issues)


def test_generate_report_writes_markdown(tmp_path):
    output = tmp_path / "dataset_report.md"
    summary = generate_dataset_quality_report(output)

    actual = sorted(tmp_path.glob("dataset_report_(*).md"))
    assert actual, "expected timestamped markdown filename"
    content = actual[0].read_text(encoding="utf-8")
    assert "# Dataset Quality Report" in content
    assert "Executive Summary" in content
    assert "Integrity Checks" in content
    assert isinstance(summary["issues"], list)


def test_generate_report_has_timestamped_filename_and_row_percentages(tmp_path):
    output = tmp_path / "dataset_report.md"
    summary = generate_dataset_quality_report(output)

    actual = sorted(tmp_path.glob("dataset_report_(*).md"))
    assert actual, "expected timestamped markdown filename"

    content = actual[0].read_text(encoding="utf-8")
    assert "Generated:" in content
    assert "Rows x Columns:" in content
    assert "(% of rows)" in content or "of rows" in content
    assert isinstance(summary["issues"], list)


def test_compile_stage_keeps_dataset_tables_for_column_summary(tmp_path):
    output = tmp_path / "dataset_report.md"
    output_dir = tmp_path / "dataset_quality"
    output_dir.mkdir()

    # Simulate the staged cache files that the compile step consumes.
    from scripts.generate_dataset_quality_report import _stage_raw_summary, _stage_processed_summary, _stage_feature_summary

    _stage_raw_summary(output_dir)
    _stage_processed_summary(output_dir)
    _stage_feature_summary(output_dir, chunk_size=100)

    summary = generate_dataset_quality_report(output, stage="compile", output_dir=output_dir)

    assert "column_tables" in summary
    assert "xdf" in summary["column_tables"]

    actual = sorted(tmp_path.glob("dataset_report_(*).md"))
    assert actual, "expected timestamped markdown filename"
    content = actual[0].read_text(encoding="utf-8")
    assert "### xdf" in content
    assert "Rows x Columns:" in content


def test_generate_report_raw_stage_writes_json_summary(tmp_path):
    output_dir = tmp_path / "quality_artifacts"
    summary = generate_dataset_quality_report(
        output_path=tmp_path / "dataset_report.md",
        stage="raw",
        output_dir=output_dir,
    )

    raw_path = output_dir / "raw_summary.json"
    assert raw_path.exists(), "expected raw summary artifact"
    payload = raw_path.read_text(encoding="utf-8")
    assert "raw_player_summary" in payload
    assert "raw_match_summary" in payload
    assert isinstance(summary["raw_player_summary"], dict)
