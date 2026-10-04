from pathlib import Path

from scripts.scrape_fw_match import normalise_team
from src.data_ingestion.scrapers.incremental_player_registry import (
    build_known_player_registry,
    find_missing_players,
    normalize_player_name,
)


def test_normalize_player_name_handles_case_and_punctuation(tmp_path):
    assert normalize_player_name("  O'Connor, Jack ") == "oconnor jack"
    assert normalize_player_name("Smith-Smyth") == "smith smyth"
    assert normalize_player_name("A. N. Other") == "a n other"


def test_build_known_player_registry_reads_raw_player_file_names(tmp_path):
    player_dir = tmp_path / "players"
    player_dir.mkdir()

    (player_dir / "smith_jack_01011990_personal_details.csv").write_text("x")
    (player_dir / "o'connor_jack_02021990_personal_details.csv").write_text("x")

    registry = build_known_player_registry(player_dir)

    assert "jack smith" in registry
    assert "jack oconnor" in registry


def test_find_missing_players_identifies_only_unknown_names(tmp_path):
    player_dir = tmp_path / "players"
    player_dir.mkdir()
    (player_dir / "smith_jack_01011990_personal_details.csv").write_text("x")

    candidates = ["Jack Smith", "Tom Jones", "smith jack", "t. jones"]

    missing = find_missing_players(candidates, player_dir)

    assert missing == ["tom jones", "t jones"]


def test_normalise_team_handles_missing_values():
    assert normalise_team(None) == ""
    assert normalise_team("") == ""
    assert normalise_team("Geelong") == "Geelong"
