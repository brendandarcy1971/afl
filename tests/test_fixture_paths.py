from pathlib import Path

from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year, resolve_public_data_path


def test_resolves_current_season_target():
    assert resolve_fixture_year() == 2027
    assert resolve_public_data_path('season').name == 'season_2027.json'


def test_resolves_fixture_path_to_current_target():
    path = resolve_fixture_path()
    assert path.name in {'2027_fixture_adjusted.json', '2027_fixture.json', '2026_fixture_adjusted.json', '2026_fixture.json'}
    assert path.parent == Path(__file__).resolve().parent.parent / 'data' / 'raw'
