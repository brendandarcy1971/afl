import importlib.util
from pathlib import Path


def test_2026_fixtures_expose_opening_round():
    project_root = Path(__file__).resolve().parents[1]
    fixture_path = project_root / "data" / "raw" / "2026_fixtures.py"

    spec = importlib.util.spec_from_file_location("fixtures_2026", fixture_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    assert hasattr(module, "opening_round_2026")
    assert module.opening_round_2026["year"] == 2026
    assert module.opening_round_2026["matches"]
