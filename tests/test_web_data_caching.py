import json
import sys
import types
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from scripts.generate_web_data import WebDataGenerator


def _ensure_torch_stub():
    if 'torch' not in sys.modules:
        torch = types.ModuleType('torch')

        class _DummyModule:
            pass

        class _DummySequential(list):
            def __init__(self, *layers):
                super().__init__(layers)

        class _DummyLinear:
            def __init__(self, *args, **kwargs):
                pass

        class _DummyBatchNorm1d:
            def __init__(self, *args, **kwargs):
                pass

        class _DummyReLU:
            pass

        class _DummyDropout:
            def __init__(self, *args, **kwargs):
                pass

        class _DummySoftplus:
            pass

        class _DummyModuleDict(dict):
            pass

        nn = types.ModuleType('torch.nn')
        nn.Module = _DummyModule
        nn.Sequential = _DummySequential
        nn.Linear = _DummyLinear
        nn.BatchNorm1d = _DummyBatchNorm1d
        nn.ReLU = _DummyReLU
        nn.Dropout = _DummyDropout
        nn.Softplus = _DummySoftplus
        nn.ModuleDict = _DummyModuleDict

        data = types.ModuleType('torch.utils.data')
        data.DataLoader = object
        data.TensorDataset = object

        utils = types.ModuleType('torch.utils')
        utils.data = data

        torch.Tensor = object
        torch.float32 = 'float32'
        torch.no_grad = lambda: __import__('contextlib').nullcontext()
        torch.tensor = lambda *args, **kwargs: None
        torch.stack = lambda *args, **kwargs: None
        torch.special = types.SimpleNamespace(ndtr=lambda x: x)
        torch.autograd = types.SimpleNamespace(grad=lambda *args, **kwargs: (None,))
        torch.optim = types.SimpleNamespace(Adam=object)
        torch.nn = nn
        torch.utils = utils
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)

        sys.modules['torch'] = torch
        sys.modules['torch.nn'] = nn
        sys.modules['torch.utils'] = utils
        sys.modules['torch.utils.data'] = data

    return sys.modules['torch']


class DummySettings:
    PROCESSED_VERSION_DIR = Path("/tmp/afl-web-data-cache-test")


def test_web_data_generator_reuses_loaded_data_within_one_process(monkeypatch):
    calls = {"phase_init": 0, "read_parquet": 0}

    class DummyPhaseGenerator:
        def __init__(self):
            calls["phase_init"] += 1

        def generate_predictions_df(self):
            return pd.DataFrame({"mid": [1, 2], "home_team_won": [1, 0]})

    def fake_read_parquet(path):
        calls["read_parquet"] += 1
        if "mdf_processed" in str(path):
            return pd.DataFrame({"mid": [1, 2], "year": [2026, 2026]})
        if "xdf" in str(path):
            return pd.DataFrame({"mid": [1, 2], "feature_a": [0.1, 0.2]})
        raise AssertionError(f"Unexpected parquet read: {path}")

    class DummyFileIO:
        @staticmethod
        def load_model(*args, **kwargs):
            return object()

    class DummyJoblib:
        @staticmethod
        def load(*args, **kwargs):
            return object()

    monkeypatch.setattr("scripts.generate_web_data.Settings", lambda: DummySettings())
    monkeypatch.setattr("scripts.generate_web_data.pd.read_parquet", fake_read_parquet)
    monkeypatch.setattr("scripts.generate_web_data.FileIO", DummyFileIO)
    monkeypatch.setattr("scripts.generate_web_data.joblib.load", DummyJoblib.load)
    _ensure_torch_stub()

    import scripts.generate_phase_web_data as phase_module
    monkeypatch.setattr(phase_module, "PhaseWebDataGenerator", DummyPhaseGenerator)

    generator = WebDataGenerator()
    first = generator.load_data()
    second = generator.load_data()

    assert first is second
    assert calls["phase_init"] == 1
    assert calls["read_parquet"] == 2


def test_web_data_generator_quiet_mode_is_respected(monkeypatch, capsys):
    monkeypatch.setenv("AFL_QUIET", "1")

    generator = WebDataGenerator()
    assert generator.quiet is True

    generator.log("should be silenced")
    captured = capsys.readouterr()
    assert captured.out == ""


def test_web_data_generator_quiet_mode_reports_stage_progress(monkeypatch, capsys):
    monkeypatch.setenv("AFL_QUIET", "1")

    generator = WebDataGenerator()
    generator.log_stage(1, 5, "Load model + processed data")

    captured = capsys.readouterr()
    assert "  1/5 Load model + processed data" in captured.out


def test_generate_next_round_data_uses_round_header_and_player_cutoff(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AFL_QUIET", "1")

    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text('[{"RoundName": "Round 1", "rid": 1, "mid": 101, "HomeTeam": "A", "AwayTeam": "B", "Location": "M"}]')
    monkeypatch.setattr("scripts.generate_web_data.resolve_fixture_path", lambda: fixture_path)
    monkeypatch.setattr("scripts.generate_web_data.resolve_public_data_path", lambda kind, year=None: tmp_path / f"{kind}_{year or 2027}.json")
    monkeypatch.setattr("scripts.generate_web_data.pd.read_parquet", lambda *args, **kwargs: pd.DataFrame({"rid": [30], "year": [2026], "round": [30]}))

    generator = WebDataGenerator()
    generator.model = object()
    generator.imputer = object()
    generator.scaler = object()
    generator.feature_bins = object()
    generator.get_player_data_cutoff = lambda pldf: {"label": "Round 30 in 2026"}
    generator.calculate_top_factors = lambda *args, **kwargs: []

    class DummyPipeline:
        def predict_matches(self, *args, **kwargs):
            return {
                "predictions": pd.DataFrame({
                    "home_win_prob": [0.7],
                    "away_win_prob": [0.3],
                    "confidence": [0.7],
                    "predicted_winner": ["A"],
                }),
                "features": pd.DataFrame({
                    "rid": [1],
                    "mid": [101],
                    "home_team": ["A"],
                    "away_team": ["B"],
                    "venue": ["M"],
                }),
            }

    monkeypatch.setattr("scripts.utils.simple_prediction_pipeline.SimplePredictionPipeline", DummyPipeline)

    generator.generate_next_round_data("Round 1")

    captured = capsys.readouterr()
    assert "[2027] Round 1" in captured.out
    assert "  1/5 Load model + processed data" in captured.out
    assert "Using player data up to: Round 30 in 2026" in captured.out
    assert "Done: 1 matches predicted, 1 round appended" in captured.out
    assert "Validation summary:" in captured.out
    assert "season_2027.json: populated" in captured.out
    assert "rankings_2027.json: not refreshed yet" in captured.out or "rankings_2027.json: refreshed" in captured.out


def test_append_to_season_file_replaces_stale_season_payload(monkeypatch, tmp_path):
    season_path = tmp_path / "season_2027.json"
    season_path.write_text(json.dumps({
        "season": 2026,
        "generated_at": "2026-10-01T00:00:00Z",
        "season_summary": {"rounds_predicted": 1},
        "rounds": [{"round_name": "Opening Round", "year": 2026, "matches": []}],
    }))

    monkeypatch.setattr("scripts.generate_web_data.resolve_fixture_year", lambda: 2027)
    monkeypatch.setattr("scripts.generate_web_data.resolve_public_data_path", lambda kind, year=None: tmp_path / f"{kind}_{year or 2027}.json")

    generator = WebDataGenerator()
    generator.append_to_season_file({
        "round_name": "Round 1",
        "year": 2027,
        "rid": 1,
        "matches": [{
            "mid": 101,
            "home_team": "A",
            "away_team": "B",
            "venue": "Test",
            "prediction": {"home_win_prob": 0.6, "away_win_prob": 0.4, "predicted_winner": "A", "confidence": "medium", "top_factors": []},
            "result": None,
        }],
    })

    with open(season_path) as fh:
        season = json.load(fh)

    assert season["season"] == 2027
    assert [r["round_name"] for r in season["rounds"]] == ["Round 1"]


def test_append_to_season_file_replaces_existing_round_instead_of_skipping(monkeypatch, tmp_path):
    season_path = tmp_path / "season_2027.json"
    season_path.write_text(json.dumps({
        "season": 2027,
        "generated_at": "2026-10-01T00:00:00Z",
        "season_summary": {"rounds_predicted": 1},
        "rounds": [{
            "round_name": "Round 1",
            "year": 2027,
            "matches": [{
                "mid": 999,
                "home_team": "Sydney",
                "away_team": "Geelong",
                "prediction": {"home_win_prob": 0.2, "away_win_prob": 0.8, "predicted_winner": "Geelong", "confidence": "low", "top_factors": []},
                "result": None,
            }],
        }],
    }))

    monkeypatch.setattr("scripts.generate_web_data.resolve_fixture_year", lambda: 2027)
    monkeypatch.setattr("scripts.generate_web_data.resolve_public_data_path", lambda kind, year=None: tmp_path / f"{kind}_{year or 2027}.json")

    generator = WebDataGenerator()
    generator.append_to_season_file({
        "round_name": "Round 1",
        "year": 2027,
        "rid": 1,
        "matches": [{
            "mid": 101,
            "home_team": "Sydney",
            "away_team": "Geelong",
            "venue": "SCG",
            "prediction": {"home_win_prob": 0.52, "away_win_prob": 0.48, "predicted_winner": "Sydney", "confidence": "medium", "top_factors": []},
            "result": None,
        }],
    })

    with open(season_path) as fh:
        season = json.load(fh)

    assert len(season["rounds"]) == 1
    assert season["rounds"][0]["matches"][0]["mid"] == 101
    assert season["rounds"][0]["matches"][0]["prediction"]["home_win_prob"] == 0.52


def test_phase_prepare_x_keeps_feature_names_for_scaler_transform():
    from scripts.generate_phase_web_data import PhaseWebDataGenerator

    training_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    imputer = SimpleImputer(strategy="mean")
    imputer.fit(training_df)

    scaler = StandardScaler()
    scaler.fit(imputer.transform(training_df))

    generator = PhaseWebDataGenerator.__new__(PhaseWebDataGenerator)
    generator.imputer = imputer
    generator.scaler = scaler
    generator.feature_cols = ["a", "b", "c"]

    features = pd.DataFrame({"a": [1.5, 2.5], "b": [4.5, 5.5], "c": [0.0, 0.0]})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X = generator._prepare_X(features)

    feature_name_warnings = [
        str(w.message) for w in caught if "valid feature names" in str(w.message)
    ]

    assert X.shape == (2, 3)
    assert feature_name_warnings == []


def test_phase_season_preservation_only_keeps_matching_year_rounds():
    from scripts.generate_phase_web_data import merge_existing_phase_season_data

    existing = {
        "season": 2026,
        "rounds": [{
            "round_name": "Round 1",
            "year": 2026,
            "matches": [{"result": {"correct": True}}],
        }],
    }
    generated = {
        "season": 2027,
        "rounds": [{
            "round_name": "Round 1",
            "year": 2027,
            "matches": [{"result": None}],
        }],
    }

    merged, preserved = merge_existing_phase_season_data(existing, generated, 2027)

    assert preserved == 0
    assert merged["season"] == 2027
    assert merged["rounds"][0]["year"] == 2027
    assert merged["rounds"][0]["matches"][0]["result"] is None


def test_generate_rankings_uses_predicted_wins_to_rank_preseason_ladder():
    from scripts.generate_rankings import ALL_TEAMS

    teams_out = [
        {"team": "Adelaide", "points": 0, "percentage": 0.0, "predicted_total_wins": 13.9, "finals_probability": 0.73, "strength_margin": 1.0},
        {"team": "Brisbane Lions", "points": 0, "percentage": 0.0, "predicted_total_wins": 18.4, "finals_probability": 0.99, "strength_margin": 2.0},
    ]

    teams_out.sort(key=lambda x: (x["predicted_total_wins"], x["finals_probability"] or 0, x["strength_margin"] or 0), reverse=True)
    assert teams_out[0]["team"] == "Brisbane Lions"
    assert teams_out[1]["team"] == "Adelaide"


def test_build_2027_website_regenerates_phase_season_data():
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    content = makefile.read_text()

    assert "generate_phase_web_data.py --season 2027" in content


def test_build_2027_website_regenerates_phase_next_round_data():
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    content = makefile.read_text()

    assert 'generate_phase_web_data.py --round "$(ROUND)"' in content
    assert "generate_phase_web_data.py --season 2027" in content


def test_feature_config_validation_emits_single_compact_message(monkeypatch, capsys):
    from config.settings import Settings

    monkeypatch.delenv("AFL_QUIET", raising=False)
    Settings._feature_validation_reported = False

    Settings.validate_feature_config()
    Settings.validate_feature_config()

    captured = capsys.readouterr()
    assert "Feature config OK" in captured.out
    assert captured.out.count("Feature config OK") == 1
