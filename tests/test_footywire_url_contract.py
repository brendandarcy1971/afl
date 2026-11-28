import importlib.util
from pathlib import Path


def load_scraper_module():
    project_root = Path(__file__).resolve().parents[1]
    module_path = project_root / "scripts" / "scrape_fw_match.py"
    spec = importlib.util.spec_from_file_location("scrape_fw_match", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_match_stats_url_uses_mid_parameter():
    module = load_scraper_module()

    assert module.build_match_stats_url(6037) == "https://www.footywire.com/afl/footy/ft_match_statistics?mid=11405"
    assert module.build_match_stats_url(6037, advv=True) == "https://www.footywire.com/afl/footy/ft_match_statistics?mid=11405&advv=Y"
