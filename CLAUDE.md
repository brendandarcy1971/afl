# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Core Pipeline
```bash
make all           # Complete pipeline: process → train
make process       # Process raw data into features (data/processed/v1/)
make train         # Train logistic regression model
make train-cv      # Train with cross-validation
make validate      # Validate data processing only
make test          # Run all tests (pytest tests/)
make scrape        # Scrape new match and player data
```

### Testing
```bash
pytest tests/unit/
pytest tests/integration/
pytest tests/unit/test_something.py  # Single test file
pytest --cov=src tests/
```

### Predictions & Reports
```bash
python3 scripts/predict.py --rid <round_id>                          # e.g. --rid 202405
python3 scripts/predict_next_round.py --round "Opening Round"        # Predict a 2026 round
python3 scripts/predict_next_round.py --round "Round 1" --no-save
python3 scripts/generate_prediction_report.py --rid <round_id>
python3 scripts/generate_matches_for_round.py --year <year> --round <round>

# Generate web dashboard JSON (both predictions_data.json and next_round.json)
python3 scripts/generate_web_data.py --round "Opening Round"
python3 scripts/generate_web_data.py                                 # Skip next_round.json
```

### Web Frontend
```bash
cd web && npm start    # Dev server
cd web && npm build   # Production build
```

## Architecture Overview

AFL match prediction platform processing historical data from 1897–2025 (~682K player records, 15K+ matches).

### Data Flow

```
data/raw/{matches,players,lineups}/  →  Transformers  →  Feature Engineer  →  data/processed/v1/
                                                                                    ↓
                                              Training Pipeline  ←  xdf.parquet / ydf.parquet
                                                    ↓
                                            models/  (model.pkl + preprocessors)
                                                    ↓
                                         scripts/generate_web_data.py
                                                    ↓
                                         web/public/{predictions_data,next_round}.json
```

### Key Directories

- `src/data_processing/transformers/` — Raw CSV → normalized data (match, player, lineup)
- `src/data_processing/feature_engineering/team_features.py` — Core feature logic (rolling averages, differentials, z-scores, travel metrics)
- `src/models/logistic_model.py` — Custom logistic regression (not sklearn); handles L1 reg, mini-batch GD, top-K sampling
- `src/models/` — Also contains experimental Bradley-Terry variants: `feature_derived_bt.py`, `time_variant_bt.py`, `stacked_ensemble.py`, `confidence_weighted_ensemble.py`
- `pipelines/` — Experimental training scripts for the BT/ensemble models above
- `scripts/utils/` — Reusable pipeline utilities (training, prediction, reporting, calibration, CV)
- `web/src/` — React 19 dashboard with tabs: NextRound, Historical, Statistics, Trends, About

### Configuration (`config/`)

- `settings.py` — All hyperparameters and paths. **Key values**: batch_size=512, max_iterations=5000, learning_rate=0.01, L1=0.01, confidence_percentile=0.2, rolling_window=20, min_year_filter=1995. All features are currently binned (quantile, 5 bins); `CONTINUOUS_FEATURES` is empty.
- `columns.py` — Feature lists: `FEATURE_CONTINUOUS`, `FEATURE_BINARY`, `FEATURE_ZSCORE`; also expected data schemas.
- `mappings.py` — Venue/team city mappings, travel rules, round type codes (EF/QF/SF/PF/GF).

### ID System

- **RID** (Round ID): sequential integer mapped from `year * 100 + round_num`. Last historical RID is ~3018.
- **MID** (Match ID): sequential integer mapped from `rid_c * 100 + game_num_within_round`. Last historical MID is ~6036. Training filters to MID > 300 for stability.
- **LID** (Lineup ID): unique per team lineup

All ID mappings stored as JSON in `data/processed/v1/`.

### 2026 Fixture

`data/raw/2026_fixture_adjusted.json` — full 2026 season fixture with real `rid` and `mid` values continuing sequentially from historical data (RIDs 3019–3043, MIDs 6037–6243). Use `RoundName` (e.g. `"Opening Round"`, `"Round 1"`) to look up rounds. Generated from `data/raw/2026_fixture.json` via a one-off script.

### Feature Engineering

`TeamFeatureEngineer` produces team-level features by:
1. Aggregating player rolling averages (fantasy scores, disposals, etc.) with exponential decay (α=0.9)
2. Computing recent form: wins, margins, scoring shots over last N games
3. Creating `net_*` differentials (home minus away)
4. Binary flags: travel, inexperience penalties (games < 50)
5. `net_advantage_count`: count of features favouring the home team

### Training Pipeline

1. Load `xdf.parquet` + `ydf.parquet`
2. Filter MID > 300
3. Mean imputation → scale continuous features → quantile-bin + one-hot encode categoricals
4. 80/20 stratified train/test split
5. Isotonic regression calibration (configurable; `ENABLE_CALIBRATION = True`)
6. Save `model.pkl`, imputer, scaler, OHE, and metrics to `models/`

### Web Deployment

Static site on Vercel (no backend). Workflow:
1. Run `python scripts/generate_web_data.py --round "Round N"` to produce `web/public/predictions_data.json` and `web/public/next_round.json`
2. Commit JSON files and push → Vercel auto-deploys
3. Flask API (`api/app.py`) is **not** deployed; for local development only

Next-round fixtures come from `data/raw/2026_fixture_adjusted.json`. The `--round` arg identifies the round by `RoundName`. The real `rid` from the fixture is used as `target_round` (already > max historical rid, triggering future prediction mode in `TeamFeatureEngineer`).

### Adding New Features

1. Add calculation in `src/data_processing/feature_engineering/team_features.py`
2. Register in `config/columns.py` (`FEATURE_CONTINUOUS` or `FEATURE_BINARY`)
3. Configure binning/scaling in `config/settings.py`
4. Increment `CURRENT_VERSION` in `config/settings.py`
5. `make process && make train`
