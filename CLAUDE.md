# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Core Workflow
```bash
# Complete pipeline from raw data to trained model
make all

# Individual steps
make process       # Process raw data into features
make train         # Train logistic regression model
make train-cv      # Train model with cross-validation
make test          # Run all tests
make validate      # Validate data processing only
```

### Testing
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/unit/
pytest tests/integration/

# Run with coverage
pytest --cov=src tests/
```

### Predictions
```bash
# Generate predictions for a specific round
python scripts/predict.py --rid <round_id>

# Generate prediction report for a round
python scripts/generate_prediction_report.py --rid <round_id>

# Generate matches for a round
python scripts/generate_matches_for_round.py --year <year> --round <round>
```

### Reports & Analysis
```bash
make report-all       # Generate all reports (archived scripts)
python scripts/report.py  # Generate model analysis reports
```

### Data Scraping (if needed)
```bash
make scrape           # Scrape new match and player data
```

## Architecture Overview

This is a production-ready AFL data analysis platform with a modular pipeline architecture that processes historical match and player data from 1897-2025.

### Pipeline Architecture

The system uses a **sequential pipeline pattern** where data flows through distinct transformation stages:

1. **Raw Data** → CSVs in `data/raw/{matches,players,lineups}/`
2. **Transformers** → `src/data_processing/transformers/` convert raw data to normalized format
3. **Feature Engineering** → `src/data_processing/feature_engineering/` creates ML features
4. **Processed Data** → Parquet files in `data/processed/v1/` with versioning
5. **Model Training** → `pipelines/training_pipeline.py` trains and evaluates model
6. **Predictions** → `scripts/predict.py` generates match outcome predictions

### ID System

The codebase uses a hierarchical ID system for consistent data relationships:

- **RID** (Round ID): Unique identifier for each round (e.g., 202405 for 2024 Round 5)
- **MID** (Match ID): Unique identifier for each match within a round
- **LID** (Lineup ID): Unique identifier for team lineups

All ID mappings are stored as JSON in `data/processed/v1/` for transparency.

### Configuration System

All settings are centralized in `config/`:

- **settings.py**: Paths, hyperparameters, feature weights, binning configurations
- **mappings.py**: Venue/team/round type mappings and travel calculations
- **columns.py**: Data schemas and feature definitions

Key configuration decisions:
- Features can be configured as continuous (scaled) or binned (categorical) via `CONTINUOUS_FEATURES` and `BINNED_FEATURES`
- Rolling window size defaults to 20 games
- Data versioning via `CURRENT_VERSION` (currently "v1")

### Feature Engineering Strategy

The `TeamFeatureEngineer` aggregates player-level statistics to team-level features:

1. **Aggregate stats**: Sum of player rolling averages (fantasy scores, disposals, etc.)
2. **Recent form**: Team performance in last N games (wins, margins, scoring shots)
3. **Differentials**: Home vs Away team differences (prefixed with `net_`)
4. **Binary features**: Travel indicators, venue factors

Features are binned using custom thresholds defined in `settings.py` to capture non-linear relationships.

### Model Architecture

**Custom Logistic Regression** with:
- L1 regularization for feature selection
- Mini-batch gradient descent
- Top-K confidence sampling during training
- Polynomial features (degree=1 with bias)

Training process:
1. Load processed features (`xdf.parquet`) and targets (`ydf.parquet`)
2. Filter matches after MID 300 for stability
3. Apply mean imputation for missing values
4. Scale continuous features, bin and one-hot encode categorical features
5. 80/20 train-test split with stratification
6. Save model, metrics, and preprocessors (imputer, scaler, one-hot encoder)

### Data Versioning

Processed data is versioned in `data/processed/v{N}/` to enable:
- Reproducibility of analyses
- A/B testing of processing changes
- Rollback capabilities

To create a new version:
1. Update `CURRENT_VERSION` in `config/settings.py`
2. Run `make process` to regenerate processed data
3. Run `make train` to train model on new version

### Key Scripts

- **pipelines/data_pipeline.py**: Orchestrates all data processing (Player → Match → Lineup → Features)
- **pipelines/training_pipeline.py**: End-to-end ML training with cross-validation support
- **pipelines/simple_prediction_pipeline.py**: Generates predictions for new matches
- **scripts/predict.py**: CLI for match predictions by round ID
- **scripts/hyperparameter_tuning.py**: Grid search for optimal model parameters

### Testing Structure

Tests are organized by type:
- `tests/unit/`: Component-level tests
- `tests/integration/`: Pipeline integration tests
- `tests/fixtures/`: Shared test data

## Common Development Patterns

### Adding New Features

1. Update feature calculation in `src/data_processing/feature_engineering/team_features.py`
2. Add feature name to `FEATURE_CONTINUOUS` or `FEATURE_BINARY` in `config/columns.py`
3. Configure as continuous or binned in `config/settings.py`
4. Increment `CURRENT_VERSION` in settings
5. Run `make process && make train` to regenerate data and model

### Making Predictions

The prediction workflow requires:
1. Match details (home team, away team, venue)
2. Historical data processed (run `make process` if not done)
3. Trained model (run `make train` if not done)

Then use: `python scripts/predict.py --rid <round_id>`

### Changing Model Hyperparameters

Model hyperparameters are in `config/settings.py`:
- `LEARNING_RATE`: Gradient descent step size (default: 0.01)
- `BATCH_SIZE`: Mini-batch size (default: 256)
- `MAX_ITERATIONS`: Training iterations (default: 1000)
- `L1_REGULARIZATION`: L1 penalty strength (default: 0.1)
- `CONFIDENCE_PERCENTILE`: Top-K sampling threshold (default: 0.2)

After changing settings, run `make train` to retrain.
