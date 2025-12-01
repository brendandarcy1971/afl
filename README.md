# 🏈 AFL Data Analysis

![AFL Data Analysis Banner Image](/assets/readme_banner.png)


<div align="center">
  <img src="https://img.shields.io/github/last-commit/akareen/AFL-Data-Analysis">
  <img src="https://img.shields.io/github/contributors/akareen/AFL-Data-Analysis">
  <img src="https://img.shields.io/github/stars/akareen/AFL-Data-Analysis?style=social">
  <img src="https://img.shields.io/github/forks/akareen/AFL-Data-Analysis?style=social">
</div>

<br>

A production-ready machine learning platform for Australian Football League (AFL) match prediction. This system processes historical AFL data (1897-2025), engineers features from player and team performance, and trains a custom logistic regression model to predict match outcomes.

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Data](#-data)
- [Model Performance](#-model-performance)
- [Development](#-development)
- [Contributing](#-contributing)
- [License](#-license)

## 🔦 Overview

This platform transforms raw AFL statistics into actionable predictions through a modular pipeline architecture:

1. **Data Processing**: Transforms raw CSV data into optimized Parquet format
2. **Feature Engineering**: Calculates rolling statistics, team differentials, and performance metrics
3. **Model Training**: Custom logistic regression with L1 regularization and optional calibration
4. **Prediction**: Generate match predictions with confidence intervals
5. **Reporting**: Comprehensive analysis reports with feature importance and model diagnostics

**Key Statistics:**
- 682,000+ player performance records
- 15,000+ historical matches (1897-2025)
- 5,700+ players tracked
- 50+ engineered features
- ~56% prediction accuracy (competitive for sports)

## ✨ Features

### Production-Ready Architecture
- **Modular Design**: Separated concerns with clear interfaces between components
- **DRY Principles**: Centralized utilities eliminate code duplication
- **Type Safety**: Comprehensive type hints and validation
- **Error Handling**: Graceful degradation with detailed logging
- **Version Control**: Data versioning with Parquet format for efficiency

### Advanced ML Pipeline
- **Custom Logistic Regression**: L1 regularization with proximal gradient descent
- **Feature Engineering**: Rolling averages, team differentials, travel metrics, z-scores
- **Calibration**: Isotonic and Platt scaling for probability calibration
- **Cross-Validation**: Stratified and time-series CV with stability analysis
- **Hyperparameter Tuning**: Grid search with comprehensive result tracking

### Performance Optimized
- **Fast Processing**: <1 second data processing and model training
- **Memory Efficient**: 76MB peak memory usage
- **Batch Operations**: Vectorized computations with NumPy/Pandas
- **Incremental Updates**: Process only new data for rapid updates

## 🏗️ Architecture

```
AFL-Data-Analysis/
├── config/                    # Configuration management
│   ├── settings.py           # Centralized settings
│   ├── columns.py            # Feature definitions
│   └── constants.py          # Static values and mappings
├── src/                       # Core application code
│   ├── data_processing/      # Data transformation modules
│   │   ├── transformers/     # Data cleaning and preparation
│   │   └── feature_engineering/  # Feature calculation
│   ├── models/               # ML model implementations
│   │   ├── logistic_model.py # Custom logistic regression
│   │   └── model_utils.py    # Evaluation and metrics
│   └── utils/                # Shared utilities
│       ├── data_loaders.py   # Centralized data loading
│       ├── feature_preparation.py  # Unified feature prep
│       └── file_io.py        # File operations
├── scripts/                   # CLI scripts and automation
│   ├── utils/                # Pipeline implementations
│   │   ├── training_pipeline.py
│   │   ├── simple_prediction_pipeline.py
│   │   └── reporting_pipeline.py
│   ├── process_data.py       # Data processing entry point
│   ├── report.py             # Report generation
│   └── predict.py            # Match prediction
├── data/                      # Data storage (versioned)
│   ├── raw/                  # Original CSV files
│   └── processed/v1/         # Processed Parquet files
├── tests/                     # Comprehensive test suite
│   ├── unit/                 # Unit tests
│   └── integration/          # Integration tests
└── reports/                   # Generated analysis reports
```

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/akareen/AFL-Data-Analysis.git
   cd AFL-Data-Analysis
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up the project:**
   ```bash
   make setup
   ```

### Complete Pipeline

Run the full pipeline from raw data to trained model with reports:

```bash
# Complete pipeline
make all

# Or run individual steps:
make process    # Process raw data → parquet
make train      # Train model
make test       # Run test suite
make report     # Generate reports
```

## 📖 Usage

### Data Processing

Transform raw CSV data into processed features:

```bash
# Process all data
python3 scripts/process_data.py

# Data is saved to: data/processed/v1/
# - xdf.parquet      (features)
# - ydf.parquet      (targets)
# - mdf_processed.parquet  (match metadata)
# - pldf_processed.parquet (player data)
```

### Model Training

Train the prediction model:

```bash
# Basic training
make train

# With cross-validation
python3 -c "from scripts.utils.training_pipeline import TrainingPipeline; \
            pipeline = TrainingPipeline(use_cross_validation=True); \
            pipeline.run()"

# With hyperparameter tuning
python3 scripts/hyperparameter_tuning.py
```

### Generating Reports

Create comprehensive analysis reports:

```bash
# Full report (training + analysis)
python3 scripts/report.py

# Skip training, use existing model
python3 scripts/report.py --reports-only

# Skip hyperparameter tuning
python3 scripts/report.py --skip-tuning

# Only detailed report
python3 scripts/report.py --only-detailed
```

### Making Predictions

Predict match outcomes:

```bash
# Predict specific match by ID
python3 scripts/predict.py --predict --mid 15106

# Predict all matches in a round
python3 scripts/predict.py --predict --target-round 3018

# Generate prediction features only
python3 scripts/predict.py --features
```

### Configuration

Customize behavior in `config/settings.py`:

```python
# Feature engineering
ROLLING_WINDOW = 20              # Rolling average window (rounds)
USE_ZSCORE_FEATURES = True       # Enable z-score normalization

# Feature selection
CONTINUOUS_FEATURES = [          # Features kept continuous
    'net_advantage_count'
]
BINNING_METHOD = 'quantile'      # Binning: 'quantile' or 'fixed'
N_QUANTILE_BINS = 5             # Number of bins for quantile method

# Model hyperparameters
LEARNING_RATE = 0.01
L1_REGULARIZATION = 0.1
MAX_ITERATIONS = 1000
BATCH_SIZE = 32

# Calibration
ENABLE_CALIBRATION = True
CALIBRATION_METHOD = 'isotonic'  # 'isotonic' or 'platt'
```

## 📊 Data

### Match Data

Historical match data from 1897-2025:

**Key Columns:**
- `year`, `round_num`, `venue`, `date`
- `team_1_team_name`, `team_2_team_name` (home/away)
- Quarterly scores: `team_X_qN_goals`, `team_X_qN_behinds`
- Final scores: `team_X_final_goals`, `team_X_final_behinds`
- `winning_team`, `margin`

Example: [matches_2023.csv](data/raw/matches/matches_2023.csv)

### Player Data

Performance statistics for 5,700+ players:

**Key Metrics:**
- Basic: kicks, marks, handballs, disposals, goals, behinds
- Advanced: tackles, clearances, inside_50s, rebound_50s
- Contested: contested_possessions, contested_marks
- Other: hit_outs, clangers, free_kicks_for/against

Example: [bontempelli_marcus_performance.csv](data/raw/players/bontempelli_marcus_24111995_performance_details.csv)

### Engineered Features

The platform creates 50+ features including:

- **Rolling Averages**: 6-game rolling stats for fantasy points, disposals, etc.
- **Team Differentials**: Net advantage between home/away teams
- **Z-Scores**: Standardized performance relative to league average
- **Binary Features**: Travel indicator, recent form, experience
- **Aggregate Metrics**: Net advantage count across multiple features

### Data Sources

- **Match & Player Data**: [AFL Tables](https://afltables.com/afl/afl_index.html)
- **Historical Odds**: [AusSportsBetting](https://www.aussportsbetting.com/data/historical-afl-results-and-odds-data/)

## 📈 Model Performance

### Accuracy Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Test Accuracy** | 56.4% | Overall prediction accuracy |
| **Log Loss** | 0.683 | Probability calibration quality |
| **Top 10% Confidence** | 61.8% | Accuracy on most confident predictions |
| **Top 30% Confidence** | 62.4% | Accuracy on high confidence predictions |

### Benchmarks

Sports prediction benchmarks:
- **Coin Flip**: 50% (random baseline)
- **Home Team Always Wins**: 55% (naive baseline)
- **This Model**: 56.4% (competitive performance)
- **Vegas Odds**: ~60% (professional bookmakers)

### System Performance

| Component | Performance | Details |
|-----------|-------------|---------|
| Data Processing | <1 second | Transform 682K records |
| Model Training | <1 second | Fit on 6K matches |
| Memory Usage | 76MB peak | Efficient operations |
| Test Suite | 100% pass | Full coverage |

### Feature Importance

Top predictive features (L1 regularization):
1. **Net Fantasy 6**: Rolling fantasy point differential
2. **Net Team Won**: Recent win/loss differential
3. **Net Team Margin**: Average margin differential
4. **Away Team Travel**: Interstate travel indicator
5. **Net Advantage Count**: Overall performance edge

## 🛠️ Development

### Project Structure

The codebase follows strict DRY principles with centralized utilities:

- **Data Loaders** (`src/utils/data_loaders.py`): Single source for all data loading
- **Feature Preparation** (`src/utils/feature_preparation.py`): Unified train/predict feature pipeline
- **File I/O** (`src/utils/file_io.py`): Centralized file operations

### Testing

Run the comprehensive test suite:

```bash
# All tests
make test
pytest tests/

# Specific test categories
pytest tests/unit/           # Unit tests
pytest tests/integration/    # Integration tests

# With coverage
pytest --cov=src tests/
```

### Code Quality

The project maintains high code quality standards:

- **Type Hints**: Full type annotations throughout
- **Docstrings**: Comprehensive documentation for all public APIs
- **Error Handling**: Graceful degradation with detailed logging
- **Validation**: Data validation at all pipeline stages
- **DRY**: No code duplication, centralized utilities

### Making Changes

1. **Configuration Changes**: Edit `config/settings.py`
2. **Feature Engineering**: Modify `src/data_processing/feature_engineering/`
3. **Model Changes**: Update `src/models/logistic_model.py`
4. **Pipeline Changes**: Adjust `scripts/utils/*_pipeline.py`
5. **Run Tests**: Always run `make test` before committing

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Report Issues**: Found a bug? Open an issue with details
2. **Suggest Features**: Have an idea? Start a discussion
3. **Submit PRs**: Fork, branch, commit, and PR
4. **Improve Docs**: Documentation improvements always appreciated

**Development Workflow:**
```bash
# Fork and clone
git checkout -b feature/your-feature

# Make changes and test
make test

# Commit and push
git commit -m "Add: your feature description"
git push origin feature/your-feature

# Open PR on GitHub
```

## ⚖️ License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

**Built with**: Python 3.13, scikit-learn, pandas, numpy, and lots of AFL passion 🏈

For questions or support, please open an issue on GitHub.
