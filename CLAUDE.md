# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Core Workflow
```bash
# Complete pipeline from raw data to trained model
make all

# Individual steps
make process    # Process raw data into features
make train      # Train logistic regression model
make test       # Run all tests (unit, integration, performance)
make validate   # Validate data processing only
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

### Benchmarking & Reports
```bash
make benchmark        # Generate benchmarking report
make benchmark-train  # Train model with benchmarking
make export-csv       # Export metrics to CSV
make model-analysis   # Detailed model architecture & feature analysis
make report-all       # Generate all reports
```

### Automated Scripts
```bash
# Full pipeline with all reports
./scripts/run_full_analysis.sh

# Just train model and generate reports (assumes data is processed)
./scripts/run_reports_only.sh  

# Quick analysis of existing model
./scripts/quick_analysis.sh
```

## Architecture Overview

This AFL Data Analysis platform is a production-ready data science system that processes historical AFL match and player data. The architecture follows a modular pipeline design:

### Data Flow
1. **Raw Data** (CSV) → Located in `data/raw/` with subdirectories for matches, players, and lineups
2. **Data Processing** → Transformers in `src/data_processing/transformers/` convert raw data to features
3. **Feature Engineering** → `src/data_processing/feature_engineering/` adds rolling stats, fantasy scores, team differentials
4. **Processed Data** (Parquet) → Stored in `data/processed/v1/` with version control
5. **Model Training** → Custom logistic regression with L1 regularization in `src/models/`
6. **Predictions & Reports** → Generated in `reports/` directory

### Key Components

**Pipeline Orchestration** (`pipelines/`)
- `data_pipeline.py` - Coordinates all data processing steps in correct order
- `training_pipeline.py` - End-to-end ML pipeline from processed data to trained model

**Data Processing** (`src/data_processing/`)
- Transformers handle player stats, match results, and lineup data
- Feature engineering creates advanced metrics (rolling averages, team differentials, travel distances)
- Validators ensure data quality and type consistency

**Configuration** (`config/settings.py`)
- Centralized settings including paths, hyperparameters, and feature weights
- Version control for processed data (currently v1)
- Fantasy score calculation weights and binning configurations

**Model Implementation** (`src/models/`)
- Base model interface for extensibility
- Custom logistic regression with L1 regularization
- Prediction probabilities and confidence metrics

### Data Characteristics
- **Coverage**: 1897-2025 AFL matches, 5,700+ players
- **Volume**: 682,000+ player performance records, 15,000+ matches
- **Format**: Raw CSV converted to Parquet for efficiency
- **Features**: 50+ engineered features including rolling stats, fantasy scores, team metrics

### Performance Targets
- Data processing: <1 second
- Model training: <1 second
- Memory usage: <100MB peak
- Test accuracy: ~56% (competitive for sports prediction)

## Missing Components

Based on the README_DETAILED.md documentation, the following components are referenced but not yet implemented:

1. **inference_pipeline.py** - Prediction pipeline for making new predictions
2. **scripts/train_model.py** - Direct model training script

Note: The functionality for these components exists within other modules:
- Training is handled through `pipelines/training_pipeline.py`
- Inference code can be found in model classes but lacks a dedicated pipeline