# Predicting 2026 AFL Matches

This guide explains how to use the 2026 fixture data to generate predictions for the upcoming season.

## Quick Start

### Predict Opening Round 2026
```bash
python3 scripts/predict_2026.py --round opening
```

### Predict Round 1 2026
```bash
python3 scripts/predict_2026.py --round 1
```

### Predict All Available 2026 Rounds
```bash
python3 scripts/predict_2026.py --all
```

## How It Works

The prediction system uses:

1. **Fixture Data**: Located in [data/raw/2026_fixtures.py](../data/raw/2026_fixtures.py)
   - Contains match details (teams, venues, dates)
   - Structured as Python dictionaries

2. **Prediction Script**: [scripts/predict_2026.py](../scripts/predict_2026.py)
   - Loads fixtures from the data file
   - Converts them to the format expected by the prediction pipeline
   - Generates predictions using the trained model

3. **Prediction Pipeline**: Uses `SimplePredictionPipeline`
   - Engineers features based on historical data
   - Applies the trained logistic regression model
   - Generates win probabilities and confidence levels

## Fixture Data Format

The 2026 fixtures are stored in [data/raw/2026_fixtures.py](../data/raw/2026_fixtures.py):

```python
opening_round_2026 = {
    'round_num': 1,
    'round_name': 'Opening Round',
    'year': 2026,
    'matches': [
        {
            'date': '2026-03-05',
            'time': '7:30pm AEDT',
            'day': 'Thursday',
            'home_team': 'Sydney',
            'away_team': 'Carlton',
            'venue': 'SCG',
            'venue_city': 'Sydney',
            'traditional_land': 'Gadigal'
        },
        # ... more matches
    ]
}
```

## Using Predictions in Your Code

You can also use the prediction methods programmatically:

```python
from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline

# Initialize pipeline
pipeline = SimplePredictionPipeline()

# Define matches as (home_team, away_team, venue) tuples
matches = [
    ('Sydney', 'Carlton', 'SCG'),
    ('Gold Coast', 'Geelong', 'People First Stadium'),
    # ... more matches
]

# Generate predictions
result = pipeline.predict_matches(
    matches=matches,
    target_round=9001,  # Use high number for future rounds
    save_report=True
)

# Access results
predictions = result['predictions']
features = result['features']
```

## Output Files

When predictions are generated, several files are created in the `reports/` directory:

1. **Predictions CSV**: `2026_opening_round_predictions.csv`
   - Contains win probabilities for each match
   - Includes predicted winners and confidence levels

2. **Detailed Report**: `2026_opening_round_report_YYYYMMDD_HHMMSS.txt`
   - Comprehensive analysis of each match
   - Feature values used in predictions
   - Confidence levels and factors

## Command Line Options

### Basic Usage
```bash
python3 scripts/predict_2026.py [options]
```

### Options
- `--round {opening,1}`: Predict a specific round
  - `opening`: Opening Round (5 matches, March 5-8)
  - `1`: Round 1 (9 matches, March 12-15)
- `--all`: Predict all available rounds
- `--no-save`: Don't save results to files (display only)

### Examples

```bash
# Predict Opening Round and save results
python3 scripts/predict_2026.py --round opening

# Predict Round 1 without saving
python3 scripts/predict_2026.py --round 1 --no-save

# Predict all rounds
python3 scripts/predict_2026.py --all
```

## Understanding the Output

The prediction output includes:

1. **Match Details**: Teams, venue, date/time
2. **Win Probabilities**: Home and away team win percentages
3. **Predicted Winner**: Team with higher probability
4. **Confidence Level**:
   - High (≥90%)
   - Medium-High (≥80%)
   - Medium (≥70%)
   - Medium-Low (≥60%)
   - Low (<60%)
5. **Key Features**: Top factors influencing the prediction

### Example Output
```
================================================================================
🏈 AFL 2026 - Opening Round
================================================================================
Round Number: 1
Number of Matches: 5

Fixture:
   1. Thursday 2026-03-05: Sydney vs Carlton @ SCG
   2. Friday 2026-03-06: Gold Coast vs Geelong @ People First Stadium
   ...

================================================================================
Generating Predictions...
================================================================================

Match 1: Sydney vs Carlton @ SCG
  Predicted Winner: Sydney (65.3%)
  Confidence: Medium
  Away Win Probability: 34.7%
```

## Adding More Rounds

To add more 2026 rounds:

1. Edit [data/raw/2026_fixtures.py](../data/raw/2026_fixtures.py)
2. Add new round dictionaries following the same format
3. Update the script imports and command-line options

Example:
```python
round_2_2026 = {
    'round_num': 3,
    'year': 2026,
    'matches': [
        # ... add matches here
    ]
}
```

## Alternative: Using the Generic Predict Script

You can also use the generic prediction script with manual fixture input:

```python
from scripts.predict import predict_matches

matches = [
    ('Sydney', 'Carlton', 'SCG'),
    ('Gold Coast', 'Geelong', 'People First Stadium'),
]

predict_matches(
    matches=matches,
    round_name="Opening Round 2026",
    save_results=True,
    target_round=9001
)
```

## Troubleshooting

### Issue: Team name not recognized
- Ensure team names match exactly as they appear in historical data
- Common variations:
  - "GWS" or "Greater Western Sydney"
  - "Brisbane Lions" (not just "Brisbane")

### Issue: Venue not found
- Venue names should match historical venue names in the database
- Check [data/processed/v1/mdf_processed.parquet](../data/processed/v1/) for exact venue names

### Issue: Import errors
- Ensure you're running from the project root directory
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Verify the model has been trained: `make train`

## Related Scripts

- [scripts/predict.py](../scripts/predict.py): Generic prediction script
- [scripts/utils/simple_prediction_pipeline.py](../scripts/utils/simple_prediction_pipeline.py): Prediction pipeline implementation
- [api/app.py](../api/app.py): API server for web dashboard predictions

## Further Reading

- See [CLAUDE.md](../CLAUDE.md) for overall project architecture
- See training pipeline documentation for model details
- Check the web dashboard for interactive predictions
