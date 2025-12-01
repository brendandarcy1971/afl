# AFL Predictions Web Dashboard

## Architecture

The web dashboard uses an **on-demand prediction architecture** to ensure all predictions are calculated correctly using only historical data available up to each round.

### Components

1. **Flask API** (`api/app.py`)
   - Generates predictions on-demand for each round
   - Uses `SimplePredictionPipeline` to calculate features dynamically
   - Ensures no look-ahead bias by only using data up to the target round

2. **React Frontend** (`web/`)
   - Fetches round list on startup
   - Requests predictions from API when user selects a round
   - Shows loading state while predictions are calculated

### Why This Approach?

**Problem**: Pre-computing all predictions using xdf.parquet creates look-ahead bias because features are calculated using all historical data at once.

**Solution**: Calculate predictions on-the-fly for each round, using only data available up to that point. This matches exactly how `predict.py` works.

## Running the Dashboard

### Option 1: Using the start script

```bash
./scripts/start_web.sh
```

This starts both the API and React development server.

### Option 2: Manual start

**Terminal 1 - Start API:**
```bash
python3 api/app.py --port 5001
```

**Terminal 2 - Start React:**
```bash
cd web
npm start
```

The dashboard will be available at:
- **Web UI**: http://localhost:3000
- **API**: http://localhost:5001

## API Endpoints

### `GET /api/health`
Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "service": "afl-predictions-api"
}
```

### `GET /api/rounds`
Get list of all available rounds.

**Response:**
```json
{
  "rounds": [
    {
      "rid": 1,
      "round_num": 1,
      "year": 1897,
      "match_count": 4
    },
    ...
  ]
}
```

### `GET /api/predict/round/<rid>`
Generate predictions for a specific round.

**Parameters:**
- `rid`: Round ID to predict

**Response:**
```json
{
  "rid": 3012,
  "round_num": 24,
  "year": 2025,
  "matches": [
    {
      "mid": 6011,
      "home_team": "Essendon",
      "away_team": "St Kilda",
      "venue": "Docklands",
      "prediction": {
        "predicted_winner": "Essendon",
        "home_win_prob": 0.535,
        "away_win_prob": 0.465,
        "confidence": "low"
      },
      "result": {
        "winning_team": "St Kilda",
        "home_score": "11.9 (75)",
        "away_score": "11.11 (77)",
        "margin": 2,
        "correct": false
      }
    },
    ...
  ],
  "summary": {
    "total_matches": 9,
    "completed": 9,
    "correct": 3,
    "accuracy": 33.3
  }
}
```

## Performance

- **First prediction per round**: ~2-5 seconds (feature generation + model inference)
- **Cached rounds**: Consider adding caching for frequently accessed rounds
- **Total rounds**: 848 rounds from 1897-2025

## Correctness Verification

To verify predictions match the command-line script:

```bash
# Generate prediction via script
python3 scripts/predict.py --mid 6011

# Check prediction via API
curl http://localhost:5001/api/predict/round/3012 | jq '.matches[] | select(.mid==6011)'
```

Both should show identical predictions.

## Development Notes

### Adding Caching (Optional)

For better performance, consider caching predictions:

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def get_round_predictions(rid):
    # Prediction logic here
    pass
```

### Environment Variables

- `REACT_APP_API_URL`: API base URL (default: http://localhost:5001)

Example for production:
```bash
REACT_APP_API_URL=https://api.example.com npm run build
```

## Deployment

### Production Considerations

1. **Use production WSGI server** (gunicorn, uwsgi) instead of Flask dev server
2. **Add Redis caching** for predictions
3. **Set up CORS properly** for production domain
4. **Use environment variables** for configuration
5. **Consider rate limiting** to prevent API abuse

### Example Production Setup

**API with Gunicorn:**
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5001 api.app:app
```

**React Build:**
```bash
cd web
REACT_APP_API_URL=https://your-api-url.com npm run build
```

Then serve the `web/build` directory with nginx or similar.

## Troubleshooting

### API won't start
- Check if Flask is installed: `python3 -c "import flask"`
- Install if needed: `pip3 install --break-system-packages flask flask-cors`
- Check if port 5001 is available: `lsof -i :5001`

### React can't connect to API
- Verify API is running: `curl http://localhost:5001/api/health`
- Check browser console for CORS errors
- Ensure `REACT_APP_API_URL` matches API address

### Predictions don't match report
- Verify both are using the same model: Check timestamps of model.pkl
- Ensure data has been reprocessed: `python3 scripts/process_data.py`
- Retrain model if needed: `PYTHONPATH=. python3 scripts/utils/training_pipeline.py`
