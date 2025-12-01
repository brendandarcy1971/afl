# AFL Data Scraping Guide

This guide explains how to use the improved scraping system with smart skip logic.

## Overview

The scraping system has been enhanced to efficiently scrape AFL data from [AFL Tables](https://afltables.com) while **automatically skipping data that has already been scraped**. This makes it much faster to update your dataset with only new data.

## Quick Start

### Scrape Only New Data (Recommended)

```bash
# Scrape new matches and players (automatically skips existing)
make scrape

# Or use the script directly
python3 scripts/run_scraper.py --scrape_matches --scrape_players
```

### Scrape Recent Years Only

```bash
# Scrape only 2024-2025 matches
python3 scripts/run_scraper.py --scrape_matches --start_year 2024 --end_year 2025

# Scrape 2025 data only
python3 scripts/run_scraper.py --scrape_matches --start_year 2025 --end_year 2025
```

### Scrape Specific Players

```bash
# Scrape only players with last names starting with A or B
python3 scripts/run_scraper.py --scrape_players --letters A B

# Scrape all players starting with Z (for testing)
python3 scripts/run_scraper.py --scrape_players --letters Z
```

## Command-Line Options

### Basic Options

| Option | Description | Example |
|--------|-------------|---------|
| `--scrape_matches` | Scrape match data | `--scrape_matches` |
| `--scrape_players` | Scrape player data | `--scrape_players` |
| `--start_year YYYY` | Starting year (default: 2004) | `--start_year 2020` |
| `--end_year YYYY` | Ending year (default: 2025) | `--end_year 2025` |
| `--no-skip` | Force re-scrape existing data | `--no-skip` |
| `--letters A B C` | Scrape specific player letters | `--letters A B C` |

### View All Options

```bash
python3 scripts/run_scraper.py --help
```

## How Skip Logic Works

### Match Scraping

The scraper checks if a file `matches_YYYY.csv` already exists:
- **Exists**: Skips that year entirely
- **Doesn't exist**: Scrapes all matches for that year

Example output:
```
⏭️  Skipping year 2023 (already exists)
⏭️  Skipping year 2024 (already exists)
🏈 Processing year: 2025
   Found 198 matches
✅ Saved matches_2025.csv (198 matches)
```

### Player Scraping

The scraper checks if a player's performance file already exists:
- **Exists**: `lastname_firstname_DDMMYYYY_performance_details.csv` → Skips
- **Doesn't exist**: Scrapes player data

For lineups, the scraper **merges** new data with existing lineup files.

## Common Use Cases

### 1. Daily/Weekly Updates

**Scenario**: You want to update your dataset with the latest matches and any new players.

```bash
# This will only scrape new data
make scrape
```

**Result**:
- Existing matches: Skipped
- New matches: Scraped
- Existing players: Skipped
- New players: Scraped

### 2. Update Only Recent Years

**Scenario**: You only care about recent seasons (e.g., 2023-2025).

```bash
python3 scripts/run_scraper.py --scrape_matches --start_year 2023 --end_year 2025
```

**Result**: Skips 2023-2024 if they exist, scrapes 2025 if new.

### 3. Add New Players Only

**Scenario**: Match data is up-to-date, but you want to check for new players.

```bash
python3 scripts/run_scraper.py --scrape_players
```

**Result**: Only scrapes players who don't have existing files (~13,254 players already exist).

### 4. Force Re-scrape Everything

**Scenario**: You suspect data corruption or want to refresh everything.

```bash
# WARNING: This will re-download everything (very slow!)
python3 scripts/run_scraper.py --scrape_matches --scrape_players --start_year 2020 --end_year 2025 --no-skip
```

**Result**: Re-scrapes all data regardless of existing files.

### 5. Test Scraping with Limited Data

**Scenario**: You want to test the scraper without scraping thousands of players.

```bash
# Test with just players starting with 'Z' (smaller dataset)
python3 scripts/run_scraper.py --scrape_players --letters Z
```

## Expected Performance

### With Skip Logic (Default)

| Task | Time (Estimate) |
|------|-----------------|
| Check 129 match years | < 5 seconds |
| Check 13,254 players | < 10 seconds |
| Scrape 1 new year | ~2-5 minutes |
| Scrape 100 new players | ~3-5 minutes |

### Without Skip Logic (`--no-skip`)

| Task | Time (Estimate) |
|------|-----------------|
| Scrape 129 years (1897-2025) | ~6-10 hours |
| Scrape all ~13,000 players | ~8-12 hours |
| **Total**: Full re-scrape | **~14-22 hours** |

**💡 Tip**: Always use skip logic unless you have a specific reason not to!

## Current Dataset Status

Based on your existing data:

- **Match Data**: 129 years (1897-2025) ✅
- **Player Data**: 13,254 players ✅
- **Lineup Data**: Multiple team lineups ✅

## Scraper Architecture

### Files

- **[scripts/run_scraper.py](../scripts/run_scraper.py)**: CLI entry point
- **[src/data_ingestion/scrapers/game_scraper.py](../src/data_ingestion/scrapers/game_scraper.py)**: Match scraper with skip logic
- **[src/data_ingestion/scrapers/player_scraper.py](../src/data_ingestion/scrapers/player_scraper.py)**: Player scraper with skip logic
- **[src/data_ingestion/scrapers/base_scraper.py](../src/data_ingestion/scrapers/base_scraper.py)**: Base scraper class

### Output Locations

```
data/raw/
├── matches/
│   ├── matches_1897.csv
│   ├── matches_1898.csv
│   └── ... (129 files)
├── players/
│   ├── smith_john_01011990_performance_details.csv
│   ├── smith_john_01011990_personal_details.csv
│   └── ... (26,508 files: 13,254 × 2)
└── lineups/
    ├── team_lineups_adelaide.csv
    ├── team_lineups_brisbane_bears.csv
    └── ... (multiple teams)
```

## Troubleshooting

### Issue: "No scraping action specified"

**Solution**: You must specify either `--scrape_matches` or `--scrape_players` (or both).

```bash
# Wrong
python3 scripts/run_scraper.py --start_year 2024

# Correct
python3 scripts/run_scraper.py --scrape_matches --start_year 2024
```

### Issue: Scraper seems stuck

**Cause**: Web scraping is inherently slow due to network requests and rate limiting.

**Solution**:
- Be patient (especially for player scraping)
- Check your internet connection
- The scraper prints progress every 50 players

### Issue: Want to re-scrape specific year

**Solution**: Delete the specific file and run scraper:

```bash
# Delete 2025 matches
rm data/raw/matches/matches_2025.csv

# Re-scrape 2025
python3 scripts/run_scraper.py --scrape_matches --start_year 2025 --end_year 2025
```

### Issue: Scraper fails with connection error

**Cause**: AFL Tables website might be temporarily down or blocking requests.

**Solution**:
- Wait a few minutes and try again
- Check if https://afltables.com is accessible in your browser
- The scraper includes rate limiting to be respectful to the server

## Rate Limiting & Ethics

The scrapers include built-in rate limiting:
- **1 second delay** between requests
- **Respectful User-Agent** header
- Only scrapes publicly available data

Please use responsibly and don't modify the rate limits to scrape faster.

## Next Steps

After scraping new data:

1. **Process the data**:
   ```bash
   make process
   ```

2. **Train the model**:
   ```bash
   make train
   ```

3. **Run the full pipeline**:
   ```bash
   make all
   ```

## Legacy Scrapers

The original scrapers are preserved in `legacy_code/`:
- `legacy_code/game_scraper.py` (original)
- `legacy_code/player_scraper.py` (original)

The new scrapers in `src/data_ingestion/scrapers/` are enhanced versions with skip logic.
