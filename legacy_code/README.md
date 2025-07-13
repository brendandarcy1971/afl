# Legacy Code

This directory contains the original implementation files that have been refactored into the new modular structure.

## Files

- `game_scraper.py` - Original match scraper (still used by run_scraper.py)
- `player_scraper.py` - Original player scraper (still used by run_scraper.py)
- `helper_functions.py` - Original utility functions
- `main.py` - Original CLI entry point
- `combined_players.csv` - Sample data file from original processing

## Status

These files are kept for reference and backward compatibility. The scrapers are still functional and used by the new pipeline until they are fully refactored into the new structure.

## Migration Plan

1. Refactor scrapers into `src/data_ingestion/scrapers/`
2. Move helper functions to appropriate modules in `src/utils/`
3. Remove dependency on legacy code in `scripts/run_scraper.py`
4. Archive or remove this directory

## Note

Do not modify these files. All new development should happen in the new structure.