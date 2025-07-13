#!/usr/bin/env python3
"""Command-line interface for data scraping."""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

sys.path.append(str(Path(__file__).parent.parent / "legacy_code"))
from game_scraper import MatchScraper
from player_scraper import PlayerScraper
from config import Settings


def main():
    parser = argparse.ArgumentParser(description="Scrape AFL match and player data")
    
    parser.add_argument(
        "--start_year", 
        type=int, 
        default=Settings.START_YEAR, 
        help="Starting year for scraping"
    )
    parser.add_argument(
        "--end_year", 
        type=int, 
        default=Settings.END_YEAR, 
        help="Ending year for scraping"
    )
    parser.add_argument(
        "--scrape_matches", 
        action="store_true", 
        help="Scrape match data"
    )
    parser.add_argument(
        "--scrape_players", 
        action="store_true", 
        help="Scrape player data"
    )
    
    args = parser.parse_args()
    
    settings = Settings()
    settings.ensure_directories()
    
    if args.scrape_matches:
        print(f"Scraping matches from {args.start_year} to {args.end_year}...")
        match_scraper = MatchScraper(args.start_year, args.end_year)
        match_scraper.scrape_all_matches(
            match_folder_path=str(settings.MATCHES_DIR),
            lineup_folder_path=str(settings.LINEUPS_DIR)
        )
        print("✓ Match scraping complete!")
    
    if args.scrape_players:
        print("Scraping player data...")
        player_scraper = PlayerScraper()
        player_scraper.scrape_all_players(
            folder_path=str(settings.PLAYERS_DIR)
        )
        print("✓ Player scraping complete!")
    
    if not args.scrape_matches and not args.scrape_players:
        print("No scraping action specified. Use --scrape_matches or --scrape_players")
        sys.exit(1)


if __name__ == "__main__":
    main()