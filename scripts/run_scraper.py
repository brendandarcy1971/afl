#!/usr/bin/env python3
"""
Command-line interface for efficient AFL data scraping.
Includes skip logic to avoid re-scraping existing data.
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data_ingestion.scrapers.game_scraper import MatchScraper
from src.data_ingestion.scrapers.player_scraper import PlayerScraper
from config import Settings


def main():
    parser = argparse.ArgumentParser(
        description="Scrape AFL match and player data (with smart skip logic)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Scrape only new matches for 2024-2025
  python scripts/run_scraper.py --scrape_matches --start_year 2024 --end_year 2025

  # Scrape only new players (skips existing)
  python scripts/run_scraper.py --scrape_players

  # Force re-scrape everything for 2024 (no skip)
  python scripts/run_scraper.py --scrape_matches --start_year 2024 --end_year 2024 --no-skip

  # Scrape only players with last names starting with A or B
  python scripts/run_scraper.py --scrape_players --letters A B

  # Scrape both matches and players for recent years
  python scripts/run_scraper.py --scrape_matches --scrape_players --start_year 2023 --end_year 2025
        """
    )

    parser.add_argument(
        "--start_year",
        type=int,
        default=Settings.START_YEAR,
        help=f"Starting year for scraping (default: {Settings.START_YEAR})"
    )
    parser.add_argument(
        "--end_year",
        type=int,
        default=Settings.END_YEAR,
        help=f"Ending year for scraping (default: {Settings.END_YEAR})"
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
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Force re-scrape even if data already exists"
    )
    parser.add_argument(
        "--letters",
        nargs="+",
        type=str,
        help="Specific letters to scrape for players (e.g., --letters A B C)"
    )

    args = parser.parse_args()

    settings = Settings()
    settings.ensure_directories()

    skip_existing = not args.no_skip

    if args.scrape_matches:
        print("\n" + "="*60)
        print("🏈 SCRAPING MATCH DATA")
        print("="*60)
        print(f"Years: {args.start_year} to {args.end_year}")
        print(f"Skip existing: {skip_existing}")
        print()

        match_scraper = MatchScraper(
            args.start_year,
            args.end_year,
            skip_existing=skip_existing
        )
        match_scraper.scrape_all_matches(
            match_folder_path=str(settings.MATCHES_DIR),
            lineup_folder_path=str(settings.LINEUPS_DIR)
        )
        print("\n✅ Match scraping complete!")

    if args.scrape_players:
        print("\n" + "="*60)
        print("👤 SCRAPING PLAYER DATA")
        print("="*60)
        print(f"Skip existing: {skip_existing}")
        if args.letters:
            print(f"Letters: {', '.join(args.letters)}")
        else:
            print("Letters: ALL (A-Z)")
        print()

        player_scraper = PlayerScraper(skip_existing=skip_existing)
        player_scraper.scrape_all_players(
            folder_path=str(settings.PLAYERS_DIR),
            letters=args.letters
        )
        print("\n✅ Player scraping complete!")

    if not args.scrape_matches and not args.scrape_players:
        print("❌ No scraping action specified. Use --scrape_matches or --scrape_players")
        print("   Run with --help for more information")
        sys.exit(1)

    print("\n" + "="*60)
    print("🎉 ALL SCRAPING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
