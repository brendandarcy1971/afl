"""Improved player scraper with skip logic for already-scraped data."""

from typing import Dict, List, Optional
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
from pathlib import Path
import pandas as pd
import sys

# Import helper function from legacy code
sys.path.append(str(Path(__file__).parent.parent.parent.parent / "legacy_code"))
from helper_functions import get_soup


class PlayerScraper:
    """
    A class to scrape player data from the AFL Tables website.
    Enhanced with skip logic to avoid re-scraping existing players.
    """
    base_url: str = 'https://afltables.com/afl/stats/'
    player_letter_links: List[str] = [
        f'https://afltables.com/afl/stats/players{letter}_idx.html'
        for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    ]
    PLAYER_COL_TITLES: List[str] = [
        'team', 'year',
        "games_played", "opponent", "round", "result", "jersey_num", "kicks",
        "marks", "handballs", "disposals", "goals", "behinds", "hit_outs",
        "tackles", "rebound_50s", "inside_50s", "clearances", "clangers",
        "free_kicks_for", "free_kicks_against", "brownlow_votes", "contested_possessions",
        "uncontested_possessions", "contested_marks", "marks_inside_50",
        "one_percenters", "bounces", "goal_assist", "percentage_of_game_played",
    ]

    def __init__(self, skip_existing: bool = True):
        """
        Initialize the PlayerScraper.

        Args:
            skip_existing (bool): If True, skip players that already have CSV files.
        """
        self.skip_existing = skip_existing
        self.players_scraped = 0
        self.players_skipped = 0
        self.players_failed = 0

    def scrape_all_players(self, folder_path: str, letters: Optional[List[str]] = None) -> None:
        """
        Scrapes all player details from the player letter links and writes them to CSV files.
        Skips players that already have CSV files if skip_existing is True.

        Args:
            folder_path (str): The path to the folder where the CSV files will be saved.
            letters (Optional[List[str]]): List of letters to scrape (e.g., ['A', 'B']).
                                          If None, scrapes all letters.

        Returns:
            None
        """
        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)

        # Filter links if specific letters requested
        if letters:
            links_to_scrape = [
                link for link in self.player_letter_links
                if any(link.endswith(f'players{letter}_idx.html') for letter in letters)
            ]
        else:
            links_to_scrape = self.player_letter_links

        print(f"🔍 Scraping players from {len(links_to_scrape)} letter page(s)")

        for link in links_to_scrape:
            letter = link.split('players')[-1][0]
            print(f"\n📖 Processing letter: {letter}")

            letter_soup: BeautifulSoup = get_soup(link)
            table = letter_soup.select_one('table')
            if not table:
                print(f"⚠️  No table found for letter {letter}")
                continue

            link_objs = table.select('a')
            player_links_strs: List[str] = [link_obj['href'] for link_obj in link_objs]
            print(f"   Found {len(player_links_strs)} players for letter {letter}")

            for player_link in player_links_strs:
                self._process_player(player_link, folder_path)

        self._print_summary()

    def _process_player(self, player_link: str, folder_path: str) -> None:
        """
        Processes a single player by scraping their personal and performance details and writing them to CSV files.
        Skips if files already exist and skip_existing is True.

        Args:
            player_link (str): The link to the player's page.
            folder_path (str): The path to the folder where the CSV files will be saved.

        Returns:
            None
        """
        try:
            # Extract player identifier from link for checking existence
            # Link format: P/Player_Name.html
            player_id = player_link.split('/')[-1].replace('.html', '').lower()

            # Check if player already exists
            folder = Path(folder_path)
            existing_files = list(folder.glob(f"*_performance_details.csv"))

            # Quick check: if skip_existing and any file matches the player ID pattern
            if self.skip_existing:
                # We need to scrape to get the exact filename, but we can check a pattern
                # This is a heuristic check - files are named: lastname_firstname_DDMMYYYY_performance_details.csv
                # The player_link contains the player name, so we can extract it
                potential_match = any(player_id.split('_')[0] in str(f).lower() for f in existing_files)

                if potential_match:
                    # Do a more precise check by getting player details
                    player_soup: BeautifulSoup = get_soup(self.base_url + player_link)
                    player_personal = self._player_personal_details(player_soup)

                    if not player_personal['first_name'] or not player_personal['last_name']:
                        self.players_failed += 1
                        return

                    born_date_for_file = player_personal['born_date'].strftime('%d%m%Y')
                    filename = f"{player_personal['last_name']}_{player_personal['first_name']}_{born_date_for_file}".lower()
                    performance_file = folder / f"{filename}_performance_details.csv"

                    if performance_file.exists():
                        self.players_skipped += 1
                        return

            # Scrape the player
            player_soup: BeautifulSoup = get_soup(self.base_url + player_link)
            player_personal = self._player_personal_details(player_soup)
            player_performance = self._scrape_player_performance_details(player_soup)

            self._write_player_details(
                player_personal_details=player_personal,
                player_performance_details=player_performance,
                folder_path=folder_path
            )

            self.players_scraped += 1
            if self.players_scraped % 50 == 0:
                print(f"   ✅ Scraped {self.players_scraped} players so far...")

        except Exception as e:
            print(f"❌ Error processing {player_link}: {e}")
            self.players_failed += 1

    def _write_player_details(
        self,
        player_personal_details: Dict[str, Optional[str]],
        player_performance_details: List[List[str]],
        folder_path: str
    ) -> None:
        """
        Writes the player's personal details and performance details to separate CSV files.

        Args:
            player_personal_details (Dict[str, Optional[str]]): A dictionary containing the player's personal details.
            player_performance_details (List[List[str]]): A list of lists containing the player's performance details.
            folder_path (str): The path to the folder where the CSV files will be saved.

        Returns:
            None
        """
        if not player_personal_details['first_name'] or not player_personal_details['last_name']:
            self.players_failed += 1
            return

        if not player_performance_details:
            self.players_failed += 1
            return

        born_date_for_file = player_personal_details['born_date'].strftime('%d%m%Y')
        filename = f"{player_personal_details['last_name']}_{player_personal_details['first_name']}_{born_date_for_file}".lower()

        personal_details_file = f"{folder_path}/{filename}_personal_details.csv"
        performance_details_file = f"{folder_path}/{filename}_performance_details.csv"

        personal_df = pd.DataFrame(player_personal_details, index=[0])
        personal_df.to_csv(personal_details_file, index=False)

        performance_df = pd.DataFrame(player_performance_details, columns=self.PLAYER_COL_TITLES)
        performance_df.to_csv(performance_details_file, index=False)

    def _scrape_player_performance_details(self, player_soup: BeautifulSoup) -> List[List[str]]:
        """
        Scrapes the player's performance details from the player's page.

        Args:
            player_soup (BeautifulSoup): The BeautifulSoup object of the player's page.

        Returns:
            List[List[str]]: A list of lists containing the player's performance details.
        """
        result = []

        tables = [table for table in player_soup.find_all('table')]
        for table in tables:
            th_colspan_28 = table.find('th', colspan="28")
            if not th_colspan_28:
                continue

            team, year = th_colspan_28.text.strip().split(' - ')
            for row in table.tbody.find_all('tr'):
                data = [team, year, *[td.text.strip() for td in row.find_all('td')]]
                result.append(data)

        return result

    def _player_personal_details(self, soup: BeautifulSoup) -> Dict[str, Optional[str]]:
        """
        Scrapes the player's personal details from the player's page.

        Args:
            soup (BeautifulSoup): The BeautifulSoup object of the player's page.

        Returns:
            Dict[str, Optional[str]]: A dictionary containing the player's personal details.
        """
        try:
            h1_tag = soup.find('h1')
            full_name = h1_tag.text.split()

            born_tag = soup.find('b', string='Born:')
            born_date_str = born_tag.next_sibling.strip().rstrip(' (') if born_tag else '01-Jan-1900'

            # Parse debut date with better error handling
            debut_date_str = None
            if born_tag:
                debut_tag = born_tag.find_next('b', string='Debut:')
                if debut_tag and debut_tag.next_sibling:
                    debut_age_str = debut_tag.next_sibling.strip()
                    debut_age_ls = debut_age_str.split()

                    if debut_age_ls:
                        debut_years = int(debut_age_ls[0][:-1]) if debut_age_ls[0][-1] == 'y' else 0
                        debut_days = int(debut_age_ls[1][:-1]) if len(debut_age_ls) > 1 and debut_age_ls[1][-1] == 'd' else 0

                        born_date = datetime.strptime(born_date_str, "%d-%b-%Y")
                        debut_date = born_date + timedelta(days=(debut_years * 365 + debut_days))
                        debut_date_str = debut_date.strftime('%d-%m-%Y')

            # If debut date parsing failed, use a default
            if not debut_date_str:
                born_date = datetime.strptime(born_date_str, "%d-%b-%Y")
                debut_date_str = (born_date + timedelta(days=18*365)).strftime('%d-%m-%Y')

            height_obj = soup.find('b', string='Height:')
            weight_obj = soup.find('b', string='Weight:')
            height_str = height_obj.next_sibling.strip() if height_obj else None
            weight_str = weight_obj.next_sibling.strip() if weight_obj else None

            return {
                "first_name": full_name[0],
                "last_name": full_name[-1],
                "born_date": born_date,
                "debut_date": debut_date_str,
                "height": int(height_str.split()[0]) if height_str else -1,
                "weight": int(weight_str.split()[0]) if weight_str else -1
            }
        except Exception as e:
            print(f"⚠️  Error scraping player details: {e}")
            return {
                "first_name": None,
                "last_name": None,
                "born_date": None,
                "debut_date": None,
                "height": None,
                "weight": None
            }

    def _print_summary(self) -> None:
        """Print summary of scraping results."""
        print("\n" + "="*60)
        print("📊 SCRAPING SUMMARY")
        print("="*60)
        print(f"✅ Players scraped:  {self.players_scraped}")
        print(f"⏭️  Players skipped:  {self.players_skipped}")
        print(f"❌ Players failed:   {self.players_failed}")
        print(f"📈 Total processed:  {self.players_scraped + self.players_skipped + self.players_failed}")
        print("="*60)
