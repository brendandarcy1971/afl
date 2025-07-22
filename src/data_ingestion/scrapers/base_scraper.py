"""Base scraper class for AFL data."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
import time


class BaseScraper(ABC):
    """Abstract base class for all scrapers."""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.delay = 1  # Delay between requests in seconds
    
    def get_soup(self, url: str) -> BeautifulSoup:
        """Get BeautifulSoup object from URL."""
        response = self.session.get(url)
        response.raise_for_status()
        time.sleep(self.delay)  # Be nice to the server
        return BeautifulSoup(response.content, 'html.parser')
    
    @abstractmethod
    def scrape(self, *args, **kwargs) -> List[Dict[str, Any]]:
        """Scrape data - must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def save_data(self, data: List[Dict[str, Any]], filepath: str) -> None:
        """Save scraped data - must be implemented by subclasses."""
        pass