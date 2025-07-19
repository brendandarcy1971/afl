"""Global settings and configuration."""

import os
from pathlib import Path


class Settings:
    """Configuration settings for AFL Data Analysis."""
    
    # Base paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    EXTERNAL_DATA_DIR = DATA_DIR / "external"
    
    # Data subdirectories
    MATCHES_DIR = RAW_DATA_DIR / "matches"
    PLAYERS_DIR = RAW_DATA_DIR / "players"
    LINEUPS_DIR = RAW_DATA_DIR / "lineups"
    
    # Processed data versioning
    CURRENT_VERSION = "v1"
    PROCESSED_VERSION_DIR = PROCESSED_DATA_DIR / CURRENT_VERSION
    
    # Scraping settings
    START_YEAR = int(os.getenv("AFL_START_YEAR", "2004"))
    END_YEAR = int(os.getenv("AFL_END_YEAR", "2025"))
    
    # Model settings
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    L1_REGULARIZATION = 0.5  # L1 penalty strength for feature stability
    
    # Logistic model hyperparameters
    LEARNING_RATE = 0.001  # eta: gradient descent step size
    BATCH_SIZE = 128  # mini-batch size for training
    MAX_ITERATIONS = 10000  # tau_max: maximum training iterations
    CONFIDENCE_PERCENTILE = 0.2  # percentage of most confident predictions to use for gradient
    
    # Cross-validation settings
    CV_TYPE = "stratified"  # Options: "standard", "stratified", "timeseries"
    CV_SHUFFLE = True
    CV_ENABLE_STATISTICAL_TESTS = True
    CV_CONFIDENCE_LEVEL = 0.95
    
    # Processing settings
    MIN_YEAR_FILTER = 2004
    MAX_GAMES_INEXPERIENCE = 50
    ROLLING_WINDOW = 6
    
    # Feature engineering
    FANTASY_SCORE_WEIGHTS = {
        'kicks': 3,
        'handballs': 2,
        'marks': 3,
        'tackles': 4,
        'contested_possessions': 2,
        'uncontested_possessions': 1.5,
        'disposals': 0.5,
        'percentage_of_game_played': 0.1
    }
    
    # Binning settings
    CUSTOM_BINS = [-float('inf'), -2, -0.6, 0, 0.6, 2, float('inf')]
    BIN_LABELS = ['extreme_neg', 'very_neg', 'neg', 'pos', 'very_pos', 'extreme_pos']
    
    # File formats
    PARQUET_ENGINE = "fastparquet"
    CSV_ENCODING = "utf-8"
    
    @classmethod
    def get_processed_path(cls, filename: str, version: str = None) -> Path:
        """Get path for processed file with versioning."""
        version = version or cls.CURRENT_VERSION
        return cls.PROCESSED_DATA_DIR / version / filename
    
    @classmethod
    def ensure_directories(cls):
        """Ensure all required directories exist."""
        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.EXTERNAL_DATA_DIR,
            cls.MATCHES_DIR,
            cls.PLAYERS_DIR,
            cls.LINEUPS_DIR,
            cls.PROCESSED_VERSION_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)