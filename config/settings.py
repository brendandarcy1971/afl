"""Global settings and configuration."""

import os
from pathlib import Path

from .columns import FEATURE_CONTINUOUS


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
    L1_REGULARIZATION = 0.01  # L1 penalty strength for feature stability
    L2_INTERCEPT = 0.01  # L2 penalty for intercept (prevents unbounded growth)

    # Logistic model hyperparameters
    LEARNING_RATE = 0.01  # eta: gradient descent step size
    BATCH_SIZE = 512  # mini-batch size for training (optimal from tuning)
    MAX_ITERATIONS = 5000  # tau_max: maximum training iterations
    CONFIDENCE_PERCENTILE = 0.2  # percentage of most confident predictions to use for gradient

    # Phase NN model artifact versioning (separate from logistic model v1 artifacts).
    # The default checkpoint is now the hybrid v13 six-phase model, with the
    # Elo-style team-strength stream embedded in the team_strength_context phase.
    PHASE_MODEL_VERSION = os.getenv("PHASE_MODEL_VERSION", "v13")
    PHASE_MODEL_DIR = PROCESSED_DATA_DIR / PHASE_MODEL_VERSION

    # Phase NN hyperparameters
    PHASE_NN_HIDDEN_DIM = 32
    PHASE_NN_N_LAYERS = 3
    PHASE_NN_FUSION_DIM = 16
    PHASE_NN_DROPOUT = 0.211
    PHASE_NN_LR = 6.57e-4
    PHASE_NN_WEIGHT_DECAY = 5.8e-5
    PHASE_NN_MAX_EPOCHS = 500
    PHASE_NN_BCE_LAMBDA = 0.303
    PHASE_NN_EARLY_STOPPING_PATIENCE = 20

    # Calibration settings
    ENABLE_CALIBRATION = True  # Master switch for probability calibration
    CALIBRATION_METHOD = 'isotonic'  # Options: 'platt', 'isotonic', 'both'
    CALIBRATION_CV_FOLDS = 5  # Cross-validation folds for calibration
    CALIBRATION_VALIDATION_SIZE = 0.2  # Holdout for calibration training

    # Cross-validation settings
    CV_TYPE = "stratified"  # Options: "standard", "stratified", "timeseries"
    CV_SHUFFLE = True
    CV_ENABLE_STATISTICAL_TESTS = True
    CV_CONFIDENCE_LEVEL = 0.95
    
    # Processing settings
    MIN_YEAR_FILTER = 2016
    MAX_GAMES_INEXPERIENCE = 50
    ROLLING_WINDOW = 20
    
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
    
    # Feature processing settings
    # Define which continuous features to keep continuous vs bin
    CONTINUOUS_FEATURES = [
        feature for feature in FEATURE_CONTINUOUS
        if feature not in {
            'net_fantasy6',
            'net_disposal6',
            'net_inexperience',
            'net_team_won',
            'net_team_margin',
            'net_team_more_shots',
            'net_team_shot_margin',
            'net_advantage_count',
            'net_mg6',
            'net_si6',
            'net_to6',
            'net_ed6',
            'net_cp6',
            'net_cl6',
            'net_i50_6',
            'net_r50_6',
        }
    ]

    BINNED_FEATURES = [
        'net_fantasy6',          # Performance metrics work better as continuous
        'net_disposal6',         # Smooth linear relationships expected
        'net_inexperience',      # Threshold effects (rookies vs veterans)
        'net_team_won',          # Natural breakpoints (0,1,2,3+ wins)
        'net_team_margin',       # Good/bad form thresholds
        'net_team_more_shots',   # Count-based with clear levels
        'net_team_shot_margin',  # Performance tier effects
        'net_advantage_count',   # Count of metrics favoring home team
        'net_mg6',               # Ball movement differential
        'net_si6',               # Score involvement differential
        'net_to6',               # Turnover differential (inverted signal)
        'net_ed6',               # Effective disposal differential
        'net_cp6',               # Contested possession differential
        'net_cl6',               # Clearance differential
        'net_i50_6',             # Inside 50 entry differential
        'net_r50_6',             # Rebound 50 differential
    ]

    # Add z-score features to binning if enabled
    @classmethod
    def get_binned_features(cls):
        """Get list of features to bin, including z-scores if enabled."""
        binned = cls.BINNED_FEATURES.copy()

        if cls.USE_ZSCORE_FEATURES:
            # Add all z-score features to binning
            binned.extend([
                'z_home_fantasy6', 'z_away_fantasy6',
                'z_home_disposal6', 'z_away_disposal6',
                'z_home_inexperience', 'z_away_inexperience',
                'z_home_team_won', 'z_away_team_won',
                'z_home_team_margin', 'z_away_team_margin',
                'z_home_team_more_shots', 'z_away_team_more_shots',
                'z_home_team_shot_margin', 'z_away_team_shot_margin',
                'z_home_mg6', 'z_away_mg6',
                'z_home_si6', 'z_away_si6',
                'z_home_to6', 'z_away_to6',
                'z_home_ed6', 'z_away_ed6',
            ])

        return binned

    # Binning strategy
    BINNING_METHOD = 'quantile'  # Options: 'fixed', 'quantile'
    N_QUANTILE_BINS = 5  # Number of bins for quantile-based binning

    # Legacy fixed bins (only used if BINNING_METHOD = 'fixed')
    CUSTOM_BINS = [-float('inf'), -2, -0.6, 0.6, 2, float('inf')]
    BIN_LABELS = ['extreme_neg', 'very_neg', 'neg', 'very_pos', 'extreme_pos']

    # Ordinal encoding for bins (preserves ordering and symmetry)
    BIN_ORDINAL_MAP = {
        'extreme_neg': -2,
        'very_neg': -1,
        'neg': 0,
        'very_pos': 1,
        'extreme_pos': 2
    }

    # Feature scaling for continuous features
    SCALE_CONTINUOUS = True  # Whether to standardize continuous features

    # Z-score feature configuration
    USE_ZSCORE_FEATURES = True  # Set to True to enable experimental z-score features

    # Team outcome weighting
    USE_EXPONENTIAL_DECAY = True   # Use exponential decay for recent game weighting
    DECAY_FACTOR = 0.9             # Decay factor: higher = less decay (0.5 = aggressive, 0.9 = gentle)
    
    # File formats
    PARQUET_ENGINE = "pyarrow"  # Changed from fastparquet (not installed)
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
            cls.PHASE_MODEL_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_feature_config(cls):
        """Validate that feature configuration is consistent."""
        # Import here to avoid circular imports
        from .columns import FEATURE_CONTINUOUS

        all_configured = set(cls.CONTINUOUS_FEATURES + cls.BINNED_FEATURES)
        all_available = set(FEATURE_CONTINUOUS)

        # Check for missing features
        missing = all_available - all_configured
        if missing:
            raise ValueError(f"Features not configured for continuous/binned: {missing}")

        # Check for extra features
        extra = all_configured - all_available
        if extra:
            raise ValueError(f"Configured features not in FEATURE_CONTINUOUS: {extra}")

        # Check for overlaps
        overlap = set(cls.CONTINUOUS_FEATURES) & set(cls.BINNED_FEATURES)
        if overlap:
            raise ValueError(f"Features configured as both continuous and binned: {overlap}")

        quiet = os.getenv("AFL_QUIET", "").lower() in {"1", "true", "yes", "on"}
        if not quiet and not getattr(cls, "_feature_validation_reported", False):
            print(f"Feature config OK ({len(cls.CONTINUOUS_FEATURES)} continuous / {len(cls.BINNED_FEATURES)} binned; {len(all_configured)}/{len(all_available)} configured)")
            cls._feature_validation_reported = True
        
        return True