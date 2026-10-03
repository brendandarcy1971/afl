"""Player data transformation module."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import json
from pathlib import Path

from config import (
    Settings,
    NUMERIC_COLS,
    EXPECTED_COLUMNS,
    non_numeric_map
)


class PlayerTransformer:
    """Transform raw player data into processed format."""
    
    def __init__(self):
        self.settings = Settings()
        self.rid_map = {}
        
    def map_round_value(self, r):
        """Map round string values to numeric."""
        try:
            return int(r)
        except ValueError:
            mapped = non_numeric_map.get(r, None)
            return int(mapped) if mapped is not None else None
    
    def calculate_fantasy_score(self, row: pd.Series) -> float:
        """Calculate fantasy score for a player's game."""
        weights = self.settings.FANTASY_SCORE_WEIGHTS
        
        score = 0
        for stat, weight in weights.items():
            value = row.get(stat, 0)
            if pd.isna(value):
                value = 0
            score += value * weight
        
        return score
    
    def load_raw_data(self, folder_path: Optional[Path] = None) -> pd.DataFrame:
        """Load and combine raw player CSV files."""
        folder_path = folder_path or self.settings.PLAYERS_DIR

        combined_df = pd.DataFrame()
        csv_files = sorted(folder_path.glob("*.csv"))
        performance_files = [f for f in csv_files if f.name.endswith('_performance_details.csv')]
        total_files = len(performance_files)
        matched_files = 0
        next_report_pct = 5

        for filepath in performance_files:
            try:
                df = pd.read_csv(filepath)

                # Accept exact schema or extended schema (FW backfill adds extra cols)
                if set(EXPECTED_COLUMNS).issubset(set(df.columns)):
                    # Extract player name from filename
                    player_name = '_'.join(filepath.stem.split('_')[:2])
                    df['player_name'] = player_name

                    combined_df = pd.concat([combined_df, df], ignore_index=True)

                matched_files += 1
                if total_files > 0:
                    percent_done = int((matched_files / total_files) * 100)
                    if percent_done >= next_report_pct:
                        print(f"Processed {matched_files}/{total_files} CSVs ({percent_done}%); current combined rows: {len(combined_df):,}", flush=True)
                        next_report_pct += 5
            except Exception as e:
                print(f"Skipping {filepath.name}: {e}")

        print(f"Loaded {matched_files} player CSV files; combined rows: {len(combined_df):,}", flush=True)
        return combined_df
    
    def process_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert numeric columns to proper types."""
        for col in NUMERIC_COLS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.extract(r"(\d+\.?\d*)")[0]
                    .fillna("")
                )
                # Convert to float first, then to Int64 to handle decimal values
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].round().astype("Int64")
        
        return df
    
    def create_rid_mapping(self, df: pd.DataFrame) -> Dict[int, int]:
        """Create round ID mapping from both player and match data."""
        df['rid_c'] = df['year'] * 100 + df['round']
        unique_rids_from_players = set(df['rid_c'].dropna().unique())

        # Also get rid_c values from match data to include matches without player stats
        from config import non_numeric_map
        match_data_rids = set()
        for filepath in self.settings.MATCHES_DIR.glob("matches_*.csv"):
            try:
                match_df = pd.read_csv(filepath)
                # Map round_num to numeric using the same logic as MatchTransformer
                def map_round_value(r):
                    r_str = str(r)
                    if r_str.isdigit():
                        return int(r_str)
                    mapped = non_numeric_map.get(r_str)
                    return int(mapped) if mapped is not None else None

                match_df['round_num_mapped'] = match_df['round_num'].apply(map_round_value)
                # Only calculate rid_c for rows with valid round numbers
                valid_rounds = match_df['round_num_mapped'].notna()
                match_df.loc[valid_rounds, 'rid_c'] = (
                    match_df.loc[valid_rounds, 'year'] * 100 +
                    match_df.loc[valid_rounds, 'round_num_mapped']
                )
                match_data_rids.update(match_df['rid_c'].dropna().unique())
            except Exception as e:
                print(f"Warning: Could not process {filepath.name}: {e}")

        # Combine both sources
        all_rids = unique_rids_from_players.union(match_data_rids)
        sorted_rids = sorted(all_rids)
        ridc_to_rid = {int(rid): i + 1 for i, rid in enumerate(sorted_rids)}

        # Save mapping
        rid_map_path = self.settings.PROCESSED_VERSION_DIR / "rid_map.json"
        with open(rid_map_path, "w") as f:
            json.dump(ridc_to_rid, f)

        self.rid_map = ridc_to_rid
        return ridc_to_rid
    
    def add_features(self, df: pd.DataFrame, use_lag: bool = True) -> pd.DataFrame:
        """Add calculated features to player data.
        
        Args:
            df: Player DataFrame
            use_lag: If True (default), applies lag shift for historical modeling.
                    If False, uses current data for prediction.
        """
        # Add fantasy score
        df['fantasy_score'] = df.apply(self.calculate_fantasy_score, axis=1)
        
        # Add inexperience metric
        df['inexperience'] = self.settings.MAX_GAMES_INEXPERIENCE - df['games_played'].clip(upper=self.settings.MAX_GAMES_INEXPERIENCE)
        
        # Sort for rolling calculations
        df = df.sort_values(['player_name', 'rid'])
        
        # Add rolling features with optional lag
        window = self.settings.ROLLING_WINDOW
        
        if use_lag:
            # Traditional lagged features for historical modeling
            df['fantasy6'] = (
                df.groupby('player_name')['fantasy_score']
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            )
            df['disposal6'] = (
                df.groupby('player_name')['disposals']
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum())
            )
            for col, out in [('metres_gained', 'mg6'), ('score_involvements', 'si6'),
                             ('turnovers', 'to6'), ('effective_disposals', 'ed6'),
                             ('contested_possessions', 'cp6'), ('clearances', 'cl6'),
                             ('inside_50s', 'i50_6'), ('rebound_50s', 'r50_6')]:
                if col in df.columns:
                    df[out] = (
                        df.groupby('player_name')[col]
                        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
                    )
                else:
                    df[out] = 0.0
        else:
            # Current features for prediction (includes most recent data)
            df['fantasy6'] = (
                df.groupby('player_name')['fantasy_score']
                .transform(lambda s: s.rolling(window, min_periods=1).sum())
            )
            df['disposal6'] = (
                df.groupby('player_name')['disposals']
                .transform(lambda s: s.rolling(window, min_periods=1).sum())
            )
            for col, out in [('metres_gained', 'mg6'), ('score_involvements', 'si6'),
                             ('turnovers', 'to6'), ('effective_disposals', 'ed6'),
                             ('contested_possessions', 'cp6'), ('clearances', 'cl6'),
                             ('inside_50s', 'i50_6'), ('rebound_50s', 'r50_6')]:
                if col in df.columns:
                    df[out] = (
                        df.groupby('player_name')[col]
                        .transform(lambda s: s.rolling(window, min_periods=1).mean())
                    )
                else:
                    df[out] = 0.0

        return df
    
    def transform(self, save: bool = True) -> pd.DataFrame:
        """Complete transformation pipeline for player data."""
        # Load raw data
        print("Loading raw player data...")
        df = self.load_raw_data()
        
        # Process rounds
        df['round'] = df['round'].astype(str).apply(self.map_round_value)
        
        # Convert numeric columns
        print("Processing numeric columns...")
        df = self.process_numeric_columns(df)
        
        # Filter by year
        max_years = df.groupby('player_name')['year'].max()
        valid_players = max_years[max_years >= self.settings.MIN_YEAR_FILTER].index
        df = df[df['player_name'].isin(valid_players)]
        print(f"Player rows after year filter: {len(df)} | unique players: {df['player_name'].nunique()}")

        # Format player names
        df['player_name'] = df['player_name'].str.split('_').apply(
            lambda x: f"{x[1].capitalize()} {x[0].capitalize()}"
        )
        
        # Create RID mapping
        print("Creating RID mapping...")
        self.create_rid_mapping(df)
        df['rid'] = df['rid_c'].map(self.rid_map).astype("Int64")
        
        # Add features
        print("Adding features...")
        df = self.add_features(df)
        
        if save:
            # Save processed data
            print("Saving processed data...")
            output_path = self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
            df.to_parquet(output_path, engine=self.settings.PARQUET_ENGINE)

            # Save sample CSV
            sample_path = self.settings.PROCESSED_VERSION_DIR / "pldf_processed_sample.csv"
            df.head(100).to_csv(sample_path, index=False)

        print(f"Player transform complete: {len(df)} rows, {df['player_name'].nunique()} players, years {df['year'].min()}–{df['year'].max()}")

        return df
    
    def transform_for_prediction(self, save: bool = False) -> pd.DataFrame:
        """Transform pipeline for prediction using current data (no lag).
        
        Optimized version that uses existing processed data and only recalculates
        rolling features without lag.
        """
        print("Loading existing processed player data for prediction...")
        
        # Load existing processed data
        df = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
        )
        
        # Recalculate rolling features WITHOUT lag for prediction
        print("Recalculating rolling features without lag...")
        df = df.sort_values(['player_name', 'rid'])
        
        window = self.settings.ROLLING_WINDOW
        df['fantasy6'] = (
            df.groupby('player_name')['fantasy_score']
            .transform(lambda s: s.rolling(window, min_periods=1).sum())
        )
        df['disposal6'] = (
            df.groupby('player_name')['disposals']
            .transform(lambda s: s.rolling(window, min_periods=1).sum())
        )
        for col, out in [('metres_gained', 'mg6'), ('score_involvements', 'si6'),
                         ('turnovers', 'to6'), ('effective_disposals', 'ed6'),
                         ('contested_possessions', 'cp6'), ('clearances', 'cl6'),
                         ('inside_50s', 'i50_6'), ('rebound_50s', 'r50_6')]:
            if col in df.columns:
                df[out] = (
                    df.groupby('player_name')[col]
                    .transform(lambda s: s.rolling(window, min_periods=1).mean())
                )
            else:
                df[out] = 0.0

        if save:
            # Save prediction data
            print("Saving prediction data...")
            output_path = self.settings.PROCESSED_VERSION_DIR / "pldf_prediction.parquet"
            df.to_parquet(output_path, engine=self.settings.PARQUET_ENGINE)
        
        return df