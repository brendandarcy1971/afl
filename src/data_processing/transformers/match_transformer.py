"""Match data transformation module."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import json
from pathlib import Path

from config import (
    Settings,
    MATCH_INTEGER_COLS,
    non_numeric_map,
    needs_travel
)


class MatchTransformer:
    """Transform raw match data into processed format."""
    
    def __init__(self):
        self.settings = Settings()
        self.rid_map = {}
        self.mid_map = {}
        
    def map_round_value(self, r):
        """Map round string values to numeric."""
        try:
            return int(r)
        except ValueError:
            mapped = non_numeric_map.get(r, None)
            if mapped is not None:
                return int(mapped)
            # Handle "Round N" format
            import re
            m = re.match(r'^Round\s+(\d+)$', str(r).strip(), re.IGNORECASE)
            if m:
                return int(m.group(1))
            return None
    
    def load_rid_map(self) -> Dict[int, int]:
        """Load round ID mapping from file."""
        rid_map_path = self.settings.PROCESSED_VERSION_DIR / "rid_map.json"
        if rid_map_path.exists():
            with open(rid_map_path, "r") as f:
                self.rid_map = {int(k): v for k, v in json.load(f).items()}
        return self.rid_map
    
    def load_raw_data(self, folder_path: Optional[Path] = None) -> pd.DataFrame:
        """Load and combine raw match CSV files."""
        folder_path = folder_path or self.settings.MATCHES_DIR

        mdf = pd.DataFrame()
        csv_files = sorted(folder_path.glob("matches_*.csv"))

        for filepath in csv_files:
            try:
                df = pd.read_csv(filepath)
                mdf = pd.concat([mdf, df], ignore_index=True)
            except Exception as e:
                print(f"Skipping {filepath.name}: {e}")

        print(f"Loaded {len(csv_files)} match CSV files; combined rows: {len(mdf)}")
        return mdf
    
    def load_fixture_mid_lookup(self) -> dict:
        """Load fixture MID lookup keyed by (rid, home_team, away_team)."""
        fixture_path = self.settings.DATA_DIR / "raw" / "2026_fixture_adjusted.json"
        if not fixture_path.exists():
            return {}
        with open(fixture_path) as f:
            fixture = json.load(f)
        return {
            (entry['rid'], entry['HomeTeam'], entry['AwayTeam']): entry['mid']
            for entry in fixture
        }

    def create_mid_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create match ID mapping."""
        # Sort by date to assign game numbers
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # Create game number within each round
        df['game_num'] = df.groupby('rid')['date'].rank(method='first')
        df['game_num'] = df['game_num'].fillna(1).astype(int)
        df['mid_c'] = df['rid_c'] * 100 + df['game_num']

        # Create mapping: sequential for historical, fixture-defined for 2026+
        fixture_lookup = self.load_fixture_mid_lookup()
        unique_mids = df['mid_c'].dropna().unique()
        sorted_mids = sorted(unique_mids)
        midc_to_mid = {int(mid): i + 1 for i, mid in enumerate(sorted_mids)}

        # Override with fixture MIDs for 2026 rows. Some raw rows may not have a
        # valid rid yet, so ignore those rather than crashing the pipeline.
        if fixture_lookup:
            for _, row in df[df['year'] == 2026].iterrows():
                rid_value = row['rid']
                if pd.isna(rid_value):
                    continue

                key = (int(rid_value), row['team_1_team_name'], row['team_2_team_name'])
                if key in fixture_lookup and not pd.isna(row['mid_c']):
                    midc_to_mid[int(row['mid_c'])] = fixture_lookup[key]

        # Save mapping
        mid_map_path = self.settings.PROCESSED_VERSION_DIR / "mid_map.json"
        with open(mid_map_path, "w") as f:
            json.dump(midc_to_mid, f)

        self.mid_map = midc_to_mid
        return df
    
    def create_team_lookups(self, df: pd.DataFrame) -> None:
        """Create match-team lookup tables."""
        # Match-team lookup
        match_team_lookup = {
            int(row["mid"]): (row["team_1_team_name"], row["team_2_team_name"])
            for _, row in df.iterrows()
            if not pd.isna(row["mid"])
        }
        
        # Round-match-team lookup
        round_match_team_lookup = {}
        for _, row in df.iterrows():
            rid = row["rid"]
            mid = row["mid"]
            
            # Skip rows with NaN values
            if pd.isna(rid) or pd.isna(mid):
                continue
                
            teams = (row["team_1_team_name"], row["team_2_team_name"])
            
            if int(rid) not in round_match_team_lookup:
                round_match_team_lookup[int(rid)] = {}
            
            round_match_team_lookup[int(rid)][int(mid)] = teams
        
        # Save lookups
        lookup_path = self.settings.PROCESSED_VERSION_DIR / "match_team_lookup.json"
        with open(lookup_path, "w") as f:
            json.dump(match_team_lookup, f)
        
        round_lookup_path = self.settings.PROCESSED_VERSION_DIR / "round_match_team_lookup.json"
        with open(round_lookup_path, "w") as f:
            json.dump(round_match_team_lookup, f)
    
    def process_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert numeric columns to proper types."""
        for col in MATCH_INTEGER_COLS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.extract(r"(\d+)")[0]
                    .astype('Int64')
                )
        
        return df
    
    def add_travel_feature(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add away team travel feature."""
        df["away_team_travel"] = df.apply(
            lambda row: needs_travel.get(row["team_2_team_name"], {}).get(row["venue"], False),
            axis=1
        )
        return df
    
    def generate_outcome_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate match outcome data (ydf)."""
        ydf = df.copy()
        
        # Calculate points
        ydf['team_1_points'] = ydf['team_1_final_goals'] * 6 + ydf['team_1_final_behinds']
        ydf['team_2_points'] = ydf['team_2_final_goals'] * 6 + ydf['team_2_final_behinds']
        
        # Calculate outcomes
        ydf['home_team_won'] = ydf['team_1_points'] > ydf['team_2_points']
        ydf['home_team_margin'] = ydf['team_1_points'] - ydf['team_2_points']
        
        # Calculate scoring shots
        ydf['team_1_scoring_shots'] = ydf['team_1_final_goals'] + ydf['team_1_final_behinds']
        ydf['team_2_scoring_shots'] = ydf['team_2_final_goals'] + ydf['team_2_final_behinds']
        
        ydf['home_team_more_shots'] = ydf['team_1_scoring_shots'] > ydf['team_2_scoring_shots']
        ydf['home_team_shot_margin'] = ydf['team_1_scoring_shots'] - ydf['team_2_scoring_shots']
        
        return ydf[['rid', 'mid', 'home_team_won', 'home_team_margin', 
                   'home_team_more_shots', 'home_team_shot_margin']]
    
    def transform(self, save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Complete transformation pipeline for match data."""
        # Load raw data
        print("Loading raw match data...")
        df = self.load_raw_data()
        
        # Process rounds
        df['round_num'] = df['round_num'].astype(str).apply(self.map_round_value)
        
        # Load RID mapping
        self.load_rid_map()
        
        # Create RID column
        df['rid_c'] = df['year'] * 100 + df['round_num']
        df['rid'] = df['rid_c'].map(self.rid_map).astype("Int64")
        
        # Filter by year
        df = df[df['year'] >= self.settings.MIN_YEAR_FILTER]
        print(f"Match rows after year filter: {len(df)} | unique rounds: {df['rid_c'].nunique()}")

        # Create MID mapping
        print("Creating MID mapping...")
        df = self.create_mid_mapping(df)  # Return the modified DataFrame
        df['mid'] = df['mid_c'].map(self.mid_map)
        
        # Create team lookups
        print("Creating team lookups...")
        self.create_team_lookups(df)
        
        # Process numeric columns
        print("Processing numeric columns...")
        df = self.process_numeric_columns(df)
        
        # Add travel feature
        df = self.add_travel_feature(df)
        
        # Generate outcome data
        print("Generating outcome data...")
        ydf = self.generate_outcome_data(df)
        
        if save:
            # Save processed match data
            print("Saving processed data...")
            mdf_path = self.settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet"
            df.to_parquet(mdf_path, engine=self.settings.PARQUET_ENGINE)

            # Save outcome data
            ydf_path = self.settings.PROCESSED_VERSION_DIR / "ydf.parquet"
            ydf.to_parquet(ydf_path, engine=self.settings.PARQUET_ENGINE)

            # Save samples
            df.head(100).to_csv(
                self.settings.PROCESSED_VERSION_DIR / "mdf_processed_sample.csv",
                index=False
            )
            ydf.head(100).to_csv(
                self.settings.PROCESSED_VERSION_DIR / "ydf_sample.csv",
                index=False
            )

        print(f"Match transform complete: {len(df)} matches, {df['mid'].notna().sum()} with MID, years {df['year'].min()}–{df['year'].max()}")

        return df, ydf