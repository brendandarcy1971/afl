"""Lineup data transformation module."""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import json
from pathlib import Path

from config import Settings, non_numeric_map


class LineupTransformer:
    """Transform raw lineup data into processed format."""
    
    def __init__(self):
        self.settings = Settings()
        self.rid_map = {}
        self.lid_map = {}
        
    def map_round_value(self, r):
        """Map round string values to numeric."""
        try:
            return int(r)
        except ValueError:
            mapped = non_numeric_map.get(r, None)
            return int(mapped) if mapped is not None else None
    
    def load_rid_map(self) -> Dict[int, int]:
        """Load round ID mapping from file."""
        rid_map_path = self.settings.PROCESSED_VERSION_DIR / "rid_map.json"
        if rid_map_path.exists():
            with open(rid_map_path, "r") as f:
                self.rid_map = {int(k): v for k, v in json.load(f).items()}
        return self.rid_map
    
    def load_raw_data(self, folder_path: Optional[Path] = None) -> pd.DataFrame:
        """Load and combine raw lineup CSV files."""
        folder_path = folder_path or self.settings.LINEUPS_DIR

        ldf = pd.DataFrame()
        csv_files = sorted(folder_path.glob("team_lineups*.csv"))

        for filepath in csv_files:
            try:
                df = pd.read_csv(filepath)
                ldf = pd.concat([ldf, df], ignore_index=True)
            except Exception as e:
                print(f"Skipping {filepath.name}: {e}")

        print(f"Loaded {len(csv_files)} lineup CSV files; combined rows: {len(ldf)}")
        return ldf
    
    def create_lid_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lineup ID mapping."""
        # Sort by date to assign lineup numbers
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        # Create lineup number within each round
        df['lineup_num'] = df.groupby('rid')['date'].rank(method='first')
        df['lineup_num'] = df['lineup_num'].fillna(1).astype(int)
        df['lid_c'] = df['rid_c'] * 100 + df['lineup_num']
        
        # Create mapping
        unique_lids = df['lid_c'].dropna().unique()
        sorted_lids = sorted(unique_lids)
        lidc_to_lid = {int(lid): i + 1 for i, lid in enumerate(sorted_lids)}
        
        # Save mapping
        lid_map_path = self.settings.PROCESSED_VERSION_DIR / "lid_map.json"
        with open(lid_map_path, "w") as f:
            json.dump(lidc_to_lid, f)
        
        self.lid_map = lidc_to_lid
        return df
    
    def transform(self, save: bool = True) -> pd.DataFrame:
        """Complete transformation pipeline for lineup data."""
        # Load raw data
        print("Loading raw lineup data...")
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
        
        # Create LID mapping
        print("Creating LID mapping...")
        df = self.create_lid_mapping(df)
        df['lid'] = df['lid_c'].map(self.lid_map)
        
        if save:
            # Save processed lineup data
            print("Saving processed data...")
            ldf_path = self.settings.PROCESSED_VERSION_DIR / "ldf_processed.parquet"
            df.to_parquet(ldf_path, engine=self.settings.PARQUET_ENGINE)

            # Save sample
            sample_path = self.settings.PROCESSED_VERSION_DIR / "ldf_processed_sample.csv"
            df.head(100).to_csv(sample_path, index=False)

        print(f"Lineup transform complete: {len(df)} rows, {df['team_name'].nunique()} teams, years {df['year'].min()}–{df['year'].max()}")

        return df