"""Team-level feature engineering."""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import json
from pathlib import Path

from config import Settings


class TeamFeatureEngineer:
    """Engineer team-level features for modeling."""
    
    def __init__(self):
        self.settings = Settings()
        self.round_match_lookup = {}
        
    def load_lookups(self):
        """Load required lookup tables."""
        lookup_path = self.settings.PROCESSED_VERSION_DIR / "round_match_team_lookup.json"
        if lookup_path.exists():
            with open(lookup_path, "r") as f:
                self.round_match_lookup = json.load(f)
    
    def get_team_outcome(self, mdf: pd.DataFrame, team: str, rid: int, n: int = 6) -> pd.Series:
        """Calculate team's recent performance metrics."""
        mdf_sorted = mdf.sort_values('rid')
        
        # Get past games
        past_games = mdf_sorted[mdf_sorted['rid'] < rid]
        
        # Filter for team's games
        team_games = past_games[
            (past_games['team_1_team_name'] == team) | 
            (past_games['team_2_team_name'] == team)
        ].tail(n)
        
        # Initialize metrics
        wins = 0
        total_margin = 0
        shot_advantage_count = 0
        total_shot_margin = 0
        
        for _, row in team_games.iterrows():
            if row['team_1_team_name'] == team:
                # Team is home
                team_score = row['team_1_final_goals'] * 6 + row['team_1_final_behinds']
                opp_score = row['team_2_final_goals'] * 6 + row['team_2_final_behinds']
                team_shots = row['team_1_final_goals'] + row['team_1_final_behinds']
                opp_shots = row['team_2_final_goals'] + row['team_2_final_behinds']
            else:
                # Team is away
                team_score = row['team_2_final_goals'] * 6 + row['team_2_final_behinds']
                opp_score = row['team_1_final_goals'] * 6 + row['team_1_final_behinds']
                team_shots = row['team_2_final_goals'] + row['team_2_final_behinds']
                opp_shots = row['team_1_final_goals'] + row['team_1_final_behinds']
            
            # Calculate metrics
            if team_score > opp_score:
                wins += 1
            total_margin += (team_score - opp_score)
            
            if team_shots > opp_shots:
                shot_advantage_count += 1
            total_shot_margin += (team_shots - opp_shots)
        
        return pd.Series({
            'gid': rid,
            'team_won': wins,
            'team_margin': total_margin,
            'team_more_shots': shot_advantage_count,
            'team_shot_margin': total_shot_margin
        })
    
    def aggregate_lineup_features(self, ldf: pd.DataFrame, pldf: pd.DataFrame) -> pd.DataFrame:
        """Aggregate player features to team level."""
        # Merge lineup with player features
        agg_stats = (
            pldf.groupby(['team', 'rid'])[['fantasy6', 'disposal6', 'inexperience']]
            .sum()
            .reset_index()
            .rename(columns={'team': 'team_name'})
        )
        
        # Merge with lineup data
        xldf = ldf.merge(agg_stats, on=['team_name', 'rid'], how='left')
        
        return xldf[['rid', 'team_name', 'fantasy6', 'disposal6', 'inexperience']]
    
    def create_match_features(self, xldf: pd.DataFrame, mdf: pd.DataFrame) -> pd.DataFrame:
        """Create match-level features by combining home and away team data."""
        self.load_lookups()
        
        # Create home team features
        home_rows = []
        away_rows = []
        
        for rid_str, matches in self.round_match_lookup.items():
            rid = int(rid_str)
            for mid_str, teams in matches.items():
                mid = int(mid_str)
                home_rows.append({"rid": rid, "mid": mid, "team": teams[0]})
                away_rows.append({"rid": rid, "mid": mid, "team": teams[1]})
        
        # Process home teams
        x_home_df = pd.DataFrame(home_rows)
        xldf_renamed = xldf.rename(columns={"team_name": "team"})
        x_home_df = x_home_df.merge(
            xldf_renamed,
            how="left",
            on=["rid", "team"]
        )
        
        # Add team outcomes
        print("Calculating home team outcomes...")
        outcomes = x_home_df.apply(
            lambda row: self.get_team_outcome(mdf, team=row['team'], rid=row['rid']),
            axis=1
        )
        x_home_df = pd.concat([x_home_df, outcomes], axis=1)
        
        # Process away teams
        x_away_df = pd.DataFrame(away_rows)
        x_away_df = x_away_df.merge(
            xldf_renamed,
            how="left",
            on=["rid", "team"]
        )
        
        # Add team outcomes
        print("Calculating away team outcomes...")
        away_outcomes = x_away_df.apply(
            lambda row: self.get_team_outcome(mdf, team=row['team'], rid=row['rid']),
            axis=1
        )
        x_away_df = pd.concat([x_away_df, away_outcomes], axis=1)
        
        # Combine home and away features
        xdf = x_home_df.merge(x_away_df, on=['rid', 'mid'], suffixes=('_home', '_away'))
        
        # Calculate differentials
        diff_columns = ['fantasy6', 'disposal6', 'inexperience', 'team_won', 
                       'team_margin', 'team_more_shots', 'team_shot_margin']
        
        for col in diff_columns:
            xdf[f'net_{col}'] = xdf[f'{col}_home'] - xdf[f'{col}_away']
        
        # Keep only necessary columns
        keep_cols = ['rid', 'mid'] + [f'net_{col}' for col in diff_columns]
        xdf = xdf[keep_cols]
        
        # Add travel feature
        xdf = xdf.merge(mdf[["mid", "away_team_travel"]], on="mid", how="left")
        
        # Remove duplicates
        xdf = xdf.drop_duplicates(subset='mid', keep='first').reset_index(drop=True)
        
        return xdf
    
    def engineer_features(self, save: bool = True) -> pd.DataFrame:
        """Complete feature engineering pipeline."""
        # Load required data
        print("Loading processed data...")
        pldf = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
        )
        ldf = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "ldf_processed.parquet"
        )
        mdf = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet"
        )
        
        # Aggregate lineup features
        print("Aggregating lineup features...")
        xldf = self.aggregate_lineup_features(ldf, pldf)
        
        # Create match features
        print("Creating match features...")
        xdf = self.create_match_features(xldf, mdf)
        
        if save:
            # Save feature data
            print("Saving feature data...")
            xdf_path = self.settings.PROCESSED_VERSION_DIR / "xdf.parquet"
            xdf.to_parquet(xdf_path, engine=self.settings.PARQUET_ENGINE)
            
            # Save sample
            xdf.head(100).to_csv(
                self.settings.PROCESSED_VERSION_DIR / "xdf_sample.csv",
                index=False
            )
        
        return xdf