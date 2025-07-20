"""Team-level feature engineering."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List, Tuple
import json
from pathlib import Path

from config import Settings, needs_travel
from ..transformers.player_transformer import PlayerTransformer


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
    
    def get_team_outcome(self, mdf: pd.DataFrame, team: str, rid: int, n: int = None, decay_factor: float = None) -> pd.Series:
        """Calculate team's recent performance metrics with exponential decay weighting."""
        # Use config defaults if not provided
        if n is None:
            n = self.settings.ROLLING_WINDOW
        if decay_factor is None:
            decay_factor = self.settings.DECAY_FACTOR
            
        mdf_sorted = mdf.sort_values('rid')
        
        # Get past games
        past_games = mdf_sorted[mdf_sorted['rid'] < rid]
        
        # Filter for team's games
        team_games = past_games[
            (past_games['team_1_team_name'] == team) | 
            (past_games['team_2_team_name'] == team)
        ].tail(n)
        
        # Create exponential weights (most recent game gets highest weight)
        num_games = len(team_games)
        if num_games > 0:
            weights = [decay_factor ** (num_games - 1 - i) for i in range(num_games)]
        else:
            weights = []
        
        # Initialize metrics
        wins = 0
        total_margin = 0
        shot_advantage_count = 0
        total_shot_margin = 0
        
        for i, (_, row) in enumerate(team_games.iterrows()):
            weight = weights[i]  # Get weight for this game
            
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
            
            # Apply weighted calculations
            if team_score > opp_score:
                wins += weight
            total_margin += (team_score - opp_score) * weight
            
            if team_shots > opp_shots:
                shot_advantage_count += weight
            total_shot_margin += (team_shots - opp_shots) * weight
        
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
    
    def engineer_prediction_features(self, 
                                   target_round: int, 
                                   suggested_matches: List[Tuple[str, str, str]], 
                                   save: bool = False) -> pd.DataFrame:
        """Create features for predicting specific matches using current data.
        
        Args:
            target_round: Round number being predicted
            suggested_matches: List of (home_team, away_team, venue) tuples
            save: Whether to save the prediction features
            
        Returns:
            DataFrame with prediction features for each match
        """
        print(f"Creating prediction features for round {target_round}")
        print(f"Matches: {len(suggested_matches)}")
        
        # Get current team stats using non-lagged player data
        player_transformer = PlayerTransformer()
        pldf_current = player_transformer.transform_for_prediction(save=False)
        
        # Load match data for team outcomes
        mdf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")
        
        # Get latest round with data
        latest_round = pldf_current['rid'].max()
        print(f"Using data up to round {latest_round} for prediction")
        
        # Aggregate current team stats from latest round
        latest_team_stats = (
            pldf_current[pldf_current['rid'] == latest_round]
            .groupby('team')[['fantasy6', 'disposal6', 'inexperience']]
            .sum()
            .reset_index()
        )
        
        print(f"Team stats available for {len(latest_team_stats)} teams")
        
        # Create prediction features for each suggested match
        prediction_rows = []
        for match_id, (home_team, away_team, venue) in enumerate(suggested_matches, 1):
            
            # Get team stats
            home_stats = latest_team_stats[latest_team_stats['team'] == home_team]
            away_stats = latest_team_stats[latest_team_stats['team'] == away_team]
            
            if home_stats.empty:
                print(f"Warning: No stats found for home team {home_team}")
                continue
            if away_stats.empty:
                print(f"Warning: No stats found for away team {away_team}")
                continue
                
            home_stats = home_stats.iloc[0]
            away_stats = away_stats.iloc[0]
            
            # Get team match outcomes using historical data
            home_outcome = self.get_team_outcome(
                mdf[mdf['rid'] <= latest_round], home_team, latest_round + 1,
                n=self.settings.ROLLING_WINDOW, decay_factor=self.settings.DECAY_FACTOR
            )
            away_outcome = self.get_team_outcome(
                mdf[mdf['rid'] <= latest_round], away_team, latest_round + 1,
                n=self.settings.ROLLING_WINDOW, decay_factor=self.settings.DECAY_FACTOR
            )
            
            # Calculate away team travel
            away_team_travel = 1 if needs_travel.get(away_team, {}).get(venue, False) else 0
            
            # Create synthetic match ID for this prediction
            synthetic_mid = target_round * 1000 + match_id
            
            # Create prediction feature row
            row = {
                'rid': target_round,
                'mid': synthetic_mid,
                'home_team': home_team,
                'away_team': away_team, 
                'venue': venue,
                'net_fantasy6': home_stats['fantasy6'] - away_stats['fantasy6'],
                'net_disposal6': home_stats['disposal6'] - away_stats['disposal6'],
                'net_inexperience': home_stats['inexperience'] - away_stats['inexperience'],
                'net_team_won': home_outcome['team_won'] - away_outcome['team_won'],
                'net_team_margin': home_outcome['team_margin'] - away_outcome['team_margin'],
                'net_team_more_shots': home_outcome['team_more_shots'] - away_outcome['team_more_shots'],
                'net_team_shot_margin': home_outcome['team_shot_margin'] - away_outcome['team_shot_margin'],
                'away_team_travel': away_team_travel
            }
            prediction_rows.append(row)
        
        # Create DataFrame
        prediction_df = pd.DataFrame(prediction_rows)
        
        if save and not prediction_df.empty:
            # Save prediction features
            output_path = self.settings.PROCESSED_VERSION_DIR / f"xdf_prediction_round_{target_round}.parquet"
            prediction_df.to_parquet(output_path, engine=self.settings.PARQUET_ENGINE)
            
            # Save CSV for inspection
            csv_path = self.settings.PROCESSED_VERSION_DIR / f"xdf_prediction_round_{target_round}.csv"
            prediction_df.to_csv(csv_path, index=False)
            
            print(f"Saved prediction features to {output_path}")
        
        print(f"Generated {len(prediction_df)} prediction features")
        return prediction_df
    
    