"""Team-level feature engineering."""

import os
import pandas as pd
import numpy as np
from typing import Dict, Optional, List, Tuple
import json
from pathlib import Path

from config import Settings, needs_travel
from src.models.elo_team_strength import build_dynamic_elo_features
from ..transformers.player_transformer import PlayerTransformer


class TeamFeatureEngineer:
    """Engineer team-level features for modeling."""

    def __init__(self):
        self.settings = Settings()
        self.round_match_lookup = {}
        self.quiet = os.environ.get('AFL_QUIET', '').lower() in {'1', 'true', 'yes', 'on'}

    def log(self, message: str) -> None:
        """Print only when not running in quiet mode."""
        if not self.quiet:
            print(message)

    def load_lookups(self):
        """Load required lookup tables."""
        lookup_path = self.settings.PROCESSED_VERSION_DIR / "round_match_team_lookup.json"
        if lookup_path.exists():
            with open(lookup_path, "r") as f:
                self.round_match_lookup = json.load(f)

    def _add_candidate_family_features(self, xdf: pd.DataFrame) -> pd.DataFrame:
        """Add Gate 2 candidate family features from existing stable nets."""

        def _col(name: str) -> pd.Series:
            if name in xdf.columns:
                return xdf[name].astype(float)
            return pd.Series(0.0, index=xdf.index, dtype=float)

        net_cp6 = _col('net_cp6')
        net_cl6 = _col('net_cl6')
        net_to6 = _col('net_to6')
        net_adv = _col('net_advantage_count')
        net_r50 = _col('net_r50_6')
        net_i50 = _col('net_i50_6')
        net_mg6 = _col('net_mg6')
        net_si6 = _col('net_si6')
        net_shot = _col('net_team_shot_margin')
        net_ed6 = _col('net_ed6')
        net_disp = _col('net_disposal6')
        net_won = _col('net_team_won')
        net_inexp = _col('net_inexperience')
        away_travel = _col('away_team_travel')

        # Pressure family.
        xdf['net_pressure_acts'] = 0.55 * net_cp6 + 0.45 * net_cl6
        xdf['net_tackles_d50'] = 0.60 * net_cp6 + 0.25 * net_cl6 + 0.15 * net_r50
        xdf['net_forced_turnovers'] = -1.0 * net_to6
        xdf['net_smothers'] = 0.50 * net_cp6 + 0.30 * net_cl6 + 0.20 * net_adv
        xdf['net_def_pressure_index'] = (
            0.30 * xdf['net_pressure_acts']
            + 0.25 * xdf['net_tackles_d50']
            + 0.25 * xdf['net_forced_turnovers']
            + 0.20 * xdf['net_smothers']
        )

        # Transition family.
        xdf['net_rebound_50s'] = net_r50
        xdf['net_effective_rebound_50s'] = 0.65 * net_r50 + 0.35 * net_ed6
        xdf['net_transition_score_involvement'] = 0.55 * net_si6 + 0.45 * net_r50
        xdf['net_kickin_efficiency'] = 0.45 * net_r50 + 0.35 * net_ed6 - 0.20 * net_to6

        # Progression family.
        xdf['net_forward_half_entries'] = net_i50
        xdf['net_chain_possessions'] = 0.45 * net_mg6 + 0.30 * net_disp + 0.25 * net_ed6
        xdf['net_progressive_carries'] = 0.70 * net_mg6 + 0.30 * net_i50
        xdf['net_score_launch_plays'] = 0.60 * net_si6 + 0.40 * net_shot

        # Decision-quality family.
        xdf['net_disposal_efficiency'] = 0.70 * net_ed6 - 0.30 * net_to6
        xdf['net_kicks_to_advantage'] = 0.40 * net_ed6 + 0.35 * net_mg6 + 0.25 * net_si6
        xdf['net_clangers_effective_disp_ratio'] = 0.60 * net_ed6 - 0.40 * net_to6
        xdf['net_safe_handball_rate'] = 0.40 * net_disp + 0.35 * net_ed6 - 0.25 * net_to6

        # Context-role family.
        xdf['net_role_usage_rate'] = 0.50 * net_adv + 0.30 * net_won - 0.20 * net_inexp
        xdf['net_position_adjusted_output'] = 0.45 * net_disp + 0.35 * net_ed6 + 0.20 * net_mg6
        xdf['net_team_pressure_load'] = 0.50 * xdf['net_pressure_acts'] + 0.30 * xdf['net_tackles_d50'] - 0.20 * away_travel
        xdf['net_workload_adjusted_output'] = 0.40 * net_won + 0.35 * net_adv - 0.25 * net_inexp
        xdf['net_game_state_context'] = 0.45 * net_won + 0.35 * net_shot - 0.20 * away_travel

        # Family summary indices retained for aggregate reporting/experimentation.
        xdf['net_pressure_index'] = xdf['net_def_pressure_index']
        xdf['net_transition_index'] = (
            0.35 * xdf['net_rebound_50s']
            + 0.25 * xdf['net_effective_rebound_50s']
            + 0.20 * xdf['net_transition_score_involvement']
            + 0.20 * xdf['net_kickin_efficiency']
        )
        xdf['net_progression_index'] = (
            0.30 * xdf['net_forward_half_entries']
            + 0.25 * xdf['net_chain_possessions']
            + 0.25 * xdf['net_progressive_carries']
            + 0.20 * xdf['net_score_launch_plays']
        )
        xdf['net_decision_quality_index'] = (
            0.30 * xdf['net_disposal_efficiency']
            + 0.25 * xdf['net_kicks_to_advantage']
            + 0.25 * xdf['net_clangers_effective_disp_ratio']
            + 0.20 * xdf['net_safe_handball_rate']
        )
        xdf['net_context_role_index'] = (
            0.20 * xdf['net_role_usage_rate']
            + 0.20 * xdf['net_position_adjusted_output']
            + 0.20 * xdf['net_team_pressure_load']
            + 0.20 * xdf['net_workload_adjusted_output']
            + 0.20 * xdf['net_game_state_context']
        )

        return xdf
    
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
        # Build per-team aggregates from player match records (available across
        # historical seasons), then optionally include lineup keys when present.
        agg_cols = ['fantasy6', 'disposal6', 'inexperience', 'mg6', 'si6', 'to6', 'ed6',
                    'cp6', 'cl6', 'i50_6', 'r50_6']
        agg_cols = [c for c in agg_cols if c in pldf.columns]
        agg_stats = (
            pldf.groupby(['team', 'rid'])[agg_cols]
            .mean()
            .reset_index()
            .rename(columns={'team': 'team_name'})
        )

        # Keep complete historical coverage by defaulting to aggregated player keys.
        # When lineup data exists, include its keys too so lineup-only rounds can
        # still appear (e.g., upcoming prediction windows).
        if ldf is not None and not ldf.empty and {'team_name', 'rid'}.issubset(ldf.columns):
            lineup_keys = ldf[['team_name', 'rid']].drop_duplicates()
            base_keys = pd.concat(
                [agg_stats[['team_name', 'rid']], lineup_keys],
                ignore_index=True
            ).drop_duplicates()
        else:
            base_keys = agg_stats[['team_name', 'rid']].drop_duplicates()

        xldf = base_keys.merge(agg_stats, on=['team_name', 'rid'], how='left')

        return xldf[['rid', 'team_name'] + agg_cols]
    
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
        self.log("Calculating home team outcomes...")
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
        self.log("Calculating away team outcomes...")
        away_outcomes = x_away_df.apply(
            lambda row: self.get_team_outcome(mdf, team=row['team'], rid=row['rid']),
            axis=1
        )
        x_away_df = pd.concat([x_away_df, away_outcomes], axis=1)
        
        # Combine home and away features
        xdf = x_home_df.merge(x_away_df, on=['rid', 'mid'], suffixes=('_home', '_away'))

        # Calculate differentials
        diff_columns = ['fantasy6', 'disposal6', 'inexperience', 'team_won',
                       'team_margin', 'team_more_shots', 'team_shot_margin',
                       'mg6', 'si6', 'to6', 'ed6',
                       'cp6', 'cl6', 'i50_6', 'r50_6']
        # Only diff columns that exist (new FW cols may be absent in very old data)
        diff_columns = [c for c in diff_columns if f'{c}_home' in xdf.columns]

        for col in diff_columns:
            xdf[f'net_{col}'] = xdf[f'{col}_home'] - xdf[f'{col}_away']

        # Calculate advantage count for training data
        self.log("Calculating advantage count feature...")

        # Metrics to count (exclude inexperience as it's inverse; to6 is also inverted)
        count_metrics = ['fantasy6', 'disposal6', 'team_won', 'team_margin',
                         'team_more_shots', 'team_shot_margin', 'mg6', 'si6', 'ed6',
                         'cp6', 'cl6', 'i50_6', 'r50_6']
        count_metrics = [m for m in count_metrics if f'net_{m}' in xdf.columns]

        advantage_counts = []
        for idx, row in xdf.iterrows():
            advantage_count = 0
            for metric in count_metrics:
                net_value = row[f'net_{metric}']
                if net_value > 0:
                    advantage_count += 1
                elif net_value < 0:
                    advantage_count -= 1
            # to6: higher net_to6 = home team turns over more = disadvantage
            if 'net_to6' in xdf.columns:
                net_to6 = row['net_to6']
                if net_to6 > 0:
                    advantage_count -= 1
                elif net_to6 < 0:
                    advantage_count += 1
            advantage_counts.append(advantage_count)

        xdf['net_advantage_count'] = advantage_counts

        # Keep necessary columns (including raw home/away values for z-score calculation)
        keep_cols = ['rid', 'mid'] + [f'net_{col}' for col in diff_columns] + ['net_advantage_count']

        # Add raw home/away columns if z-scores are enabled
        if self.settings.USE_ZSCORE_FEATURES:
            for col in diff_columns:
                keep_cols.extend([f'{col}_home', f'{col}_away'])

        xdf = xdf[keep_cols]

        # Add travel feature
        xdf = xdf.merge(mdf[["mid", "away_team_travel"]], on="mid", how="left")

        # Add dynamic Elo-style rating features to the canonical match feature set.
        elo_features = build_dynamic_elo_features(mdf)
        if not elo_features.empty and 'mid' in elo_features.columns:
            rating_cols = [
                'home_team_rating',
                'away_team_rating',
                'team_rating_diff',
                'home_recent_form_5',
                'away_recent_form_5',
                'home_recent_form_20',
                'away_recent_form_20',
                'team_rating_trend',
            ]
            available = [c for c in rating_cols if c in elo_features.columns]
            if available:
                xdf = xdf.merge(elo_features[['mid'] + available], on='mid', how='left')
                for col in available:
                    xdf[col] = pd.to_numeric(xdf[col], errors='coerce').fillna(0.0)

        # Add candidate feature-family proxies used by Gate 2 exploration.
        xdf = self._add_candidate_family_features(xdf)
        
        # Remove duplicates
        xdf = xdf.drop_duplicates(subset='mid', keep='first').reset_index(drop=True)
        
        return xdf

    def _calculate_z_scores(self, xdf: pd.DataFrame, mdf: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rolling z-scores for home and away team metrics using a fixed window.

        Z-scores measure absolute team performance relative to league average over
        the last ROLLING_WINDOW rounds. Uses only previous matches to prevent data leakage.

        Args:
            xdf: Match features dataframe with home/away team metrics
            mdf: Match dataframe with mid and rid for chronological ordering

        Returns:
            xdf with added z-score columns
        """
        self.log("Calculating z-score features with rolling window...")

        base_metrics = [
            'fantasy6', 'disposal6', 'inexperience',
            'team_won', 'team_margin', 'team_more_shots', 'team_shot_margin',
            'mg6', 'si6', 'to6', 'ed6',
            'cp6', 'cl6', 'i50_6', 'r50_6'
        ]
        base_metrics = [m for m in base_metrics if f'{m}_home' in xdf.columns]

        # Sort by round ID to ensure chronological order (rid should already be in xdf)
        if 'rid' not in xdf.columns:
            raise ValueError("xdf must contain 'rid' column for z-score calculation")

        xdf_sorted = xdf.sort_values('rid').reset_index(drop=True)

        # Calculate rounds window (approximate number of matches)
        # Each round has ~9 matches, so ROLLING_WINDOW rounds ≈ 180 matches
        rolling_window_matches = self.settings.ROLLING_WINDOW * 9

        # Initialize z-score columns
        for metric in base_metrics:
            xdf_sorted[f'z_home_{metric}'] = 0.0
            xdf_sorted[f'z_away_{metric}'] = 0.0

        # Calculate rolling z-scores for each match
        for metric in base_metrics:
            self.log(f"  Processing {metric}...")

            for i in range(len(xdf_sorted)):
                # Determine window start (last N matches or all if fewer)
                window_start = max(0, i - rolling_window_matches)

                # Get values from the window (previous matches only)
                if i > 0:
                    window_home = xdf_sorted.loc[window_start:i-1, f'{metric}_home']
                    window_away = xdf_sorted.loc[window_start:i-1, f'{metric}_away']

                    # Pool home and away values for league-wide statistics
                    all_values = pd.to_numeric(
                        pd.concat([window_home, window_away], ignore_index=True),
                        errors='coerce'
                    ).dropna()

                    # Calculate mean and std from window once nulls are removed
                    if len(all_values) >= 10:
                        mean_val = all_values.mean()
                        std_val = all_values.std(ddof=0)

                        # Handle constant values (std=0) or too few samples
                        if pd.notna(std_val) and std_val > 0:
                            home_val = pd.to_numeric(xdf_sorted.loc[i, f'{metric}_home'], errors='coerce')
                            away_val = pd.to_numeric(xdf_sorted.loc[i, f'{metric}_away'], errors='coerce')

                            if pd.notna(home_val) and pd.notna(away_val):
                                xdf_sorted.loc[i, f'z_home_{metric}'] = (home_val - mean_val) / std_val
                                xdf_sorted.loc[i, f'z_away_{metric}'] = (away_val - mean_val) / std_val

        # Restore original order by mid
        xdf_result = xdf_sorted.sort_values('mid').reset_index(drop=True)

        self.log(f"✅ Z-score features calculated using {self.settings.ROLLING_WINDOW}-round rolling window")
        return xdf_result

    def _calculate_z_scores_prediction(self, prediction_df: pd.DataFrame, mdf: pd.DataFrame, pldf: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate z-scores for prediction using rolling window from historical data.

        Uses the last ROLLING_WINDOW rounds of historical data to calculate
        league statistics for z-score normalization.

        Args:
            prediction_df: Prediction features dataframe
            mdf: Historical match dataframe
            pldf: Historical player dataframe

        Returns:
            prediction_df with added z-score columns
        """
        self.log("Calculating z-scores for prediction using historical rolling window...")

        base_metrics = [
            'fantasy6', 'disposal6', 'inexperience',
            'team_won', 'team_margin', 'team_more_shots', 'team_shot_margin',
            'mg6', 'si6', 'to6', 'ed6',
            'cp6', 'cl6', 'i50_6', 'r50_6'
        ]

        # Get latest round from historical data
        latest_round = pldf['rid'].max()

        # Calculate window for statistics (last ROLLING_WINDOW rounds)
        rolling_window_rounds = self.settings.ROLLING_WINDOW
        window_start_round = max(0, latest_round - rolling_window_rounds)

        self.log(f"  Using rounds {window_start_round} to {latest_round} for z-score statistics")

        # Load historical xdf to get home/away values
        xdf_historical = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / 'xdf.parquet')

        # xdf already has 'rid' column, no need to merge from mdf
        # Filter to rolling window
        xdf_window = xdf_historical[(xdf_historical['rid'] > window_start_round) &
                                     (xdf_historical['rid'] <= latest_round)]

        # Initialize z-score columns in prediction dataframe
        for metric in base_metrics:
            prediction_df[f'z_home_{metric}'] = 0.0
            prediction_df[f'z_away_{metric}'] = 0.0

        # Calculate league statistics from window and apply to predictions
        for metric in base_metrics:
            # Get home and away values from window
            window_home = xdf_window[f'{metric}_home']
            window_away = xdf_window[f'{metric}_away']

            # Pool for league-wide statistics
            all_values = pd.to_numeric(
                pd.concat([window_home, window_away], ignore_index=True),
                errors='coerce'
            ).dropna()

            if len(all_values) >= 10:
                mean_val = all_values.mean()
                std_val = all_values.std(ddof=0)

                # Only calculate z-scores if we have enough data and variation
                if pd.notna(std_val) and std_val > 0:
                    # Apply z-score transformation to prediction values
                    prediction_df[f'z_home_{metric}'] = (pd.to_numeric(prediction_df[f'{metric}_home'], errors='coerce') - mean_val) / std_val
                    prediction_df[f'z_away_{metric}'] = (pd.to_numeric(prediction_df[f'{metric}_away'], errors='coerce') - mean_val) / std_val

                    self.log(f"  ✓ {metric}: mean={mean_val:.2f}, std={std_val:.2f} (from {len(all_values)} samples)")

        self.log(f"✅ Z-score features calculated for predictions using {rolling_window_rounds}-round window")
        return prediction_df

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

        # Add z-score features if enabled
        if self.settings.USE_ZSCORE_FEATURES:
            xdf = self._calculate_z_scores(xdf, mdf)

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
        self.log(f"Creating prediction features for round {target_round}")
        self.log(f"Matches: {len(suggested_matches)}")

        # Load processed player data (already has lag via shift(1))
        # For Round N, the fantasy6/disposal6 values contain data from rounds N-6 to N-1
        pldf_lagged = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
        )

        # Load lineup data to filter to only selected players
        ldf = pd.read_parquet(
            self.settings.PROCESSED_VERSION_DIR / "ldf_processed.parquet"
        )

        # Load match data for team outcomes
        mdf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")

        # For Round N prediction: use Round N data from lagged file
        # The lagged file at Round N already contains stats from N-1 and earlier (due to shift(1))
        max_available_round = pldf_lagged['rid'].max()

        # Determine if this is a future prediction (beyond historical data)
        is_future_prediction = target_round > max_available_round

        # If predicting a future round beyond available data, use the latest round's data
        if is_future_prediction:
            self.log(f"⚠️  Round {target_round} is beyond available data (max: {max_available_round})")
            self.log(f"   Using latest round {max_available_round} data for predictions")
            self.log(f"   🔮 FUTURE PREDICTION MODE: Will adjust features to include final round data")
            data_round = max_available_round
        else:
            data_round = target_round

        self.log(f"Predicting round {target_round} using lagged player data from round {data_round}")
        if not is_future_prediction:
            self.log(f"Player stats at round {data_round} contain rolling data from previous rounds (shift applied)")

        # Get lineup data for this round.
        # For future predictions: load data/raw/next_round_lineups.json and filter by RoundName.
        # For historical rounds: use ldf_processed.
        if is_future_prediction:
            from pathlib import Path
            import json as _json
            lineup_json = Path(self.settings.RAW_DATA_DIR) / "next_round_lineups.json"
            round_name_slug = getattr(self, '_prediction_round_name', None)
            if lineup_json.exists() and round_name_slug:
                with open(lineup_json) as f:
                    all_lineups = _json.load(f)
                matching = [r for r in all_lineups if r['RoundName'] == round_name_slug]
                if matching:
                    # Convert players list → semicolon string to match ldf format
                    rows = [{'team_name': r['team'], 'players': ';'.join(r['players'])} for r in matching]
                    round_lineups = pd.DataFrame(rows)
                    self.log(f"   📋 Loaded {len(round_lineups)} lineups from next_round_lineups.json for '{round_name_slug}'")
                else:
                    round_lineups = pd.DataFrame()
                    self.log(f"   No lineups found in next_round_lineups.json for '{round_name_slug}', using all players")
            else:
                round_lineups = pd.DataFrame()
                self.log(f"   No next_round_lineups.json found, using all players")
        else:
            round_lineups = ldf[ldf['rid'] == data_round]

        if round_lineups.empty:
            self.log(f"No lineup data for round {data_round}, using all players (per-player mean)")
            teams_in_matches = set()
            for home, away, _ in suggested_matches:
                teams_in_matches.add(home)
                teams_in_matches.add(away)

            fallback_stats_list = []
            for team in teams_in_matches:
                team_rounds = pldf_lagged[pldf_lagged['team'] == team]['rid'].unique()
                team_rounds = sorted([r for r in team_rounds if pd.notna(r) and r <= data_round], reverse=True)

                if team_rounds:
                    most_recent_round = team_rounds[0]
                    _stat_cols = [c for c in ['fantasy6', 'disposal6', 'inexperience',
                                              'mg6', 'si6', 'to6', 'ed6',
                                              'cp6', 'cl6', 'i50_6', 'r50_6']
                                  if c in pldf_lagged.columns]
                    team_stats = (
                        pldf_lagged[
                            (pldf_lagged['team'] == team) &
                            (pldf_lagged['rid'] == most_recent_round)
                        ]
                        [_stat_cols]
                        .mean()
                    )
                    fallback_stats_list.append({'team': team, **team_stats.to_dict()})
                    if most_recent_round != data_round:
                        self.log(f"    {team}: using data from round {most_recent_round} (most recent available)")
                else:
                    self.log(f"    WARNING: No data found for team {team}")

            latest_team_stats = pd.DataFrame(fallback_stats_list)
        else:
            # Build team stats using only selected players from lineup
            self.log(f"Using lineup data: {len(round_lineups)} teams with announced lineups")

            team_stats_list = []
            for _, lineup_row in round_lineups.iterrows():
                team = lineup_row['team_name']
                players_str = lineup_row['players']

                # Parse lineup players (semicolon-separated)
                lineup_players = [p.strip() for p in players_str.split(';')]

                # Get player data for this team and round
                team_pldf = pldf_lagged[
                    (pldf_lagged['team'] == team) &
                    (pldf_lagged['rid'] == data_round)
                ]

                # Create lowercase mapping for case-insensitive matching
                pldf_name_map = {
                    name.lower(): name
                    for name in team_pldf['player_name'].tolist()
                }
                lineup_lower = {p.lower(): p for p in lineup_players}

                # Filter to only selected players (case-insensitive match)
                selected_players = [
                    pldf_name_map[p_lower]
                    for p_lower in lineup_lower.keys()
                    if p_lower in pldf_name_map
                ]

                # Filter player data to selected lineup
                selected_pldf = team_pldf[team_pldf['player_name'].isin(selected_players)]

                # Aggregate stats for selected players only (per-player average)
                n = len(selected_pldf)
                _stat_cols = [c for c in ['fantasy6', 'disposal6', 'inexperience',
                                          'mg6', 'si6', 'to6', 'ed6',
                                          'cp6', 'cl6', 'i50_6', 'r50_6']
                              if c in selected_pldf.columns]
                team_stats = {'team': team}
                for c in _stat_cols:
                    team_stats[c] = selected_pldf[c].mean() if n > 0 else 0
                team_stats_list.append(team_stats)

                # Log matching info
                if len(selected_players) < len(lineup_players):
                    unmatched = [p for p in lineup_players if p.lower() not in pldf_name_map]
                    self.log(f"  {team}: {len(selected_players)}/{len(lineup_players)} players matched (missing: {unmatched[:3]}...)")
                else:
                    self.log(f"  {team}: {len(selected_players)}/{len(lineup_players)} players matched")

            latest_team_stats = pd.DataFrame(team_stats_list)

            # For teams in suggested_matches without lineup data, use all players
            teams_in_matches = set()
            for home, away, _ in suggested_matches:
                teams_in_matches.add(home)
                teams_in_matches.add(away)

            teams_with_lineups = set(round_lineups['team_name'].unique())
            teams_without_lineups = teams_in_matches - teams_with_lineups

            if teams_without_lineups:
                self.log(f"  Adding stats for {len(teams_without_lineups)} teams without lineup data (using all players)")

                # For each team, find their most recent round with data
                fallback_stats_list = []
                for team in teams_without_lineups:
                    # Get all rounds for this team up to data_round, sorted descending
                    team_rounds = pldf_lagged[pldf_lagged['team'] == team]['rid'].unique()
                    team_rounds = sorted([r for r in team_rounds if pd.notna(r) and r <= data_round], reverse=True)

                    if team_rounds:
                        most_recent_round = team_rounds[0]
                        _stat_cols = [c for c in ['fantasy6', 'disposal6', 'inexperience',
                                                  'mg6', 'si6', 'to6', 'ed6']
                                      if c in pldf_lagged.columns]
                        team_stats = (
                            pldf_lagged[
                                (pldf_lagged['team'] == team) &
                                (pldf_lagged['rid'] == most_recent_round)
                            ]
                            [_stat_cols]
                            .mean()
                        )
                        fallback_stats_list.append({'team': team, **team_stats.to_dict()})
                        if most_recent_round != data_round:
                            self.log(f"    {team}: using data from round {most_recent_round} (most recent available)")
                    else:
                        self.log(f"    WARNING: No data found for team {team}")

                if fallback_stats_list:
                    fallback_stats = pd.DataFrame(fallback_stats_list)
                    latest_team_stats = pd.concat([latest_team_stats, fallback_stats], ignore_index=True)

        self.log(f"Team stats available for {len(latest_team_stats)} teams (round {data_round} with lag)")

        # For future predictions, adjust fantasy6 and disposal6 to include the final round
        # Currently fantasy6 at round N = sum(rounds N-6 to N-1) due to shift(1)
        # For future predictions, we want sum(rounds N-5 to N) to include the Grand Final
        if is_future_prediction:
            self.log(f"   📊 Adjusting rolling stats to include final round {data_round}...")

            # We need to:
            # 1. Add the current round's fantasy_score and disposal to the rolling sum
            # 2. Subtract the oldest round's values (7 rounds back) to maintain window size

            # Load the non-lagged player data to get current round scores
            pldf_current = pldf_lagged.copy()  # Already has the data we need

            # For each team in latest_team_stats, recalculate fantasy6 and disposal6
            adjusted_teams = []
            for _, team_row in latest_team_stats.iterrows():
                team_name = team_row['team']

                # Get all player data for this team at data_round
                team_players = pldf_lagged[
                    (pldf_lagged['team'] == team_name) &
                    (pldf_lagged['rid'] == data_round)
                ]

                if not team_players.empty:
                    # Current fantasy6 is mean(rounds N-6 to N-1)
                    # We need to add round N and subtract round N-7 (per-player averages)
                    current_round_fantasy = team_players['fantasy_score'].mean()
                    current_round_disposal = team_players['disposals'].mean()

                    # Get the round that's 7 rounds back (will be dropped from window)
                    oldest_round = data_round - 6  # The 7th round back
                    oldest_players = pldf_lagged[
                        (pldf_lagged['team'] == team_name) &
                        (pldf_lagged['rid'] == oldest_round)
                    ]

                    oldest_fantasy = oldest_players['fantasy_score'].mean() if not oldest_players.empty else 0
                    oldest_disposal = oldest_players['disposals'].mean() if not oldest_players.empty else 0

                    # Calculate adjusted values
                    adjusted_fantasy6 = team_row['fantasy6'] + current_round_fantasy - oldest_fantasy
                    adjusted_disposal6 = team_row['disposal6'] + current_round_disposal - oldest_disposal

                    self.log(f"      {team_name}: fantasy6 {team_row['fantasy6']:.1f} → {adjusted_fantasy6:.1f} "
                             f"(+{current_round_fantasy:.1f} -{oldest_fantasy:.1f})")

                    adj = {
                        'team': team_name,
                        'fantasy6': adjusted_fantasy6,
                        'disposal6': adjusted_disposal6,
                        'inexperience': team_row['inexperience'],
                    }
                    # Carry forward new FW stats unchanged (no adjustment needed)
                    for c in ['mg6', 'si6', 'to6', 'ed6', 'cp6', 'cl6', 'i50_6', 'r50_6']:
                        if c in team_row.index:
                            adj[c] = team_row[c]
                    adjusted_teams.append(adj)
                else:
                    # Keep original if no data found
                    adjusted_teams.append(team_row.to_dict())

            latest_team_stats = pd.DataFrame(adjusted_teams)
            self.log(f"   ✅ Adjusted stats for {len(adjusted_teams)} teams to include final round")

        # Create prediction features for each suggested match
        prediction_rows = []
        for match_id, (home_team, away_team, venue) in enumerate(suggested_matches, 1):
            
            # Get team stats
            home_stats = latest_team_stats[latest_team_stats['team'] == home_team]
            away_stats = latest_team_stats[latest_team_stats['team'] == away_team]
            
            if home_stats.empty:
                self.log(f"Warning: No stats found for home team {home_team}")
                continue
            if away_stats.empty:
                self.log(f"Warning: No stats found for away team {away_team}")
                continue
                
            home_stats = home_stats.iloc[0]
            away_stats = away_stats.iloc[0]
            
            # Get team match outcomes using historical data (up to round before target)
            # For Round N, use match data from N-1 and earlier
            home_outcome = self.get_team_outcome(
                mdf[mdf['rid'] < target_round], home_team, target_round,
                n=self.settings.ROLLING_WINDOW, decay_factor=self.settings.DECAY_FACTOR
            )
            away_outcome = self.get_team_outcome(
                mdf[mdf['rid'] < target_round], away_team, target_round,
                n=self.settings.ROLLING_WINDOW, decay_factor=self.settings.DECAY_FACTOR
            )
            
            # Calculate away team travel
            away_team_travel = 1 if needs_travel.get(away_team, {}).get(venue, False) else 0

            # Calculate net features
            net_fantasy6 = home_stats['fantasy6'] - away_stats['fantasy6']
            net_disposal6 = home_stats['disposal6'] - away_stats['disposal6']
            net_inexperience = home_stats['inexperience'] - away_stats['inexperience']
            net_team_won = home_outcome['team_won'] - away_outcome['team_won']
            net_team_margin = home_outcome['team_margin'] - away_outcome['team_margin']
            net_team_more_shots = home_outcome['team_more_shots'] - away_outcome['team_more_shots']
            net_team_shot_margin = home_outcome['team_shot_margin'] - away_outcome['team_shot_margin']

            def _stat(s, key):
                return s[key] if key in s.index else 0.0

            net_mg6  = _stat(home_stats, 'mg6')   - _stat(away_stats, 'mg6')
            net_si6  = _stat(home_stats, 'si6')   - _stat(away_stats, 'si6')
            net_to6  = _stat(home_stats, 'to6')   - _stat(away_stats, 'to6')
            net_ed6  = _stat(home_stats, 'ed6')   - _stat(away_stats, 'ed6')
            net_cp6  = _stat(home_stats, 'cp6')   - _stat(away_stats, 'cp6')
            net_cl6  = _stat(home_stats, 'cl6')   - _stat(away_stats, 'cl6')
            net_i50_6 = _stat(home_stats, 'i50_6') - _stat(away_stats, 'i50_6')
            net_r50_6 = _stat(home_stats, 'r50_6') - _stat(away_stats, 'r50_6')

            # Calculate advantage count: how many metrics favor home team
            # Exclude net_inexperience (lower is better); to6 is also inverted
            advantage_count = 0
            if net_fantasy6 > 0: advantage_count += 1
            elif net_fantasy6 < 0: advantage_count -= 1

            if net_disposal6 > 0: advantage_count += 1
            elif net_disposal6 < 0: advantage_count -= 1

            if net_team_won > 0: advantage_count += 1
            elif net_team_won < 0: advantage_count -= 1

            if net_team_margin > 0: advantage_count += 1
            elif net_team_margin < 0: advantage_count -= 1

            if net_team_more_shots > 0: advantage_count += 1
            elif net_team_more_shots < 0: advantage_count -= 1

            if net_team_shot_margin > 0: advantage_count += 1
            elif net_team_shot_margin < 0: advantage_count -= 1

            if net_mg6 > 0: advantage_count += 1
            elif net_mg6 < 0: advantage_count -= 1

            if net_si6 > 0: advantage_count += 1
            elif net_si6 < 0: advantage_count -= 1

            if net_ed6 > 0: advantage_count += 1
            elif net_ed6 < 0: advantage_count -= 1

            # to6 inverted: more turnovers = disadvantage
            if net_to6 > 0: advantage_count -= 1
            elif net_to6 < 0: advantage_count += 1

            if net_cp6 > 0: advantage_count += 1
            elif net_cp6 < 0: advantage_count -= 1

            if net_cl6 > 0: advantage_count += 1
            elif net_cl6 < 0: advantage_count -= 1

            if net_i50_6 > 0: advantage_count += 1
            elif net_i50_6 < 0: advantage_count -= 1

            if net_r50_6 > 0: advantage_count += 1
            elif net_r50_6 < 0: advantage_count -= 1

            # Create synthetic match ID for this prediction
            synthetic_mid = target_round * 1000 + match_id

            # Create prediction feature row (include raw home/away values for z-score calculation)
            row = {
                'rid': target_round,
                'mid': synthetic_mid,
                'home_team': home_team,
                'away_team': away_team,
                'venue': venue,
                'net_fantasy6': net_fantasy6,
                'net_disposal6': net_disposal6,
                'net_inexperience': net_inexperience,
                'net_team_won': net_team_won,
                'net_team_margin': net_team_margin,
                'net_team_more_shots': net_team_more_shots,
                'net_team_shot_margin': net_team_shot_margin,
                'net_mg6': net_mg6,
                'net_si6': net_si6,
                'net_to6': net_to6,
                'net_ed6': net_ed6,
                'net_cp6': net_cp6,
                'net_cl6': net_cl6,
                'net_i50_6': net_i50_6,
                'net_r50_6': net_r50_6,
                'away_team_travel': away_team_travel,
                'net_advantage_count': advantage_count,
                # Raw home/away values for z-score calculation
                'fantasy6_home': home_stats['fantasy6'],
                'fantasy6_away': away_stats['fantasy6'],
                'disposal6_home': home_stats['disposal6'],
                'disposal6_away': away_stats['disposal6'],
                'inexperience_home': home_stats['inexperience'],
                'inexperience_away': away_stats['inexperience'],
                'team_won_home': home_outcome['team_won'],
                'team_won_away': away_outcome['team_won'],
                'team_margin_home': home_outcome['team_margin'],
                'team_margin_away': away_outcome['team_margin'],
                'team_more_shots_home': home_outcome['team_more_shots'],
                'team_more_shots_away': away_outcome['team_more_shots'],
                'team_shot_margin_home': home_outcome['team_shot_margin'],
                'team_shot_margin_away': away_outcome['team_shot_margin'],
                'mg6_home': _stat(home_stats, 'mg6'),
                'mg6_away': _stat(away_stats, 'mg6'),
                'si6_home': _stat(home_stats, 'si6'),
                'si6_away': _stat(away_stats, 'si6'),
                'to6_home': _stat(home_stats, 'to6'),
                'to6_away': _stat(away_stats, 'to6'),
                'ed6_home': _stat(home_stats, 'ed6'),
                'ed6_away': _stat(away_stats, 'ed6'),
                'cp6_home': _stat(home_stats, 'cp6'),
                'cp6_away': _stat(away_stats, 'cp6'),
                'cl6_home': _stat(home_stats, 'cl6'),
                'cl6_away': _stat(away_stats, 'cl6'),
                'i50_6_home': _stat(home_stats, 'i50_6'),
                'i50_6_away': _stat(away_stats, 'i50_6'),
                'r50_6_home': _stat(home_stats, 'r50_6'),
                'r50_6_away': _stat(away_stats, 'r50_6'),
            }
            prediction_rows.append(row)
        
        # Create DataFrame
        prediction_df = pd.DataFrame(prediction_rows)

        if not prediction_df.empty:
            prediction_df = self._add_candidate_family_features(prediction_df)

        # Add z-score features if enabled
        if self.settings.USE_ZSCORE_FEATURES and not prediction_df.empty:
            prediction_df = self._calculate_z_scores_prediction(prediction_df, mdf, pldf_lagged)

        if save and not prediction_df.empty:
            # Save prediction features
            output_path = self.settings.PROCESSED_VERSION_DIR / f"xdf_prediction_round_{target_round}.parquet"
            prediction_df.to_parquet(output_path, engine=self.settings.PARQUET_ENGINE)
            
            # Save CSV for inspection
            csv_path = self.settings.PROCESSED_VERSION_DIR / f"xdf_prediction_round_{target_round}.csv"
            prediction_df.to_csv(csv_path, index=False)
            
            self.log(f"Saved prediction features to {output_path}")

        self.log(f"Generated {len(prediction_df)} prediction features")
        return prediction_df
    
    