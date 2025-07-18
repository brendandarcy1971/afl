#!/usr/bin/env python3
"""
Custom match prediction script that takes team names and venue as input.
Calculates all necessary features from historical data to predict match outcomes.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import pandas as pd
import numpy as np
from datetime import datetime
from config import Settings
from config.mappings import team_cities, venue_cities, needs_travel
from config.columns import FEATURE_CONTINUOUS, FEATURE_BINARY

class CustomMatchPredictor:
    """Predict outcomes for custom matches using team names and venue."""
    
    def __init__(self):
        self.settings = Settings()
        self.model = None
        self.ohe = None  # Store the fitted OneHotEncoder from training
        self.historical_data = {}
        self.load_model()
        self.load_historical_data()
    
    def load_model(self):
        """Load the trained model and fitted OneHotEncoder."""
        try:
            import joblib
            model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
            ohe_path = self.settings.PROCESSED_VERSION_DIR / 'ohe.pkl'
            
            if not model_path.exists():
                raise FileNotFoundError(f"No trained model found at {model_path}")
            if not ohe_path.exists():
                raise FileNotFoundError(f"No fitted OneHotEncoder found at {ohe_path}")
                
            self.model = joblib.load(model_path)
            self.ohe = joblib.load(ohe_path)
            print(f"Model loaded from {model_path}")
            print(f"OneHotEncoder loaded from {ohe_path}")
        except ImportError:
            print("Warning: joblib not available. Install with: pip install joblib")
            self.model = None
            self.ohe = None
    
    def load_historical_data(self):
        """Load historical data for feature calculation."""
        try:
            # Load processed data files
            data_files = {
                'players': 'pldf_processed.parquet',
                'lineups': 'ldf_processed.parquet', 
                'matches': 'mdf_processed.parquet'
            }
            
            for key, filename in data_files.items():
                path = self.settings.PROCESSED_VERSION_DIR / filename
                if path.exists():
                    self.historical_data[key] = pd.read_parquet(path)
                    print(f"Loaded {key} data: {len(self.historical_data[key])} records")
                else:
                    print(f"Warning: {path} not found")
                    
        except ImportError:
            print("Warning: pandas not available. Install with: pip install pandas")
            self.historical_data = {}
    
    def calculate_team_features(self, team_name, opponent_name, venue, current_year=2025, verbose=False):
        """Calculate all team-based features for a match using exact training methodology."""
        if not self.historical_data:
            print("No historical data available. Install pandas and run data processing.")
            return None
            
        features = {}
        
        # Get the latest round from processed data (Round 19)
        players_df = self.historical_data['players']
        matches_df = self.historical_data['matches']
        
        latest_round = players_df['rid'].max()
        if verbose:
            print(f"Using data through Round {latest_round}")
        
        # Get team aggregated features from latest round
        team_features = self.get_team_aggregated_features(team_name, latest_round)
        opponent_features = self.get_team_aggregated_features(opponent_name, latest_round)
        
        # Get team performance stats from latest round
        team_performance = self.get_team_performance_stats(team_name, latest_round)
        opponent_performance = self.get_team_performance_stats(opponent_name, latest_round)
        
        # Calculate feature differentials (home - away)
        features['net_fantasy6'] = team_features['fantasy6'] - opponent_features['fantasy6']
        features['net_disposal6'] = team_features['disposal6'] - opponent_features['disposal6']
        features['net_inexperience'] = team_features['inexperience'] - opponent_features['inexperience']
        features['net_team_won'] = team_performance['wins'] - opponent_performance['wins']
        features['net_team_margin'] = team_performance['total_margin'] - opponent_performance['total_margin']
        features['net_team_more_shots'] = team_performance['shot_advantages'] - opponent_performance['shot_advantages']
        features['net_team_shot_margin'] = team_performance['shot_margin'] - opponent_performance['shot_margin']
        
        # Calculate travel feature (1 if away team needs to travel, 0 otherwise)
        # Handle team name mapping discrepancies
        away_team_mapped = self.map_team_name_for_travel(opponent_name)
        features['away_team_travel'] = 1 if needs_travel.get(away_team_mapped, {}).get(venue, False) else 0
        
        return features
    
    def map_team_name_for_travel(self, team_name):
        """Map team names to match travel mapping keys."""
        team_name_mapping = {
            'Greater Western Sydney': 'GWS',
            'Brisbane Lions': 'Brisbane',  # Handle other potential mismatches
            'North Melbourne': 'Kangaroos',  # Common alternative
        }
        return team_name_mapping.get(team_name, team_name)
    
    def get_team_aggregated_features(self, team_name, latest_round):
        """Get team-level aggregated features from latest round data."""
        players_df = self.historical_data['players']
        
        # Get the team's latest round data
        team_data = players_df[
            (players_df['team'] == team_name) & 
            (players_df['rid'] == latest_round)
        ]
        
        if len(team_data) == 0:
            print(f"Warning: No data found for {team_name} in round {latest_round}")
            return {
                'fantasy6': 0.0,
                'disposal6': 0.0,
                'inexperience': 0.0
            }
        
        # Sum across all players in the team (like training pipeline)
        # Use pre-calculated rolling values if available
        fantasy6 = team_data['fantasy6'].fillna(0).sum()
        disposal6 = team_data['disposal6'].fillna(0).sum()
        inexperience = team_data['inexperience'].fillna(0).sum()
        
        return {
            'fantasy6': fantasy6,
            'disposal6': disposal6,
            'inexperience': inexperience
        }
    
    def get_team_performance_stats(self, team_name, latest_round):
        """Get team performance stats from last 6 games before latest round."""
        matches_df = self.historical_data['matches']
        
        # Get team's recent matches (last 6 games before latest round)
        team_matches = matches_df[
            ((matches_df['team_1_team_name'] == team_name) |
             (matches_df['team_2_team_name'] == team_name)) &
            (matches_df['rid'] < latest_round)  # Before latest round
        ].copy()
        
        if len(team_matches) == 0:
            print(f"Warning: No match history found for {team_name}")
            return {
                'wins': 0,
                'total_margin': 0,
                'shot_advantages': 0,
                'shot_margin': 0
            }
        
        # Get last 6 matches
        recent_matches = team_matches.nlargest(6, 'rid')
        
        # Calculate cumulative stats over 6 games (not averages!)
        wins = 0
        total_margin = 0
        shot_advantages = 0
        shot_margin = 0
        
        for _, match in recent_matches.iterrows():
            # Determine if team was home or away
            if match['team_1_team_name'] == team_name:
                # Team is home
                team_score = match['team_1_final_goals'] * 6 + match['team_1_final_behinds']
                opp_score = match['team_2_final_goals'] * 6 + match['team_2_final_behinds']
                team_shots = match['team_1_final_goals'] + match['team_1_final_behinds']
                opp_shots = match['team_2_final_goals'] + match['team_2_final_behinds']
            else:
                # Team is away
                team_score = match['team_2_final_goals'] * 6 + match['team_2_final_behinds']
                opp_score = match['team_1_final_goals'] * 6 + match['team_1_final_behinds']
                team_shots = match['team_2_final_goals'] + match['team_2_final_behinds']
                opp_shots = match['team_1_final_goals'] + match['team_1_final_behinds']
            
            # Accumulate stats
            if team_score > opp_score:
                wins += 1
                
            margin = team_score - opp_score
            total_margin += margin
            
            if team_shots > opp_shots:
                shot_advantages += 1
                
            shot_diff = team_shots - opp_shots
            shot_margin += shot_diff
        
        return {
            'wins': wins,
            'total_margin': total_margin,
            'shot_advantages': shot_advantages,
            'shot_margin': shot_margin
        }
    
    def calculate_rolling_fantasy(self, player_data, window=6):
        """Calculate rolling fantasy score totals."""
        if len(player_data) == 0:
            return 0.0
            
        # Calculate fantasy scores using weights
        weights = self.settings.FANTASY_SCORE_WEIGHTS
        
        fantasy_scores = (
            player_data['kicks'] * weights['kicks'] +
            player_data['handballs'] * weights['handballs'] +
            player_data['marks'] * weights['marks'] +
            player_data['tackles'] * weights['tackles'] +
            player_data['contested_possessions'] * weights['contested_possessions'] +
            player_data['uncontested_possessions'] * weights['uncontested_possessions'] +
            player_data['disposals'] * weights['disposals'] +
            player_data['percentage_of_game_played'] * weights['percentage_of_game_played']
        )
        
        # Get recent games and calculate rolling sum
        recent_games = player_data.nlargest(window, 'year')
        recent_fantasy = fantasy_scores[recent_games.index]
        
        return recent_fantasy.sum()
    
    def calculate_rolling_disposals(self, player_data, window=6):
        """Calculate rolling disposal totals."""
        if len(player_data) == 0:
            return 0.0
            
        recent_games = player_data.nlargest(window, 'year')
        return recent_games['disposals'].sum()
    
    def calculate_inexperience(self, team_name, current_year):
        """Calculate team inexperience metric."""
        if 'lineups' not in self.historical_data:
            return 0.0
            
        # Get current lineup (assume most recent data)
        team_lineup = self.historical_data['lineups'][
            (self.historical_data['lineups']['team'] == team_name) &
            (self.historical_data['lineups']['year'] == current_year)
        ]
        
        if len(team_lineup) == 0:
            return 0.0
            
        # Calculate inexperience: 50 - games_played (capped at 50)
        inexperience = np.maximum(0, 50 - team_lineup['games_played'])
        return inexperience.sum()
    
    def calculate_team_match_stats(self, team_name, recent_cutoff):
        """Calculate team match statistics for last 6 games."""
        if 'matches' not in self.historical_data:
            return {'wins': 0, 'avg_margin': 0, 'shot_advantages': 0, 'shot_margin': 0}
            
        # Get team's recent matches
        matches_df = self.historical_data['matches']
        
        team_matches = matches_df[
            ((matches_df['team_1_team_name'] == team_name) |
             (matches_df['team_2_team_name'] == team_name)) &
            (matches_df['year'] >= recent_cutoff)
        ].copy()
        
        if len(team_matches) == 0:
            return {'wins': 0, 'avg_margin': 0, 'shot_advantages': 0, 'shot_margin': 0}
        
        # Get last 6 matches
        recent_matches = team_matches.nlargest(6, 'year')
        
        # Calculate statistics
        wins = 0
        margins = []
        shot_advantages = 0
        shot_margins = []
        
        for _, match in recent_matches.iterrows():
            # Determine if team won and calculate margin
            if match['team_1_team_name'] == team_name:
                team_score = match['team_1_final_goals'] * 6 + match['team_1_final_behinds']
                opp_score = match['team_2_final_goals'] * 6 + match['team_2_final_behinds']
                team_shots = match['team_1_final_goals'] + match['team_1_final_behinds']
                opp_shots = match['team_2_final_goals'] + match['team_2_final_behinds']
            else:
                team_score = match['team_2_final_goals'] * 6 + match['team_2_final_behinds']
                opp_score = match['team_1_final_goals'] * 6 + match['team_1_final_behinds']
                team_shots = match['team_2_final_goals'] + match['team_2_final_behinds']
                opp_shots = match['team_1_final_goals'] + match['team_1_final_behinds']
            
            # Win/loss
            if team_score > opp_score:
                wins += 1
                
            # Margin
            margin = team_score - opp_score
            margins.append(margin)
            
            # Shot advantage
            if team_shots > opp_shots:
                shot_advantages += 1
                
            # Shot margin
            shot_margin = team_shots - opp_shots
            shot_margins.append(shot_margin)
        
        return {
            'wins': wins,
            'avg_margin': np.mean(margins) if margins else 0,
            'shot_advantages': shot_advantages,
            'shot_margin': np.mean(shot_margins) if shot_margins else 0
        }
    
    def prepare_features_for_prediction(self, features):
        """Prepare features using the same pipeline as training - with RAW values for binning."""
        import pandas as pd
        
        if self.ohe is None:
            raise ValueError("OneHotEncoder not loaded. Cannot prepare features.")
        
        # Create DataFrame from features
        feature_df = pd.DataFrame([features])
        
        # Extract continuous and binary features
        x_cont = feature_df[FEATURE_CONTINUOUS].fillna(0)
        x_bin = feature_df[FEATURE_BINARY].fillna(0).astype(int)
        
        # *** CRITICAL FIX: Use RAW values for binning, not scaled values ***
        # Bin continuous features BEFORE scaling
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        
        # Apply binning to RAW continuous features
        x_cont_with_bins = x_cont.copy()
        for col in FEATURE_CONTINUOUS:
            x_cont_with_bins[f'{col}_binned'] = pd.cut(
                x_cont_with_bins[col], 
                bins=custom_bins, 
                labels=bin_labels
            )
        
        # One-hot encode binned features using fitted encoder from training
        binned_cols = [f'{col}_binned' for col in FEATURE_CONTINUOUS]
        
        # Use the fitted OneHotEncoder from training
        x_binned_encoded = self.ohe.transform(x_cont_with_bins[binned_cols])
        
        # Combine with binary features
        binary_features = x_bin.values
        combined_features = np.concatenate([x_binned_encoded, binary_features], axis=1)
        
        return combined_features
    
    def predict_match(self, home_team, away_team, venue, verbose=False):
        """Predict outcome for a specific match."""
        if verbose:
            print(f"\nPredicting: {home_team} vs {away_team} at {venue}")
            print("=" * 50)
        
        # Get actual team names from data
        if 'players' in self.historical_data:
            actual_teams = sorted(self.historical_data['players']['team'].unique())
        else:
            actual_teams = list(team_cities.keys())
        
        # Validate inputs
        if home_team not in actual_teams:
            print(f"Error: Unknown home team '{home_team}'")
            print(f"Available teams: {actual_teams}")
            return None
            
        if away_team not in actual_teams:
            print(f"Error: Unknown away team '{away_team}'")
            print(f"Available teams: {actual_teams}")
            return None
            
        if venue not in venue_cities:
            print(f"Error: Unknown venue '{venue}'")
            print(f"Available venues: {list(venue_cities.keys())}")
            return None
        
        # Calculate features
        features = self.calculate_team_features(home_team, away_team, venue, verbose=verbose)
        
        if features is None:
            print("Could not calculate features due to missing data")
            return None
        
        if verbose:
            print("\nCalculated Features:")
            for feature, value in features.items():
                print(f"  {feature}: {value:.2f}")
        
        # Make prediction if model is available
        if self.model is not None:
            try:
                # Prepare feature vector using same pipeline as training
                feature_vector = self.prepare_features_for_prediction(features)
                
                # Make prediction
                prediction = self.model.predict(feature_vector)[0]
                probabilities = self.model.predict_proba(feature_vector)[0]
                
                if hasattr(probabilities, '__len__') and len(probabilities) > 1:
                    home_win_prob = probabilities[1]
                else:
                    home_win_prob = probabilities
                away_win_prob = 1 - home_win_prob
                
                winner = home_team if prediction == 1 else away_team
                confidence = max(home_win_prob, away_win_prob)
                
                if verbose:
                    print(f"\nPrediction Results:")
                    print(f"  {home_team} Win Probability: {home_win_prob:.1%}")
                    print(f"  {away_team} Win Probability: {away_win_prob:.1%}")
                    print(f"  Predicted Winner: {winner} ({confidence:.1%} confidence)")
                
                return {
                    'home_team': home_team,
                    'away_team': away_team,
                    'venue': venue,
                    'home_win_prob': home_win_prob,
                    'away_win_prob': away_win_prob,
                    'predicted_winner': winner,
                    'confidence': confidence,
                    'features': features
                }
                
            except Exception as e:
                print(f"Error making prediction: {e}")
                return None
        else:
            print("Model not available. Install dependencies to get predictions.")
            return features

def main():
    """Main function with command line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict AFL match outcomes")
    parser.add_argument("home_team", help="Home team name")
    parser.add_argument("away_team", help="Away team name") 
    parser.add_argument("venue", help="Venue name")
    parser.add_argument("--list-teams", action="store_true", help="List available teams")
    parser.add_argument("--list-venues", action="store_true", help="List available venues")
    
    args = parser.parse_args()
    
    if args.list_teams:
        print("Available teams:")
        for team in sorted(team_cities.keys()):
            print(f"  {team}")
        return
        
    if args.list_venues:
        print("Available venues:")
        for venue in sorted(venue_cities.keys()):
            print(f"  {venue}")
        return
    
    try:
        predictor = CustomMatchPredictor()
        result = predictor.predict_match(args.home_team, args.away_team, args.venue)
        
        if result is None:
            sys.exit(1)
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()