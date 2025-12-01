"""Generate web dashboard data from AFL predictions and results."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import json
from typing import Dict, List, Optional, Any
from collections import defaultdict

from config import Settings
from src.utils.file_io import FileIO
from src.models.prediction_cache import PredictionCache


class WebDataGenerator:
    """Generate JSON data for web dashboard from predictions and match results."""

    def __init__(self):
        self.settings = Settings()
        self.model = None
        self.feature_names = None
        self.feature_descriptions = self._get_feature_descriptions()

    def _get_feature_descriptions(self) -> Dict[str, str]:
        """Map technical feature names to human-readable descriptions."""
        return {
            'net_advantage_count': 'Overall performance advantage',
            'net_fantasy_6': 'Fantasy scoring differential',
            'net_team_won': 'Recent win/loss differential',
            'net_team_margin': 'Average margin differential',
            'net_disposals_6': 'Disposals differential',
            'net_goals_6': 'Goals differential',
            'net_marks_6': 'Marks differential',
            'net_tackles_6': 'Tackles differential',
            'net_clearances_6': 'Clearances differential',
            'net_inside_50s_6': 'Inside 50s differential',
            'away_team_travel': 'Away team interstate travel',
            'net_contested_possessions_6': 'Contested possessions differential',
            'net_rebound_50s_6': 'Rebound 50s differential',
            'net_hit_outs_6': 'Hit outs differential',
            'net_contested_marks_6': 'Contested marks differential',
        }

    def load_data(self) -> tuple:
        """Load all required data sources."""
        print("Loading data sources...")

        # Load match metadata
        mdf_path = self.settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet'
        mdf = pd.read_parquet(mdf_path)
        print(f"✅ Loaded {len(mdf)} matches from metadata")

        # Load xdf to get features for all matches (needed for top_factors calculation)
        xdf_path = self.settings.PROCESSED_VERSION_DIR / 'xdf.parquet'
        xdf = pd.read_parquet(xdf_path)
        print(f"✅ Loaded features with {xdf.shape[1]} columns for {len(xdf)} matches")

        # Load cached predictions
        prediction_cache = PredictionCache(self.settings)
        all_predictions = prediction_cache.load_cached_predictions()
        print(f"✅ Loaded cached predictions for {len(all_predictions)} matches")

        # Load model for coefficient extraction (used in top_factors)
        model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
        self.model = FileIO.load_model(model_path, verbose=True)

        return mdf, xdf, all_predictions

    def calculate_score_string(self, goals: float, behinds: float) -> str:
        """
        Format AFL score as 'goals.behinds (total)'.

        Args:
            goals: Number of goals
            behinds: Number of behinds

        Returns:
            Formatted score string, e.g., '15.12 (102)'
        """
        if pd.isna(goals) or pd.isna(behinds):
            return None

        goals = int(goals)
        behinds = int(behinds)
        total = goals * 6 + behinds
        return f"{goals}.{behinds} ({total})"

    def get_winning_team(self, row: pd.Series) -> Optional[str]:
        """
        Determine winning team from match row.

        Args:
            row: Match row with score columns

        Returns:
            Winning team name or None if match incomplete
        """
        if pd.isna(row['team_1_final_goals']) or pd.isna(row['team_2_final_goals']):
            return None

        team_1_score = int(row['team_1_final_goals']) * 6 + int(row['team_1_final_behinds'])
        team_2_score = int(row['team_2_final_goals']) * 6 + int(row['team_2_final_behinds'])

        if team_1_score > team_2_score:
            return row['team_1_team_name']
        elif team_2_score > team_1_score:
            return row['team_2_team_name']
        else:
            return 'Draw'

    def get_margin(self, row: pd.Series) -> Optional[int]:
        """Calculate winning margin."""
        if pd.isna(row['team_1_final_goals']) or pd.isna(row['team_2_final_goals']):
            return None

        team_1_score = int(row['team_1_final_goals']) * 6 + int(row['team_1_final_behinds'])
        team_2_score = int(row['team_2_final_goals']) * 6 + int(row['team_2_final_behinds'])

        return abs(team_1_score - team_2_score)

    def get_confidence_level(self, probability: float, predicted_team: str, home_team: str) -> str:
        """
        Determine confidence level accounting for probability inversion.

        If predicted_team is away team, we invert the home_win_prob to get away_win_prob.

        Args:
            probability: Home team win probability from model
            predicted_team: Team predicted to win
            home_team: Home team name

        Returns:
            Confidence level: 'high', 'medium', or 'low'
        """
        # Adjust probability if away team is predicted winner
        if predicted_team != home_team:
            prob = 1 - probability
        else:
            prob = probability

        if prob >= 0.85:
            return 'high'
        elif prob >= 0.70:
            return 'medium'
        else:
            return 'low'

    def calculate_top_factors(
        self,
        mid: int,
        xdf: pd.DataFrame,
        home_team: str,
        away_team: str
    ) -> List[Dict[str, str]]:
        """
        Calculate top 3 contributing factors for a prediction.

        Uses model coefficients × feature values to determine importance.

        Args:
            mid: Match ID
            xdf: Features dataframe
            home_team: Home team name
            away_team: Away team name

        Returns:
            List of top 3 factors with name, value, and description
        """
        # Find match features
        match_features = xdf[xdf['mid'] == mid]

        if match_features.empty:
            return []

        # Get feature values (drop mid column)
        feature_row = match_features.drop('mid', axis=1).iloc[0]

        # Get model coefficients
        # The model is a pipeline: PolynomialFeatures -> LogisticModelL1
        logistic_model = self.model.named_steps['logisticmodell1']
        coefficients = logistic_model.coef_[1:]  # Skip intercept

        # Calculate contributions (coef × value)
        contributions = {}
        feature_names = feature_row.index.tolist()

        for i, (feat_name, feat_value) in enumerate(feature_row.items()):
            if i < len(coefficients):
                # Skip NaN values
                if pd.isna(feat_value):
                    continue

                contribution = abs(coefficients[i] * feat_value)
                contributions[feat_name] = {
                    'contribution': contribution,
                    'raw_value': feat_value,
                    'coefficient': coefficients[i]
                }

        # Sort by absolute contribution
        sorted_factors = sorted(
            contributions.items(),
            key=lambda x: x[1]['contribution'],
            reverse=True
        )[:3]

        # Format for display
        top_factors = []
        for feat_name, data in sorted_factors:
            # Get human-readable description
            description = self.feature_descriptions.get(feat_name, feat_name)

            # Determine direction
            raw_value = data['raw_value']
            coef = data['coefficient']

            # Positive coefficient × positive value = advantage for home team
            # Negative coefficient × negative value = advantage for home team
            if (coef > 0 and raw_value > 0) or (coef < 0 and raw_value < 0):
                direction = f"{home_team} advantage"
                value_str = f"+{abs(raw_value):.1f}"
            else:
                direction = f"{away_team} advantage"
                value_str = f"-{abs(raw_value):.1f}"

            top_factors.append({
                'name': description,
                'value': value_str,
                'description': f"{description} ({direction})"
            })

        return top_factors

    def generate_round_data(
        self,
        mdf: pd.DataFrame,
        all_predictions: pd.DataFrame,
        xdf: pd.DataFrame
    ) -> List[Dict[str, Any]]:
        """
        Generate round-level data with matches, predictions, and results.

        Args:
            mdf: Match metadata
            all_predictions: Predictions dataframe for all matches
            xdf: Features dataframe

        Returns:
            List of round dictionaries
        """
        print("\nGenerating round-level data...")

        # Group matches by round
        rounds_data = []

        for rid in sorted(mdf['rid'].unique()):
            round_matches = mdf[mdf['rid'] == rid].copy()

            # Get round info
            round_num = int(round_matches['round_num'].iloc[0])
            year = int(round_matches['year'].iloc[0])

            matches = []
            correct_count = 0
            total_count = 0

            for _, match in round_matches.iterrows():
                mid = int(match['mid'])
                home_team = match['team_1_team_name']
                away_team = match['team_2_team_name']
                venue = match['venue']

                # Get prediction for this match
                pred_row = all_predictions[all_predictions['mid'] == mid]

                if pred_row.empty:
                    # Skip matches without features (shouldn't happen)
                    continue

                pred_row = pred_row.iloc[0]
                home_win_prob = pred_row['y_prob']
                y_pred = pred_row['y_pred']  # 1 = home win, 0 = away win
                y_true = pred_row['y_true']  # -1 = no result yet, 0 = away win, 1 = home win

                # Determine predicted winner
                predicted_winner = home_team if y_pred == 1 else away_team

                # Calculate confidence level
                confidence = self.get_confidence_level(home_win_prob, predicted_winner, home_team)

                # Calculate top factors
                top_factors = self.calculate_top_factors(mid, xdf, home_team, away_team)

                # Get actual result
                winning_team = self.get_winning_team(match)

                match_data = {
                    'mid': mid,
                    'home_team': home_team,
                    'away_team': away_team,
                    'venue': venue,
                    'prediction': {
                        'home_win_prob': round(float(home_win_prob), 3),
                        'away_win_prob': round(float(1 - home_win_prob), 3),
                        'predicted_winner': predicted_winner,
                        'confidence': confidence,
                        'top_factors': top_factors
                    }
                }

                # Add result if match is complete
                if winning_team is not None:
                    home_score = self.calculate_score_string(
                        match['team_1_final_goals'],
                        match['team_1_final_behinds']
                    )
                    away_score = self.calculate_score_string(
                        match['team_2_final_goals'],
                        match['team_2_final_behinds']
                    )
                    margin = self.get_margin(match)

                    # Check if prediction was correct
                    correct = (predicted_winner == winning_team)

                    match_data['result'] = {
                        'home_score': home_score,
                        'away_score': away_score,
                        'winning_team': winning_team,
                        'margin': margin,
                        'correct': correct
                    }

                    total_count += 1
                    if correct:
                        correct_count += 1
                else:
                    match_data['result'] = None

                matches.append(match_data)

            if matches:
                # Calculate round summary
                round_summary = {
                    'total_matches': len(matches),
                    'correct_predictions': correct_count,
                    'accuracy': round(100 * correct_count / total_count, 1) if total_count > 0 else None
                }

                rounds_data.append({
                    'rid': int(rid),
                    'round_num': round_num,
                    'year': year,
                    'matches': matches,
                    'summary': round_summary
                })

        print(f"✅ Generated data for {len(rounds_data)} rounds")
        return rounds_data

    def calculate_overall_stats(self, rounds_data: List[Dict]) -> Dict[str, Any]:
        """
        Calculate overall statistics across all rounds.

        Args:
            rounds_data: List of round dictionaries

        Returns:
            Overall statistics dictionary
        """
        print("\nCalculating overall statistics...")

        total_predictions = 0
        correct_predictions = 0

        confidence_stats = {
            'high': {'correct': 0, 'total': 0},
            'medium': {'correct': 0, 'total': 0},
            'low': {'correct': 0, 'total': 0}
        }

        for round_data in rounds_data:
            for match in round_data['matches']:
                if match['result'] is not None:
                    total_predictions += 1

                    confidence = match['prediction']['confidence']
                    confidence_stats[confidence]['total'] += 1

                    if match['result']['correct']:
                        correct_predictions += 1
                        confidence_stats[confidence]['correct'] += 1

        # Calculate accuracy by confidence level
        by_confidence = {}
        for level in ['high', 'medium', 'low']:
            stats = confidence_stats[level]
            if stats['total'] > 0:
                accuracy = round(100 * stats['correct'] / stats['total'], 1)
            else:
                accuracy = None

            by_confidence[level] = {
                'accuracy': accuracy,
                'count': stats['total']
            }

        overall_accuracy = round(100 * correct_predictions / total_predictions, 1) if total_predictions > 0 else None

        overall_stats = {
            'total_rounds': len(rounds_data),
            'total_predictions': total_predictions,
            'overall_accuracy': overall_accuracy,
            'by_confidence': by_confidence
        }

        print(f"✅ Overall accuracy: {overall_accuracy}% across {total_predictions} predictions")

        return overall_stats

    def generate_web_data(self) -> Dict[str, Any]:
        """Generate complete web dashboard data."""
        print("\n=== Generating Web Dashboard Data ===\n")

        # Load data (now includes cached predictions)
        mdf, xdf, all_predictions = self.load_data()

        # Generate round data
        rounds_data = self.generate_round_data(mdf, all_predictions, xdf)

        # Calculate overall statistics
        overall_stats = self.calculate_overall_stats(rounds_data)

        # Combine into final structure
        web_data = {
            'rounds': rounds_data,
            'overall_stats': overall_stats
        }

        return web_data

    def save_web_data(self, web_data: Dict[str, Any], output_path: Path) -> None:
        """Save web data to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(web_data, f, indent=2)

        print(f"\n✅ Web data saved to: {output_path}")

        # Print file size
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"   File size: {size_mb:.2f} MB")

    def run(self):
        """Run the complete web data generation pipeline."""
        try:
            # Generate data
            web_data = self.generate_web_data()

            # Save to web/public directory
            output_path = Path(__file__).parent.parent / 'web' / 'public' / 'predictions_data.json'
            self.save_web_data(web_data, output_path)

            print("\n=== Web Data Generation Complete ===\n")
            print(f"Generated data for:")
            print(f"  - {web_data['overall_stats']['total_rounds']} rounds")
            print(f"  - {web_data['overall_stats']['total_predictions']} predictions")
            print(f"  - Overall accuracy: {web_data['overall_stats']['overall_accuracy']}%")
            print(f"\nNext step: Initialize React app and build dashboard components")

            return web_data

        except Exception as e:
            print(f"\n❌ Error generating web data: {e}")
            import traceback
            traceback.print_exc()
            return None


if __name__ == "__main__":
    generator = WebDataGenerator()
    generator.run()
