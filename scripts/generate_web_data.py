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

    def calc_predicted_accuracy(self, preds: pd.DataFrame) -> float:
        """
        Calculate predicted accuracy (average model confidence).

        Args:
            preds: Predictions dataframe with y_prob column

        Returns:
            Average confidence as percentage
        """
        if len(preds) == 0:
            return 0.0
        # Model confidence = higher of home or away win probability
        model_confidence = preds.apply(
            lambda row: max(row['y_prob'], 1 - row['y_prob']),
            axis=1
        )
        return model_confidence.mean() * 100

    def calculate_top30_metrics(self, predictions: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate top 30% confidence metrics.

        Args:
            predictions: Predictions dataframe

        Returns:
            Dictionary with actual and predicted accuracy for top 30%
        """
        if len(predictions) == 0:
            return {'actual': 0, 'predicted': 0}

        # Add confidence column and sort by it
        preds_with_conf = predictions.copy()
        preds_with_conf['confidence'] = preds_with_conf['y_prob'].apply(lambda p: max(p, 1-p))
        sorted_preds = preds_with_conf.sort_values('confidence', ascending=False)

        top_30_n = int(len(sorted_preds) * 0.3)
        if top_30_n == 0:
            return {'actual': 0, 'predicted': 0}

        top_30 = sorted_preds.head(top_30_n)

        # Actual accuracy
        correct = (top_30['y_pred'] == top_30['y_true']).sum()
        actual_acc = (correct / top_30_n * 100) if top_30_n > 0 else 0

        # Predicted accuracy (average confidence)
        predicted_acc = top_30['confidence'].mean() * 100

        return {
            'actual': round(actual_acc, 1),
            'predicted': round(predicted_acc, 1)
        }

    def calculate_confidence_buckets(self, predictions: pd.DataFrame) -> List[Dict]:
        """
        Calculate accuracy by confidence bucket.

        Args:
            predictions: Predictions dataframe

        Returns:
            List of bucket dictionaries with label, accuracy, total, correct
        """
        if len(predictions) == 0:
            return []

        # Add confidence column (higher of home or away probability)
        preds_with_conf = predictions.copy()
        preds_with_conf['confidence'] = preds_with_conf['y_prob'].apply(lambda p: max(p, 1-p))

        buckets = []
        bucket_ranges = [(0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
        bucket_labels = ['<60%', '60-70%', '70-80%', '80-90%', '90-100%']

        for (low, high), label in zip(bucket_ranges, bucket_labels):
            bucket_data = preds_with_conf[(preds_with_conf['confidence'] >= low) & (preds_with_conf['confidence'] < high)]
            if high == 1.0:  # Include 1.0 in the last bucket
                bucket_data = preds_with_conf[(preds_with_conf['confidence'] >= low) & (preds_with_conf['confidence'] <= high)]

            total = len(bucket_data)
            if total > 0:
                correct = (bucket_data['y_pred'] == bucket_data['y_true']).sum()
                accuracy = (correct / total * 100)
                buckets.append({
                    'label': label,
                    'accuracy': round(accuracy, 1),
                    'total': total,
                    'correct': int(correct)
                })
            else:
                buckets.append({
                    'label': label,
                    'accuracy': 0,
                    'total': 0,
                    'correct': 0
                })

        return buckets

    def calculate_overall_stats(self, all_predictions: pd.DataFrame, mdf: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate comprehensive statistics including train/test splits.

        Args:
            all_predictions: All predictions from cache
            mdf: Match metadata

        Returns:
            Complete statistics dictionary
        """
        print("\nCalculating comprehensive statistics...")

        # Split by train/test
        train_predictions = all_predictions[all_predictions['split'] == 'train']
        test_predictions = all_predictions[all_predictions['split'] == 'test']

        # Calculate overall accuracy
        overall_correct = (all_predictions['y_pred'] == all_predictions['y_true']).sum()
        overall_accuracy = (overall_correct / len(all_predictions)) * 100

        # Calculate train accuracy
        train_correct = (train_predictions['y_pred'] == train_predictions['y_true']).sum()
        train_accuracy = (train_correct / len(train_predictions)) * 100 if len(train_predictions) > 0 else 0

        # Calculate test accuracy
        test_correct = (test_predictions['y_pred'] == test_predictions['y_true']).sum()
        test_accuracy = (test_correct / len(test_predictions)) * 100 if len(test_predictions) > 0 else 0

        # Calculate predicted accuracy (model confidence)
        overall_pred_acc = self.calc_predicted_accuracy(all_predictions)
        train_pred_acc = self.calc_predicted_accuracy(train_predictions)
        test_pred_acc = self.calc_predicted_accuracy(test_predictions)

        # Calculate accuracy trends by year
        predictions_with_meta = all_predictions.merge(
            mdf[['mid', 'year', 'round_num']],
            on='mid',
            how='left'
        )

        by_year = []
        for year in sorted(predictions_with_meta['year'].dropna().unique()):
            year_data = predictions_with_meta[predictions_with_meta['year'] == year]
            total = len(year_data)
            correct = (year_data['y_pred'] == year_data['y_true']).sum()
            accuracy = (correct / total * 100) if total > 0 else 0

            by_year.append({
                'label': str(int(year)),
                'total': int(total),
                'correct': int(correct),
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1)
            })

        # Calculate accuracy trends by round number
        by_round = []
        for round_num in sorted(predictions_with_meta['round_num'].dropna().unique()):
            round_data = predictions_with_meta[predictions_with_meta['round_num'] == round_num]
            total = len(round_data)
            correct = (round_data['y_pred'] == round_data['y_true']).sum()
            accuracy = (correct / total * 100) if total > 0 else 0

            by_round.append({
                'label': str(int(round_num)),
                'total': int(total),
                'correct': int(correct),
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1)
            })

        overall_stats = {
            'total_rounds': len(mdf['rid'].unique()),
            'total_matches': len(mdf),
            'overall': {
                'total': len(all_predictions),
                'correct': int(overall_correct),
                'accuracy': round(overall_accuracy, 1),
                'predicted_accuracy': round(overall_pred_acc, 1),
                'top_30_metrics': self.calculate_top30_metrics(all_predictions),
                'confidence_buckets': self.calculate_confidence_buckets(all_predictions)
            },
            'train': {
                'total': len(train_predictions),
                'correct': int(train_correct),
                'accuracy': round(train_accuracy, 1),
                'predicted_accuracy': round(train_pred_acc, 1),
                'top_30_metrics': self.calculate_top30_metrics(train_predictions),
                'confidence_buckets': self.calculate_confidence_buckets(train_predictions)
            },
            'test': {
                'total': len(test_predictions),
                'correct': int(test_correct),
                'accuracy': round(test_accuracy, 1),
                'predicted_accuracy': round(test_pred_acc, 1),
                'top_30_metrics': self.calculate_top30_metrics(test_predictions),
                'confidence_buckets': self.calculate_confidence_buckets(test_predictions)
            },
            'accuracy_trends': {
                'by_year': by_year,
                'by_round': by_round
            }
        }

        print(f"✅ Overall: {overall_stats['overall']['accuracy']}% accuracy ({overall_stats['overall']['correct']}/{overall_stats['overall']['total']} matches)")
        print(f"   Predicted accuracy: {overall_stats['overall']['predicted_accuracy']}%")
        print(f"   Train: {overall_stats['train']['accuracy']}% ({overall_stats['train']['total']} matches)")
        print(f"   Test:  {overall_stats['test']['accuracy']}% ({overall_stats['test']['total']} matches)")

        return overall_stats

    def generate_next_round_data(self) -> Dict[str, Any]:
        """Generate predictions for next round from data/raw/next_round.py"""
        print("\n=== Generating Next Round Predictions ===\n")

        try:
            # Import next_round fixture data
            import importlib.util
            next_round_path = self.settings.DATA_DIR / 'raw' / 'next_round.py'
            spec = importlib.util.spec_from_file_location("next_round", next_round_path)
            fixtures_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fixtures_module)
            fixture_data = fixtures_module.next_round

            # Convert fixtures to match tuples
            matches = []
            for match in fixture_data['matches']:
                matches.append((match['home_team'], match['away_team'], match['venue']))

            print(f"Loaded {len(matches)} matches for {fixture_data['round_name']} {fixture_data['year']}")

            # Initialize prediction pipeline
            from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
            pipeline = SimplePredictionPipeline()

            # Get latest round from historical data
            import pandas as pd
            pldf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
            max_available_round = int(pldf['rid'].max())
            target_round = 9000 + fixture_data['round_num']

            print(f"Generating predictions using data through round {max_available_round}")

            # Generate predictions
            result = pipeline.predict_matches(
                matches=matches,
                target_round=target_round,
                save_report=False
            )

            predictions = result['predictions']

            # Format matches in same structure as historical rounds
            matches_data = []
            for i, match_fixture in enumerate(fixture_data['matches']):
                pred = predictions.iloc[i]

                home_team = match_fixture['home_team']
                away_team = match_fixture['away_team']
                venue = match_fixture['venue']

                # Get probabilities and predicted winner from predictions dataframe
                home_win_prob = pred['home_win_prob']
                away_win_prob = pred['away_win_prob']
                confidence = pred['confidence']
                predicted_winner = pred['predicted_winner']

                # Determine confidence level
                if confidence >= 0.7:
                    confidence_level = "high"
                elif confidence >= 0.6:
                    confidence_level = "medium"
                else:
                    confidence_level = "low"

                # Format like historical match data (with nested prediction and result objects)
                matches_data.append({
                    'mid': f"next_{i}",
                    'home_team': home_team,
                    'away_team': away_team,
                    'venue': venue,
                    'prediction': {
                        'home_win_prob': home_win_prob,
                        'away_win_prob': away_win_prob,
                        'predicted_winner': predicted_winner,
                        'confidence': confidence_level,
                        'top_factors': []  # No factors for future predictions
                    },
                    'result': None  # No result yet since game hasn't been played
                })

            # Calculate summary statistics (confidence is now in prediction object as numeric value)
            avg_confidence = sum(m['prediction']['home_win_prob'] if m['prediction']['predicted_winner'] == m['home_team']
                               else m['prediction']['away_win_prob'] for m in matches_data) / len(matches_data) * 100

            # Count predictions by team (for summary)
            home_wins = sum(1 for m in matches_data if m['prediction']['predicted_winner'] == m['home_team'])
            away_wins = len(matches_data) - home_wins

            next_round_data = {
                'round_num': fixture_data['round_num'],
                'round_name': fixture_data['round_name'],
                'year': fixture_data['year'],
                'matches': matches_data,
                'summary': {
                    'total': len(matches_data),
                    'home_wins': home_wins,
                    'away_wins': away_wins,
                    'avg_confidence': round(avg_confidence, 1),
                    'accuracy': None,  # Can't calculate yet
                    'correct': None
                }
            }

            print(f"✅ Generated {len(matches_data)} predictions")
            print(f"   Average confidence: {avg_confidence:.1f}%")
            print(f"   Predicted home wins: {home_wins}, away wins: {away_wins}")

            return next_round_data

        except Exception as e:
            print(f"⚠️  Could not generate next round predictions: {e}")
            import traceback
            traceback.print_exc()
            return None

    def generate_web_data(self) -> Dict[str, Any]:
        """Generate complete web dashboard data."""
        print("\n=== Generating Web Dashboard Data ===\n")

        # Load data (now includes cached predictions)
        mdf, xdf, all_predictions = self.load_data()

        # Generate round data
        rounds_data = self.generate_round_data(mdf, all_predictions, xdf)

        # Calculate comprehensive statistics (including train/test splits, confidence buckets, trends)
        overall_stats = self.calculate_overall_stats(all_predictions, mdf)

        # Combine into final structure
        web_data = {
            'rounds': rounds_data,
            'stats': overall_stats  # Changed from 'overall_stats' to 'stats' to match API structure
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
            print(f"  - {web_data['stats']['total_rounds']} rounds")
            print(f"  - {web_data['stats']['total_matches']} total matches")
            print(f"  - Overall: {web_data['stats']['overall']['total']} predictions")
            print(f"  - Train/Test split: {web_data['stats']['train']['total']}/{web_data['stats']['test']['total']}")
            print(f"\nAccuracy metrics:")
            print(f"  - Overall: {web_data['stats']['overall']['accuracy']}% (predicted: {web_data['stats']['overall']['predicted_accuracy']}%)")
            print(f"  - Train:   {web_data['stats']['train']['accuracy']}%")
            print(f"  - Test:    {web_data['stats']['test']['accuracy']}%")

            # Generate next round predictions
            next_round_data = self.generate_next_round_data()
            if next_round_data:
                next_round_path = Path(__file__).parent.parent / 'web' / 'public' / 'next_round.json'
                self.save_web_data(next_round_data, next_round_path)
                print(f"\n✅ Next round predictions saved to: {next_round_path.name}")

            print(f"\n=== Complete ===")
            print(f"\nWebsite is now fully static - no Flask server needed!")
            print(f"Deploy to GitHub Pages, Netlify, or Vercel for free hosting.")

            return web_data

        except Exception as e:
            print(f"\n❌ Error generating web data: {e}")
            import traceback
            traceback.print_exc()
            return None


if __name__ == "__main__":
    generator = WebDataGenerator()
    generator.run()
