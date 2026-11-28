"""Generate web dashboard data from AFL predictions and results."""

import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import json
import joblib
from typing import Dict, List, Optional, Any
from collections import defaultdict

from config import Settings
from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year, resolve_public_data_path
from src.utils.file_io import FileIO
from src.models.prediction_cache import PredictionCache
from src.utils.feature_preparation import prepare_features_for_prediction


class WebDataGenerator:
    """Generate JSON data for web dashboard from predictions and match results."""

    def __init__(self):
        self.settings = Settings()
        self.model = None
        self.imputer = None
        self.scaler = None
        self.feature_bins = None
        self._data_cache = None
        self._phase_generator = None
        self.quiet = os.environ.get('AFL_QUIET', '').lower() in {'1', 'true', 'yes', 'on'}
        self.feature_descriptions = self._get_feature_descriptions()

    def log(self, message: str) -> None:
        """Print only when not running in quiet mode."""
        if not self.quiet:
            print(message)

    def log_stage(self, current: int, total: int, label: str) -> None:
        """Emit a compact one-line round stage summary."""
        print(f"  {current}/{total} {label}")

    def _get_phase_generator(self):
        """Reuse the expensive Phase NN instance within a single run."""
        if self._phase_generator is None:
            from scripts.generate_phase_web_data import PhaseWebDataGenerator
            self._phase_generator = PhaseWebDataGenerator()
        return self._phase_generator

    def _get_feature_descriptions(self) -> Dict[str, str]:
        """Map technical feature names to human-readable stat labels."""
        return {
            # Net differentials
            'net_advantage_count': 'overall form',
            'net_fantasy6': 'fantasy scoring',
            'net_disposal6': 'disposals',
            'net_inexperience': 'experience',
            'net_team_won': 'recent wins',
            'net_team_margin': 'average margin',
            'net_team_more_shots': 'scoring shots',
            'net_team_shot_margin': 'shot margin',
            'net_mg6': 'metres gained',
            'net_si6': 'score involvements',
            'net_to6': 'ball use',
            'net_ed6': 'disposal efficiency',
            # Individual home/away
            'fantasy6_home': 'fantasy scoring',
            'fantasy6_away': 'fantasy scoring',
            'disposal6_home': 'disposals',
            'disposal6_away': 'disposals',
            'inexperience_home': 'experience',
            'inexperience_away': 'experience',
            'team_won_home': 'recent wins',
            'team_won_away': 'recent wins',
            'team_margin_home': 'average margin',
            'team_margin_away': 'average margin',
            'team_more_shots_home': 'scoring shots',
            'team_more_shots_away': 'scoring shots',
            'team_shot_margin_home': 'shot margin',
            'team_shot_margin_away': 'shot margin',
            'mg6_home': 'metres gained',
            'mg6_away': 'metres gained',
            'si6_home': 'score involvements',
            'si6_away': 'score involvements',
            'to6_home': 'ball use',
            'to6_away': 'ball use',
            'ed6_home': 'disposal efficiency',
            'ed6_away': 'disposal efficiency',
            'away_team_travel': 'travel disadvantage',
            # Z-scores
            'z_home_fantasy6': 'fantasy scoring',
            'z_away_fantasy6': 'fantasy scoring',
            'z_home_disposal6': 'disposals',
            'z_away_disposal6': 'disposals',
            'z_home_inexperience': 'experience',
            'z_away_inexperience': 'experience',
            'z_home_team_won': 'recent wins',
            'z_away_team_won': 'recent wins',
            'z_home_team_margin': 'average margin',
            'z_away_team_margin': 'average margin',
            'z_home_team_more_shots': 'scoring shots',
            'z_away_team_more_shots': 'scoring shots',
            'z_home_team_shot_margin': 'shot margin',
            'z_away_team_shot_margin': 'shot margin',
            'z_home_mg6': 'metres gained',
            'z_away_mg6': 'metres gained',
            'z_home_si6': 'score involvements',
            'z_away_si6': 'score involvements',
            'z_home_to6': 'ball use',
            'z_away_to6': 'ball use',
            'z_home_ed6': 'disposal efficiency',
            'z_away_ed6': 'disposal efficiency',
        }

    def load_data(self) -> tuple:
        """Load all required data sources and reuse them within one run."""
        if self._data_cache is not None:
            return self._data_cache

        self.log("Loading data sources...")

        # Load match metadata
        mdf_path = self.settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet'
        mdf = pd.read_parquet(mdf_path)
        self.log(f"✅ Loaded {len(mdf)} matches from metadata")

        # Load xdf to get features for all matches (needed for top_factors calculation)
        xdf_path = self.settings.PROCESSED_VERSION_DIR / 'xdf.parquet'
        xdf = pd.read_parquet(xdf_path)
        self.log(f"✅ Loaded features with {xdf.shape[1]} columns for {len(xdf)} matches")

        # Load Phase NN predictions once per process; do not recreate the model for every round.
        phase_gen = self._get_phase_generator()
        all_predictions = phase_gen.generate_predictions_df()
        self.log(f"✅ Generated Phase NN predictions for {len(all_predictions)} matches")

        # Load model and preprocessing artifacts for top_factors calculation
        if self.model is None:
            model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
            self.model = FileIO.load_model(model_path, verbose=True)
        if self.imputer is None:
            self.imputer = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'imputer.pkl')
        if self.scaler is None and (self.settings.PROCESSED_VERSION_DIR / 'scaler.pkl').exists():
            self.scaler = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'scaler.pkl')
        if self.feature_bins is None:
            self.feature_bins = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'feature_bins.pkl')

        self._data_cache = (mdf, xdf, all_predictions)
        return self._data_cache

    def get_player_data_cutoff(self, pldf: pd.DataFrame) -> Dict[str, Any]:
        """Return the latest player snapshot that was actually used for prediction."""
        if pldf is None or pldf.empty:
            return {'rid': None, 'year': None, 'round': None, 'label': 'not available'}

        valid_pldf = pldf.dropna(subset=['year', 'round']).copy()
        if valid_pldf.empty:
            return {'rid': None, 'year': None, 'round': None, 'label': 'not available'}

        latest = valid_pldf.sort_values(['year', 'rid'], kind='mergesort').tail(1).iloc[0]
        year = int(latest.get('year'))

        raw_round = latest.get('round')
        if raw_round is None or pd.isna(raw_round) or raw_round is pd.NA:
            raw_round = latest.get('round_num')
        if raw_round is None or pd.isna(raw_round) or raw_round is pd.NA:
            raw_round = latest.get('rid')
        if raw_round is None or pd.isna(raw_round) or raw_round is pd.NA:
            round_num = 0
        else:
            round_num = int(float(raw_round))

        raw_rid = latest.get('rid')
        rid = 0 if raw_rid is None or pd.isna(raw_rid) or raw_rid is pd.NA else int(float(raw_rid))

        return {
            'rid': rid,
            'year': year,
            'round': round_num,
            'label': f"Round {round_num} in {year}"
        }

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

    def _get_prepared_feature_row(self, raw_row: pd.Series) -> Optional[pd.Series]:
        """
        Run a raw feature row through the same preprocessing pipeline used during training.
        Returns a Series with model-input feature names and their prepared values.
        """
        if self.imputer is None or self.feature_bins is None:
            return None
        try:
            df = raw_row.to_frame().T
            X = prepare_features_for_prediction(
                x=df,
                scaler=self.scaler,
                feature_bins=self.feature_bins,
                imputer=self.imputer,
                settings=self.settings
            )
            return X.iloc[0]
        except Exception:
            return None

    def calculate_top_factors(
        self,
        mid: int,
        xdf: pd.DataFrame,
        home_team: str,
        away_team: str,
        feature_row=None
    ) -> List[Dict[str, str]]:
        """
        Calculate top 3 contributing factors for a prediction.

        Runs the raw feature row through the training preprocessing pipeline so
        the coefficient × value products are correctly aligned.
        """
        if self.model is None:
            return []

        if feature_row is None:
            # Historical match: look up raw features from xdf
            match_features = xdf[xdf['mid'] == mid]
            if match_features.empty:
                return []
            drop_cols = [c for c in ['rid', 'mid'] if c in match_features.columns]
            raw_row = match_features.drop(columns=drop_cols).iloc[0]
        else:
            raw_row = feature_row

        # Transform raw values through the same pipeline used at training time
        prepared = self._get_prepared_feature_row(raw_row)
        if prepared is None:
            return []

        logistic_model = self.model.named_steps['logisticmodell1']
        intercept = logistic_model.coef_[0]
        coefficients = logistic_model.coef_[1:]  # Skip intercept

        # Build contributions using correctly aligned feature names + values
        seen_stats = {}  # deduplicate by stat label, keep highest contribution
        for i, (feat_name, feat_value) in enumerate(prepared.items()):
            if i >= len(coefficients):
                break
            if pd.isna(feat_value):
                continue

            contribution = abs(coefficients[i] * feat_value)
            coef = coefficients[i]
            is_away_feature = feat_name.endswith('_away') or feat_name.startswith('z_away_')

            contribution_sign = coef * feat_value
            favours_home = (contribution_sign < 0) if is_away_feature else (contribution_sign > 0)
            advantaged_team = home_team if favours_home else away_team

            if feat_name == 'away_team_travel':
                stat_label = 'travel disadvantage'
            else:
                stat_label = self.feature_descriptions.get(feat_name, feat_name)

            key = stat_label
            if key not in seen_stats or contribution > seen_stats[key]['contribution']:
                seen_stats[key] = {
                    'contribution': contribution,
                    'advantaged_team': advantaged_team,
                    'stat_label': stat_label,
                    'feat_name': feat_name,
                }

        sorted_factors = sorted(seen_stats.values(), key=lambda x: x['contribution'], reverse=True)

        # Include home ground advantage when it outweighs the sum of the top 5 factors —
        # i.e. when teams are evenly matched and home ground is the dominant story
        intercept_contribution = abs(intercept)
        top5_sum = sum(d['contribution'] for d in sorted_factors[:5])
        if intercept_contribution > top5_sum:
            sorted_factors.insert(0, {
                'contribution': intercept_contribution,
                'advantaged_team': home_team,
                'stat_label': 'home ground advantage',
                'feat_name': 'intercept',
            })

        top_factors = []
        for data in sorted_factors[:3]:
            if data['feat_name'] == 'away_team_travel':
                description = f"{away_team} travel disadvantage"
            elif data['feat_name'] == 'intercept':
                description = f"{home_team} home ground advantage"
            else:
                description = f"{data['advantaged_team']} stronger {data['stat_label']}"
            top_factors.append({'name': description, 'description': description})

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

        for rid in sorted(mdf['rid'].dropna().unique()):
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

        # Use test-set only for trends — training matches inflate early-year accuracy
        test_only = predictions_with_meta[predictions_with_meta['split'] == 'test']

        def top30_for_group(group_data):
            """Return top_30_total, top_30_correct, top_30_accuracy for a predictions slice."""
            if len(group_data) == 0:
                return 0, 0, 0.0
            conf = group_data['y_prob'].apply(lambda p: max(p, 1 - p))
            n = max(1, int(len(group_data) * 0.3))
            top = group_data.loc[conf.nlargest(n).index]
            t30_total = len(top)
            t30_correct = int((top['y_pred'] == top['y_true']).sum())
            t30_acc = round(t30_correct / t30_total * 100, 1) if t30_total > 0 else 0.0
            return t30_total, t30_correct, t30_acc

        by_year = []
        for year in sorted(test_only['year'].dropna().unique()):
            if int(year) >= 2026:
                continue
            year_data = test_only[test_only['year'] == year]
            total = len(year_data)
            correct = int((year_data['y_pred'] == year_data['y_true']).sum())
            accuracy = (correct / total * 100) if total > 0 else 0
            t30_total, t30_correct, t30_acc = top30_for_group(year_data)

            by_year.append({
                'label': str(int(year)),
                'total': int(total),
                'correct': correct,
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1),
                'top_30_total': t30_total,
                'top_30_correct': t30_correct,
                'top_30_accuracy': t30_acc
            })

        # Calculate accuracy trends by round number (test-set only)
        by_round = []
        for round_num in sorted(test_only['round_num'].dropna().unique()):
            round_data = test_only[test_only['round_num'] == round_num]
            total = len(round_data)
            correct = int((round_data['y_pred'] == round_data['y_true']).sum())
            accuracy = (correct / total * 100) if total > 0 else 0
            t30_total, t30_correct, t30_acc = top30_for_group(round_data)

            by_round.append({
                'label': str(int(round_num)),
                'total': int(total),
                'correct': correct,
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1),
                'top_30_total': t30_total,
                'top_30_correct': t30_correct,
                'top_30_accuracy': t30_acc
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

    def print_validation_summary(self, status_by_file: Optional[Dict[str, bool]] = None) -> None:
        """Print a short validation summary using the actual output files on disk."""
        current_year = resolve_fixture_year()
        season_path = resolve_public_data_path('season', current_year)
        rankings_path = resolve_public_data_path('rankings', current_year)
        phase_path = resolve_public_data_path('phase_season', current_year)

        default_status = {
            'season_2027.json': season_path.exists(),
            'rankings_2027.json': rankings_path.exists(),
            'phase_season_2027.json': phase_path.exists(),
        }
        if status_by_file:
            default_status.update(status_by_file)

        print("Validation summary:")
        for label, populated in default_status.items():
            if label == 'rankings_2027.json':
                state = 'refreshed' if populated else 'not refreshed yet'
            else:
                state = 'populated' if populated else 'not populated'
            print(f"  {label}: {state}")

    def generate_next_round_data(self, round_name: str, write_next_round_file: bool = True) -> Dict[str, Any]:
        """Generate predictions for a round from the active fixture source.

        Args:
            round_name: RoundName to predict, e.g. "Opening Round" or "Round 1"
            write_next_round_file: Whether to overwrite the single next_round.json file.
                Set to False when building the whole season so the next-round tab stays on
                the true upcoming round, not the last round processed in a multi-round sweep.
        """
        self.log(f"\n=== Generating Predictions: {round_name} ===\n")
        print(f"[2027] {round_name}")

        try:
            import pandas as pd
            from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline

            # Load round from the active fixture source.
            fixture_path = resolve_fixture_path()
            with open(fixture_path) as f:
                all_matches = json.load(f)

            round_matches = [m for m in all_matches if m['RoundName'] == round_name]
            if not round_matches:
                available = sorted({m['RoundName'] for m in all_matches})
                raise ValueError(
                    f"Round '{round_name}' not found. Available: {', '.join(available)}"
                )

            rid = round_matches[0]['rid']
            matches = [(m['HomeTeam'], m['AwayTeam'], m['Location']) for m in round_matches]

            self.log_stage(1, 5, "Load model + processed data")
            self.log(f"Loaded {len(matches)} matches for {round_name} (rid={rid})")

            # Load model and preprocessing artifacts for top_factors calculation
            if self.model is None:
                model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
                self.model = FileIO.load_model(model_path, verbose=False)
                self.imputer = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'imputer.pkl')
                scaler_path = self.settings.PROCESSED_VERSION_DIR / 'scaler.pkl'
                self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None
                self.feature_bins = joblib.load(self.settings.PROCESSED_VERSION_DIR / 'feature_bins.pkl')

            # Initialize prediction pipeline
            pipeline = SimplePredictionPipeline()

            pldf = pd.read_parquet(self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
            max_available_round = int(pldf['rid'].max())
            player_cutoff = self.get_player_data_cutoff(pldf)

            # Use real rid from fixture — already beyond historical data
            target_round = rid

            self.log_stage(2, 5, "Build prediction features")
            print(f"Using player data up to: {player_cutoff['label']}")
            if not self.quiet:
                self.log(f"Generating predictions for {round_name} using data through round {max_available_round}")

            # Generate predictions
            self.log_stage(3, 5, f"Predict {len(matches)} matches")
            result = pipeline.predict_matches(
                matches=matches,
                target_round=target_round,
                save_report=False,
                round_name=round_name
            )

            predictions = result['predictions']
            features_df = result.get('features')

            # Format matches in same structure as historical rounds
            matches_data = []
            for i, match_fixture in enumerate(round_matches):
                pred = predictions.iloc[i]

                home_win_prob = float(pred['home_win_prob'])
                away_win_prob = float(pred['away_win_prob'])
                confidence = float(pred['confidence'])
                predicted_winner = pred['predicted_winner']

                if confidence >= 0.7:
                    confidence_level = "high"
                elif confidence >= 0.6:
                    confidence_level = "medium"
                else:
                    confidence_level = "low"

                # Calculate top factors using the engineered features for this match
                feature_row = None
                if features_df is not None and i < len(features_df):
                    drop_cols = [c for c in ['rid', 'mid', 'home_team', 'away_team', 'venue'] if c in features_df.columns]
                    feature_row = features_df.drop(columns=drop_cols).iloc[i]
                top_factors = self.calculate_top_factors(
                    mid=match_fixture['mid'],
                    xdf=None,
                    home_team=match_fixture['HomeTeam'],
                    away_team=match_fixture['AwayTeam'],
                    feature_row=feature_row
                )

                matches_data.append({
                    'mid': match_fixture['mid'],
                    'home_team': match_fixture['HomeTeam'],
                    'away_team': match_fixture['AwayTeam'],
                    'venue': match_fixture['Location'],
                    'prediction': {
                        'home_win_prob': home_win_prob,
                        'away_win_prob': away_win_prob,
                        'predicted_winner': predicted_winner,
                        'confidence': confidence_level,
                        'top_factors': top_factors
                    },
                    'result': None
                })

            avg_confidence = sum(
                m['prediction']['home_win_prob'] if m['prediction']['predicted_winner'] == m['home_team']
                else m['prediction']['away_win_prob']
                for m in matches_data
            ) / len(matches_data) * 100

            home_wins = sum(1 for m in matches_data if m['prediction']['predicted_winner'] == m['home_team'])
            away_wins = len(matches_data) - home_wins

            next_round_data = {
                'rid': rid,
                'round_name': round_name,
                'year': resolve_fixture_year(),
                'matches': matches_data,
                'summary': {
                    'total': len(matches_data),
                    'home_wins': home_wins,
                    'away_wins': away_wins,
                    'avg_confidence': round(avg_confidence, 1),
                    'accuracy': None,
                    'correct': None,
                    'player_data_cutoff': player_cutoff,
                }
            }

            summary = (
                f"{round_name}: {len(matches_data)} matches | "
                f"cutoff {player_cutoff['label']} | "
                f"confidence {avg_confidence:.1f}% | "
                f"forecast {home_wins}-{away_wins}"
            )
            if not self.quiet:
                self.log(summary)
            self.log_stage(4, 5, f"Append round to season_{resolve_fixture_year()}.json")
            self.log_stage(5, 5, "Refresh web dashboard data")
            self.append_to_season_file(next_round_data)
            if write_next_round_file:
                next_round_path = Path(__file__).parent.parent / 'web' / 'public' / 'next_round.json'
                self.save_web_data(next_round_data, next_round_path)
                print(f"\n✅ Next round predictions saved to: {next_round_path.name}")
            self.print_validation_summary()
            print(f"Done: {len(matches_data)} matches predicted, 1 round appended")

            return next_round_data

        except Exception as e:
            print(f"⚠️  Could not generate next round predictions: {e}")
            import traceback
            traceback.print_exc()
            return None

    def append_to_season_file(self, round_data: Dict[str, Any]) -> None:
        """Append a predicted round to the current season file. Skips if round already exists (frozen)."""
        from datetime import datetime, timezone

        season_year = round_data.get('year') or resolve_fixture_year()
        season_path = resolve_public_data_path('season', season_year)
        round_name = round_data['round_name']

        # Load existing or start fresh. If the file belongs to a different season,
        # discard it so the active year cannot be blocked by stale historical data.
        if season_path.exists():
            with open(season_path) as f:
                season = json.load(f)
            if season.get('season') != season_year:
                print(f"ℹ️  Resetting stale {season_path.name} from season {season.get('season')} to {season_year}")
                season = {'season': season_year, 'generated_at': None, 'season_summary': {}, 'rounds': []}
        else:
            season = {'season': season_year, 'generated_at': None, 'season_summary': {}, 'rounds': []}

        # Replace any existing entry for the same round so the season file never
        # keeps stale predictions when a round is regenerated for the same year.
        existing_index = None
        for idx, current_round in enumerate(season['rounds']):
            if current_round.get('round_name') == round_name:
                existing_index = idx
                break

        # Build normalised round entry
        matches = round_data['matches']
        season_round = {
            'rid': round_data['rid'],
            'round_name': round_name,
            'year': round_data['year'],
            'predicted_at': datetime.now(timezone.utc).isoformat(),
            'matches': matches,
            'summary': {
                'total_matches': len(matches),
                'correct': None,
                'accuracy': None,
            }
        }
        if existing_index is not None:
            season['rounds'][existing_index] = season_round
            print(f"ℹ️  Replaced {round_name} in {season_path.name} with the latest predictions")
        else:
            season['rounds'].append(season_round)

        # Recalculate season_summary
        rounds_with_results = [r for r in season['rounds'] if any(m['result'] is not None for m in r['matches'])]
        total_with_results = sum(
            sum(1 for m in r['matches'] if m['result'] is not None) for r in rounds_with_results
        )
        correct = sum(
            sum(1 for m in r['matches'] if m['result'] is not None and m['result'].get('correct')) for r in rounds_with_results
        )
        high_conf = [m for r in rounds_with_results for m in r['matches'] if m['result'] is not None and m['prediction']['confidence'] == 'high']
        high_conf_correct = sum(1 for m in high_conf if m['result'].get('correct'))

        season['season_summary'] = {
            'rounds_completed': len(rounds_with_results),
            'rounds_predicted': len(season['rounds']),
            'total_matches_with_results': total_with_results,
            'correct_predictions': correct,
            'accuracy': round(100 * correct / total_with_results, 1) if total_with_results > 0 else None,
            'high_confidence_accuracy': round(100 * high_conf_correct / len(high_conf), 1) if high_conf else None,
        }
        season['generated_at'] = datetime.now(timezone.utc).isoformat()

        tmp_path = season_path.with_suffix('.tmp')
        with open(tmp_path, 'w') as f:
            json.dump(season, f, indent=2)
        tmp_path.replace(season_path)
        print(f"✅ Appended {round_name} to {season_path.name} ({len(season['rounds'])} rounds total)")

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

        class _NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                import numpy as np
                if isinstance(obj, (np.floating, np.integer)):
                    return obj.item()
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        with open(output_path, 'w') as f:
            json.dump(web_data, f, indent=2, cls=_NumpyEncoder)

        self.log(f"\n✅ Web data saved to: {output_path}")

        # Print file size
        size_mb = output_path.stat().st_size / (1024 * 1024)
        self.log(f"   File size: {size_mb:.2f} MB")

    def run(self, next_round_name: str = None):
        """Run the complete web data generation pipeline.

        Args:
            next_round_name: RoundName from the active fixture source to generate
                             next-round predictions for, e.g. "Opening Round" or "Round 1".
                             If None, next_round.json is not generated.
        """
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

            # Generate next round predictions if a round name was supplied
            if next_round_name:
                next_round_data = self.generate_next_round_data(next_round_name)
                if next_round_data:
                    next_round_path = Path(__file__).parent.parent / 'web' / 'public' / 'next_round.json'
                    # Before overwriting, freeze any existing prediction for a different round
                    if next_round_path.exists():
                        try:
                            with open(next_round_path) as _f:
                                _existing = json.load(_f)
                            if _existing.get('round_name') != next_round_name:
                                self.append_to_season_file(_existing)
                        except Exception:
                            pass
                    self.save_web_data(next_round_data, next_round_path)
                    print(f"\n✅ Next round predictions saved to: {next_round_path.name}")
                    self.append_to_season_file(next_round_data)
            else:
                print("\nℹ️  No --round specified; skipping next_round.json generation.")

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
    import argparse
    parser = argparse.ArgumentParser(description="Generate web dashboard data")
    parser.add_argument('--round', default=None,
                        help='RoundName to generate next-round predictions for, '
                             'e.g. "Opening Round" or "Round 1"')
    parser.add_argument('--quiet', action='store_true', help='Hide detailed feature-engineering output and show only the compact round summary.')
    args = parser.parse_args()

    if args.quiet:
        os.environ['AFL_QUIET'] = '1'

    generator = WebDataGenerator()
    generator.quiet = args.quiet or generator.quiet
    generator.run(next_round_name=args.round)
