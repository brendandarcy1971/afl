#!/usr/bin/env python3
"""
Flask API for AFL Predictions
Provides on-demand prediction generation for historical rounds.
"""

import sys
from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from scripts.utils.simple_prediction_pipeline import SimplePredictionPipeline
from config.settings import Settings

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize settings and load data once at startup
settings = Settings()
mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'mdf_processed.parquet')
ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'ydf.parquet')

# Cache for prediction pipeline (lazy initialization)
prediction_pipeline = None

# Feature name mappings for plain language explanations
FEATURE_EXPLANATIONS = {
    'net_team_won': 'Recent win/loss record',
    'net_team_margin': 'Recent scoring margin',
    'net_team_more_shots': 'Shot volume advantage',
    'net_team_shot_margin': 'Shot accuracy differential',
    'z_home_fantasy6': '{home} player form (6 rounds)',
    'z_away_fantasy6': '{away} player form (6 rounds)',
    'z_home_disposal6': '{home} disposal efficiency (6 rounds)',
    'z_away_disposal6': '{away} disposal efficiency (6 rounds)',
    'z_home_inexperience': '{home} experience level',
    'z_away_inexperience': '{away} experience level',
    'z_home_team_won': '{home} recent form',
    'z_away_team_won': '{away} recent form',
    'z_home_team_margin': '{home} scoring consistency',
    'z_away_team_margin': '{away} scoring consistency',
    'z_home_team_more_shots': '{home} shot generation',
    'z_away_team_more_shots': '{away} shot generation',
    'z_home_team_shot_margin': '{home} shot accuracy',
    'z_away_team_shot_margin': '{away} shot accuracy',
    'z_home_travel_distance': '{home} travel burden',
    'z_away_travel_distance': '{away} travel burden',
    'venue_advantage': 'Venue familiarity advantage',
    'days_since_last_match': 'Rest advantage',
}


def get_pipeline():
    """Lazy load the prediction pipeline."""
    global prediction_pipeline
    if prediction_pipeline is None:
        print("Initializing prediction pipeline...")
        prediction_pipeline = SimplePredictionPipeline()
    return prediction_pipeline


def explain_feature_impact(feature_name, impact, home_team, away_team):
    """
    Convert a technical feature impact into plain language.

    Args:
        feature_name: Technical feature name (e.g., 'net_team_won')
        impact: Impact value (positive = home advantage, negative = away advantage)
        home_team: Name of home team
        away_team: Name of away team

    Returns:
        Plain language explanation string
    """
    # Get base description
    if feature_name in FEATURE_EXPLANATIONS:
        description = FEATURE_EXPLANATIONS[feature_name]
    else:
        # Fallback: convert feature name to readable format
        description = feature_name.replace('_', ' ').title()
        # Replace generic "Home Team" and "Away Team" with actual team names
        description = description.replace('Home Team', '{home}')
        description = description.replace('Away Team', '{away}')
        # Fix capitalization for common words (check with and without surrounding spaces)
        description = description.replace(' Travel ', ' travel ')
        description = description.replace(' Travel', ' travel')
        description = description.replace(' Distance', ' distance')
        description = description.replace(' Burden', ' burden')

    # Replace team placeholders with actual team names
    description = description.replace('{home}', home_team)
    description = description.replace('{away}', away_team)

    # Determine which team benefits
    abs_impact = abs(impact)
    if abs_impact < 0.05:
        strength = "slightly"
    elif abs_impact < 0.10:
        strength = "moderately"
    elif abs_impact < 0.15:
        strength = "strongly"
    else:
        strength = "very strongly"

    # Determine direction
    if impact > 0:
        favored_team = home_team
    else:
        favored_team = away_team

    # Handle special cases for more natural language
    if 'inexperience' in feature_name.lower():
        # Negative impact on inexperience means less inexperienced (more experienced)
        if (feature_name.startswith('z_home') and impact > 0) or \
           (feature_name.startswith('z_away') and impact < 0):
            description = description.replace('level', '(more experienced)')
        else:
            description = description.replace('level', '(less experienced)')

    return f"{description} {strength} favors {favored_team}"


def calculate_feature_impacts(model, features_row, feature_names):
    """
    Calculate impact of each feature on the prediction.

    Args:
        model: Trained model (could be Pipeline or direct estimator)
        features_row: Single row of feature values (Series or array)
        feature_names: List of feature names

    Returns:
        DataFrame with feature names and their impacts
    """
    import numpy as np
    from sklearn.pipeline import Pipeline

    # If model is a Pipeline, get the final estimator
    if isinstance(model, Pipeline):
        # Get the last step (the actual model with coefficients)
        final_estimator = model.named_steps[list(model.named_steps.keys())[-1]]
        # Apply transformations to features
        transformed_features = model[:-1].transform(features_row.values.reshape(1, -1))
        feature_values = transformed_features[0]
        # Get feature names after transformation
        if hasattr(model[:-1], 'get_feature_names_out'):
            try:
                feature_names = list(model[:-1].get_feature_names_out(feature_names))
            except:
                pass  # Keep original feature names
    else:
        final_estimator = model
        # Extract feature values
        if hasattr(features_row, 'values'):
            feature_values = features_row.values
            if feature_values.ndim > 1:
                feature_values = feature_values[0]
        else:
            feature_values = features_row

    # Get model coefficients
    if hasattr(final_estimator, 'coef_'):
        coefs = final_estimator.coef_[0] if final_estimator.coef_.ndim > 1 else final_estimator.coef_
    else:
        raise ValueError("Model does not have coefficients")

    # Calculate impacts (coefficient * feature_value)
    impacts = coefs * feature_values

    # Ensure we have the right number of feature names
    if len(feature_names) != len(feature_values):
        feature_names = [f'feature_{i}' for i in range(len(feature_values))]

    # Create DataFrame
    impact_df = pd.DataFrame({
        'feature': feature_names,
        'value': feature_values,
        'coefficient': coefs,
        'impact': impacts
    })

    return impact_df


def get_top_impact_factors(features_data, home_team, away_team, top_n=5):
    """
    Get top N contributing factors in plain language.

    Args:
        features_data: DataFrame with feature names and impacts
        home_team: Name of home team
        away_team: Name of away team
        top_n: Number of top factors to return

    Returns:
        List of dicts with feature explanations and impacts
    """
    # Separate bias term (home ground advantage) from other features
    bias_mask = (features_data['feature'].astype(str).str.match(r'^1($|\s)')) | (features_data['feature'] == '1')
    bias_term = features_data[bias_mask].copy()
    features_filtered = features_data[~bias_mask].copy()

    # Sort by absolute impact
    features_filtered['abs_impact'] = features_filtered['impact'].abs()
    features_sorted = features_filtered.sort_values('abs_impact', ascending=False)

    # Get top N
    top_features = features_sorted.head(top_n)

    # Calculate sum of absolute impacts of top N features
    sum_top_impacts = top_features['abs_impact'].sum()

    results = []

    # Add bias term if it exists and meets the threshold
    if not bias_term.empty:
        bias_impact = bias_term.iloc[0]['impact']
        bias_abs_impact = abs(bias_impact)

        # Include bias term if its absolute impact is larger than sum of top 5
        if bias_abs_impact > sum_top_impacts:
            # Bias term always favors home team (positive impact)
            abs_impact_val = abs(bias_impact)
            if abs_impact_val < 0.05:
                strength = "slightly"
            elif abs_impact_val < 0.10:
                strength = "moderately"
            elif abs_impact_val < 0.15:
                strength = "strongly"
            else:
                strength = "very strongly"

            results.append({
                'explanation': f"Home ground advantage {strength} favors {home_team}",
                'impact': float(bias_impact),
                'abs_impact': float(bias_abs_impact)
            })

    # Add top features
    for _, row in top_features.iterrows():
        # Clean up feature name (remove polynomial feature prefixes)
        feature_name = str(row['feature'])
        # Remove things like "polynomialfeatures__" prefix
        if '__' in feature_name:
            feature_name = feature_name.split('__')[-1]

        results.append({
            'explanation': explain_feature_impact(
                feature_name,
                row['impact'],
                home_team,
                away_team
            ),
            'impact': float(row['impact']),
            'abs_impact': float(row['abs_impact'])
        })

    return results


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok', 'service': 'afl-predictions-api'})


@app.route('/api/rounds', methods=['GET'])
def get_rounds():
    """Get list of all available rounds."""
    rounds_list = []
    for rid in sorted(mdf['rid'].unique()):
        round_matches = mdf[mdf['rid'] == rid]
        if not round_matches.empty:
            round_info = round_matches.iloc[0]
            rounds_list.append({
                'rid': int(rid),
                'round_num': int(round_info['round_num']),
                'year': int(round_info['year']),
                'match_count': len(round_matches)
            })

    return jsonify({'rounds': rounds_list})


@app.route('/api/predict/round/<int:rid>', methods=['GET'])
def predict_round(rid):
    """
    Generate predictions for a specific round using SimplePredictionPipeline.

    Args:
        rid: Round ID to predict

    Returns:
        JSON with predictions and match details
    """
    try:
        # Get matches for this round
        round_matches = mdf[mdf['rid'] == rid]

        if round_matches.empty:
            return jsonify({'error': f'Round {rid} not found'}), 404

        # Extract match details and create suggested_matches format
        suggested_matches = []
        match_details_list = []

        for _, match in round_matches.iterrows():
            home_team = match['team_1_team_name']
            away_team = match['team_2_team_name']
            venue = match['venue']
            mid = int(match['mid'])

            suggested_matches.append((home_team, away_team, venue))
            match_details_list.append({
                'mid': mid,
                'home_team': home_team,
                'away_team': away_team,
                'venue': venue
            })

        # Get prediction pipeline and generate predictions
        pipeline = get_pipeline()
        result = pipeline.predict_matches(
            matches=suggested_matches,
            target_round=rid,
            save_report=False
        )

        predictions_df = result['predictions']
        features_df = result['features']

        # Get actual results from ydf
        ydf_round = ydf[ydf['mid'].isin([m['mid'] for m in match_details_list])]

        # Get model for impact calculation
        model = pipeline.model

        # Prepare features to get the final feature names after binning
        # We'll need to prepare just one row to get the column names
        X_sample = pipeline._prepare_features(features_df.iloc[:1])
        feature_names = X_sample.columns.tolist()

        # Prepare all features at once for efficient binning
        X_prepared = pipeline._prepare_features(features_df)

        # Format response
        matches = []
        for i, match_info in enumerate(match_details_list):
            mid = match_info['mid']
            pred_row = predictions_df.iloc[i]
            prepared_features_row = X_prepared.iloc[i]

            # Calculate feature impacts for this match
            try:
                impact_df = calculate_feature_impacts(model, prepared_features_row, feature_names)
                top_factors = get_top_impact_factors(
                    impact_df,
                    match_info['home_team'],
                    match_info['away_team'],
                    top_n=3
                )
            except Exception as e:
                print(f"Warning: Could not calculate feature impacts for match {mid}: {e}")
                import traceback
                traceback.print_exc()
                top_factors = []

            # Get actual result
            ydf_match = ydf_round[ydf_round['mid'] == mid]
            result_data = None

            if not ydf_match.empty and pd.notna(ydf_match.iloc[0]['home_team_won']):
                home_won = ydf_match.iloc[0]['home_team_won']
                # Get scores from mdf
                match_row = mdf[mdf['mid'] == mid].iloc[0]

                if pd.notna(match_row['team_1_final_goals']):
                    home_score = int(match_row['team_1_final_goals']) * 6 + int(match_row['team_1_final_behinds'])
                    away_score = int(match_row['team_2_final_goals']) * 6 + int(match_row['team_2_final_behinds'])

                    result_data = {
                        'winning_team': match_info['home_team'] if home_won else match_info['away_team'],
                        'home_score': f"{int(match_row['team_1_final_goals'])}.{int(match_row['team_1_final_behinds'])} ({home_score})",
                        'away_score': f"{int(match_row['team_2_final_goals'])}.{int(match_row['team_2_final_behinds'])} ({away_score})",
                        'margin': abs(home_score - away_score),
                        'correct': (home_won and pred_row['predicted_winner'] == match_info['home_team']) or
                                   (not home_won and pred_row['predicted_winner'] == match_info['away_team'])
                    }

            # Get confidence level (matching stats buckets)
            prob = pred_row['home_win_prob'] if pred_row['predicted_winner'] == match_info['home_team'] else pred_row['away_win_prob']
            if prob >= 0.90:
                confidence = 'high'
            elif prob >= 0.80:
                confidence = 'medium-high'
            elif prob >= 0.70:
                confidence = 'medium'
            elif prob >= 0.60:
                confidence = 'medium-low'
            else:
                confidence = 'low'

            match_data = {
                'mid': mid,
                'home_team': match_info['home_team'],
                'away_team': match_info['away_team'],
                'venue': match_info['venue'],
                'prediction': {
                    'predicted_winner': pred_row['predicted_winner'],
                    'home_win_prob': float(pred_row['home_win_prob']),
                    'away_win_prob': float(pred_row['away_win_prob']),
                    'confidence': confidence
                },
                'result': result_data,
                'top_factors': top_factors
            }

            matches.append(match_data)

        # Calculate round summary
        total_matches = len(matches)
        completed = sum(1 for m in matches if m['result'] is not None)
        correct = sum(1 for m in matches if m['result'] and m['result']['correct'])

        round_info = round_matches.iloc[0]

        response = {
            'rid': rid,
            'round_num': int(round_info['round_num']),
            'year': int(round_info['year']),
            'matches': matches,
            'summary': {
                'total_matches': total_matches,
                'completed': completed,
                'correct': correct,
                'accuracy': round(correct / completed * 100, 1) if completed > 0 else None
            }
        }

        return jsonify(response)

    except Exception as e:
        import traceback
        print(f"Error predicting round {rid}:")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def get_overall_stats():
    """Get overall prediction statistics from cached predictions."""
    try:
        from src.models.prediction_cache import PredictionCache

        prediction_cache = PredictionCache(settings)
        all_predictions = prediction_cache.load_cached_predictions()

        if all_predictions.empty:
            return jsonify({
                'error': 'No cached predictions available',
                'total_rounds': len(mdf['rid'].unique()),
                'total_matches': len(mdf)
            }), 404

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

        # Calculate predicted accuracy (average confidence of predictions)
        # Use the higher of the two probabilities (model's confidence in its prediction)
        def calc_predicted_accuracy(preds):
            if len(preds) == 0:
                return 0
            # Model confidence = higher of home or away win probability
            model_confidence = preds.apply(
                lambda row: max(row['y_prob'], 1 - row['y_prob']),
                axis=1
            )
            return model_confidence.mean() * 100

        overall_pred_acc = calc_predicted_accuracy(all_predictions)
        train_pred_acc = calc_predicted_accuracy(train_predictions)
        test_pred_acc = calc_predicted_accuracy(test_predictions)

        # Calculate top 30% accuracy metrics
        def calculate_top30_metrics(predictions):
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

        # Calculate confidence buckets (for overall, train, test)
        def calculate_confidence_buckets(predictions):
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

        return jsonify({
            'total_rounds': len(mdf['rid'].unique()),
            'total_matches': len(mdf),
            'overall': {
                'total': len(all_predictions),
                'correct': int(overall_correct),
                'accuracy': round(overall_accuracy, 1),
                'predicted_accuracy': round(overall_pred_acc, 1),
                'top_30_metrics': calculate_top30_metrics(all_predictions),
                'confidence_buckets': calculate_confidence_buckets(all_predictions)
            },
            'train': {
                'total': len(train_predictions),
                'correct': int(train_correct),
                'accuracy': round(train_accuracy, 1),
                'predicted_accuracy': round(train_pred_acc, 1),
                'top_30_metrics': calculate_top30_metrics(train_predictions),
                'confidence_buckets': calculate_confidence_buckets(train_predictions)
            },
            'test': {
                'total': len(test_predictions),
                'correct': int(test_correct),
                'accuracy': round(test_accuracy, 1),
                'predicted_accuracy': round(test_pred_acc, 1),
                'top_30_metrics': calculate_top30_metrics(test_predictions),
                'confidence_buckets': calculate_confidence_buckets(test_predictions)
            }
        })
    except Exception as e:
        import traceback
        print(f"Error getting stats: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/accuracy-trends', methods=['GET'])
def get_accuracy_trends():
    """Get accuracy trends by year and by round number."""
    try:
        from src.models.prediction_cache import PredictionCache

        prediction_cache = PredictionCache(settings)
        all_predictions = prediction_cache.load_cached_predictions()

        if all_predictions.empty:
            return jsonify({
                'error': 'No cached predictions available'
            }), 404

        # Merge with match data to get year and round information
        predictions_with_meta = all_predictions.merge(
            mdf[['mid', 'year', 'round_num']],
            on='mid',
            how='left'
        )

        # Calculate accuracy by year
        by_year = []
        for year in sorted(predictions_with_meta['year'].unique()):
            year_data = predictions_with_meta[predictions_with_meta['year'] == year]
            total = len(year_data)
            correct = (year_data['y_pred'] == year_data['y_true']).sum()
            accuracy = (correct / total * 100) if total > 0 else 0

            # Calculate top 30% confidence accuracy
            top_30_threshold = year_data['y_prob'].quantile(0.70)  # Top 30% = above 70th percentile
            top_30_data = year_data[year_data['y_prob'] >= top_30_threshold]
            top_30_total = len(top_30_data)
            top_30_correct = (top_30_data['y_pred'] == top_30_data['y_true']).sum()
            top_30_accuracy = (top_30_correct / top_30_total * 100) if top_30_total > 0 else 0

            by_year.append({
                'label': str(int(year)),
                'total': int(total),
                'correct': int(correct),
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1),
                'top_30_total': int(top_30_total),
                'top_30_correct': int(top_30_correct),
                'top_30_accuracy': round(top_30_accuracy, 1)
            })

        # Calculate accuracy by round number
        by_round = []
        for round_num in sorted(predictions_with_meta['round_num'].unique()):
            round_data = predictions_with_meta[predictions_with_meta['round_num'] == round_num]
            total = len(round_data)
            correct = (round_data['y_pred'] == round_data['y_true']).sum()
            accuracy = (correct / total * 100) if total > 0 else 0

            # Calculate top 30% confidence accuracy
            top_30_threshold = round_data['y_prob'].quantile(0.70)
            top_30_data = round_data[round_data['y_prob'] >= top_30_threshold]
            top_30_total = len(top_30_data)
            top_30_correct = (top_30_data['y_pred'] == top_30_data['y_true']).sum()
            top_30_accuracy = (top_30_correct / top_30_total * 100) if top_30_total > 0 else 0

            by_round.append({
                'label': str(int(round_num)),
                'total': int(total),
                'correct': int(correct),
                'incorrect': int(total - correct),
                'accuracy': round(accuracy, 1),
                'top_30_total': int(top_30_total),
                'top_30_correct': int(top_30_correct),
                'top_30_accuracy': round(top_30_accuracy, 1)
            })

        return jsonify({
            'by_year': by_year,
            'by_round': by_round
        })
    except Exception as e:
        import traceback
        print(f"Error getting accuracy trends: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='AFL Predictions API Server')
    parser.add_argument('--host', default='127.0.0.1', help='Host to bind to')
    parser.add_argument('--port', type=int, default=5001, help='Port to bind to')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')

    args = parser.parse_args()

    print(f"Starting AFL Predictions API on {args.host}:{args.port}")
    print(f"Loaded {len(mdf)} matches across {len(mdf['rid'].unique())} rounds")

    app.run(host=args.host, port=args.port, debug=args.debug)
