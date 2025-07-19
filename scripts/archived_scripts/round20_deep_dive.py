#!/usr/bin/env python3
"""
AFL Round 20 2025 Deep Dive Analysis
====================================

Generates comprehensive predictions and analysis for all Round 20 matches
using the retrained model with mean imputation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from pathlib import Path

# Import from existing prediction script
from scripts.predict_custom_match import CustomMatchPredictor


def predict_match_detailed(home_team, away_team, venue, predictor):
    """Generate detailed prediction for a single match"""
    
    try:
        # Get prediction from the existing predictor
        prediction = predictor.predict_match(home_team, away_team, venue, verbose=False)
        
        if prediction is None:
            return None
            
        # Calculate confidence level
        confidence = abs(prediction['home_win_prob'] - 0.5) * 2  # Scale to 0-1
        
        return {
            'home_team': home_team,
            'away_team': away_team,
            'venue': venue,
            'home_win_probability': prediction['home_win_prob'],
            'away_win_probability': prediction['away_win_prob'],
            'confidence': confidence,
            'features': prediction['features'],
            'prediction': prediction['predicted_winner']
        }
        
    except Exception as e:
        print(f"❌ Error predicting {home_team} vs {away_team}: {e}")
        return None


def format_prediction_analysis(prediction):
    """Format detailed prediction analysis"""
    
    if not prediction:
        return "❌ Prediction failed"
    
    home_team = prediction['home_team']
    away_team = prediction['away_team']
    home_prob = prediction['home_win_probability']
    away_prob = prediction['away_win_probability']
    confidence = prediction['confidence']
    features = prediction['features']
    
    # Confidence level emoji
    conf_emoji = "🔥" if confidence > 0.7 else "💪" if confidence > 0.4 else "🤷"
    
    result = f"""
🏆 PREDICTION: {prediction['prediction']} {conf_emoji}
   {home_team}: {home_prob:.1%} | {away_team}: {away_prob:.1%}
   Confidence: {confidence:.1%}

📈 KEY FACTORS:
"""
    
    # Analyze key features
    key_features = [
        ('net_fantasy6', 'Fantasy Form', 'points'),
        ('net_disposal6', 'Disposal Form', 'disposals'),
        ('net_team_won', 'Team Form', 'wins'),
        ('net_team_margin', 'Margin Form', 'points'),
        ('net_inexperience', 'Experience', 'inexperience'),
        ('away_team_travel', 'Travel Factor', 'km')
    ]
    
    for feature, label, unit in key_features:
        if feature in features:
            value = features[feature]
            if pd.notna(value):
                direction = "advantage" if value > 0 else "disadvantage"
                team = home_team if value > 0 else away_team
                
                # Special handling for travel
                if feature == 'away_team_travel':
                    if value > 0:
                        result += f"   ✈️  {label}: {away_team} travels {value:.0f}{unit}\n"
                    else:
                        result += f"   🏠 {label}: No travel disadvantage\n"
                # Special handling for inexperience (higher = more inexperienced = disadvantage)
                elif feature == 'net_inexperience':
                    if value > 0:
                        result += f"   🎓 {label}: {away_team} more experienced (+{abs(value):.1f})\n"
                    else:
                        result += f"   🎓 {label}: {home_team} more experienced (+{abs(value):.1f})\n"
                else:
                    result += f"   {'📊' if abs(value) > 10 else '📉'} {label}: {team} {direction} ({value:+.1f} {unit})\n"
    
    return result


def generate_round20_analysis():
    """Generate comprehensive Round 20 analysis"""
    
    print("🏈 AFL ROUND 20 2025 - DEEP DIVE ANALYSIS")
    print("=" * 60)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Initialize predictor
    predictor = CustomMatchPredictor()
    
    if predictor.model is None:
        print("❌ Model not loaded. Please check model files.")
        return
    
    # Round 20 matches
    matches = [
        ("Essendon", "Greater Western Sydney", "Docklands", "Thursday Jul 17, 7:30pm"),
        ("Brisbane Lions", "Western Bulldogs", "Gabba", "Friday Jul 18, 7:40pm"),
        ("Hawthorn", "Port Adelaide", "York Park", "Saturday Jul 19, 1:20pm"),
        ("Sydney", "North Melbourne", "S.C.G.", "Saturday Jul 19, 4:15pm"),
        ("Carlton", "Melbourne", "M.C.G.", "Saturday Jul 19, 7:35pm"),
        ("West Coast", "Richmond", "Perth Stadium", "Saturday Jul 19, 8:10pm"),
        ("Geelong", "St Kilda", "Kardinia Park", "Sunday Jul 20, 1:10pm"),
        ("Collingwood", "Fremantle", "M.C.G.", "Sunday Jul 20, 3:15pm"),
        ("Adelaide", "Gold Coast", "Adelaide Oval", "Sunday Jul 20, 4:40pm")
    ]
    
    predictions = []
    
    for i, (home_team, away_team, venue, time) in enumerate(matches, 1):
        print(f"🏟️  MATCH {i}: {home_team} vs {away_team}")
        print(f"   📍 {venue} - {time}")
        
        prediction = predict_match_detailed(home_team, away_team, venue, predictor)
        
        if prediction:
            predictions.append(prediction)
            print(format_prediction_analysis(prediction))
        else:
            print("   ❌ Prediction failed")
        
        print("-" * 60)
    
    # Summary statistics
    if predictions:
        print("\n📋 ROUND 20 SUMMARY")
        print("=" * 30)
        
        # Home advantage analysis
        home_wins = sum(1 for p in predictions if p['home_win_probability'] > 0.5)
        print(f"Home team favored: {home_wins}/{len(predictions)} matches")
        
        # Confidence analysis
        high_conf = sum(1 for p in predictions if p['confidence'] > 0.4)
        print(f"High confidence predictions: {high_conf}/{len(predictions)} matches")
        
        # Average probabilities
        avg_home_prob = np.mean([p['home_win_probability'] for p in predictions])
        print(f"Average home win probability: {avg_home_prob:.1%}")
        
        print("\n🔥 MOST CONFIDENT PREDICTIONS:")
        sorted_predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        for i, pred in enumerate(sorted_predictions[:3], 1):
            print(f"{i}. {pred['prediction']} ({pred['confidence']:.1%} confidence)")


if __name__ == "__main__":
    generate_round20_analysis()