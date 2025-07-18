#!/usr/bin/env python3
"""
Comprehensive AFL Prediction Pipeline
Generates formatted prediction summaries and deep dive contest analysis.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from scripts.predict_custom_match import CustomMatchPredictor
from config.mappings import team_cities, venue_cities, needs_travel
from config import Settings

@dataclass
class MatchPrediction:
    """Container for match prediction results."""
    home_team: str
    away_team: str
    venue: str
    date_time: str
    home_win_prob: float
    away_win_prob: float
    predicted_winner: str
    confidence: float
    features: Dict[str, float]
    
@dataclass
class FeatureAnalysis:
    """Container for feature impact analysis."""
    feature_name: str
    raw_value: float
    binned_category: str
    impact_direction: str  # 'favors_home', 'favors_away', 'neutral'
    impact_magnitude: str  # 'strong', 'moderate', 'weak'
    explanation: str

class PredictionPipeline:
    """Comprehensive AFL prediction pipeline with summaries and deep analysis."""
    
    def __init__(self):
        self.settings = Settings()
        self.predictor = CustomMatchPredictor()
        
    def predict_round(self, matches: List[Tuple[str, str, str, str]]) -> List[MatchPrediction]:
        """
        Predict outcomes for a round of matches.
        
        Args:
            matches: List of (home_team, away_team, venue, date_time) tuples
            
        Returns:
            List of MatchPrediction objects
        """
        predictions = []
        
        for home_team, away_team, venue, date_time in matches:
            result = self.predictor.predict_match(home_team, away_team, venue)
            
            if result:
                prediction = MatchPrediction(
                    home_team=home_team,
                    away_team=away_team,
                    venue=venue,
                    date_time=date_time,
                    home_win_prob=result['home_win_prob'],
                    away_win_prob=result['away_win_prob'],
                    predicted_winner=result['predicted_winner'],
                    confidence=result['confidence'],
                    features=result['features']
                )
                predictions.append(prediction)
            else:
                print(f"⚠️  Failed to predict {home_team} vs {away_team}")
                
        return predictions
    
    def analyze_feature_impact(self, features: Dict[str, float]) -> List[FeatureAnalysis]:
        """Analyze the impact of each feature on the prediction."""
        analyses = []
        
        # Feature impact explanations
        feature_explanations = {
            'net_fantasy6': {
                'name': 'Fantasy Score Differential',
                'description': 'Based on last 6 games average fantasy points',
                'positive': 'home team has better recent fantasy performance',
                'negative': 'away team has better recent fantasy performance'
            },
            'net_disposal6': {
                'name': 'Disposal Differential', 
                'description': 'Based on last 6 games average disposals',
                'positive': 'home team has more recent disposals',
                'negative': 'away team has more recent disposals'
            },
            'net_inexperience': {
                'name': 'Inexperience Differential',
                'description': 'Based on games played by current lineup',
                'positive': 'home team has more inexperienced players (disadvantage)',
                'negative': 'away team has more inexperienced players (disadvantage)'
            },
            'net_team_won': {
                'name': 'Recent Wins Differential',
                'description': 'Wins in last 6 games',
                'positive': 'home team has more recent wins',
                'negative': 'away team has more recent wins'
            },
            'net_team_margin': {
                'name': 'Margin Differential',
                'description': 'Average margin in last 6 games',
                'positive': 'home team has better recent margins',
                'negative': 'away team has better recent margins'
            },
            'net_team_more_shots': {
                'name': 'Shot Advantages Differential',
                'description': 'Games with more shots than opponent in last 6',
                'positive': 'home team has more shot advantages',
                'negative': 'away team has more shot advantages'
            },
            'net_team_shot_margin': {
                'name': 'Shot Margin Differential',
                'description': 'Average shot margin in last 6 games',
                'positive': 'home team has better recent shot margins',
                'negative': 'away team has better recent shot margins'
            },
            'away_team_travel': {
                'name': 'Travel Disadvantage',
                'description': 'Whether away team needs to travel',
                'positive': 'away team has travel disadvantage',
                'negative': 'no travel disadvantage'
            }
        }
        
        for feature_key, value in features.items():
            if feature_key in feature_explanations:
                info = feature_explanations[feature_key]
                
                # Determine impact direction and magnitude
                if feature_key == 'away_team_travel':
                    impact_direction = 'favors_home' if value > 0 else 'neutral'
                    impact_magnitude = 'moderate' if value > 0 else 'none'
                    explanation = info['positive'] if value > 0 else info['negative']
                else:
                    abs_value = abs(value)
                    
                    # Determine impact direction
                    if value > 0:
                        if feature_key == 'net_inexperience':
                            impact_direction = 'favors_away'  # Inexperience hurts home team
                        else:
                            impact_direction = 'favors_home'
                        explanation = info['positive']
                    elif value < 0:
                        if feature_key == 'net_inexperience':
                            impact_direction = 'favors_home'  # Inexperience hurts away team
                        else:
                            impact_direction = 'favors_away'
                        explanation = info['negative']
                    else:
                        impact_direction = 'neutral'
                        explanation = 'teams are evenly matched on this metric'
                    
                    # Determine impact magnitude based on feature-specific thresholds
                    if feature_key in ['net_fantasy6', 'net_disposal6']:
                        if abs_value > 500:
                            impact_magnitude = 'strong'
                        elif abs_value > 100:
                            impact_magnitude = 'moderate'
                        else:
                            impact_magnitude = 'weak'
                    elif feature_key in ['net_team_margin', 'net_team_shot_margin']:
                        if abs_value > 50:
                            impact_magnitude = 'strong'
                        elif abs_value > 20:
                            impact_magnitude = 'moderate'
                        else:
                            impact_magnitude = 'weak'
                    elif feature_key in ['net_team_won', 'net_team_more_shots']:
                        if abs_value > 2:
                            impact_magnitude = 'strong'
                        elif abs_value > 1:
                            impact_magnitude = 'moderate'
                        else:
                            impact_magnitude = 'weak'
                    elif feature_key == 'net_inexperience':
                        if abs_value > 100:
                            impact_magnitude = 'strong'
                        elif abs_value > 50:
                            impact_magnitude = 'moderate'
                        else:
                            impact_magnitude = 'weak'
                    else:
                        impact_magnitude = 'moderate'
                
                # Determine binned category based on value
                if abs(value) < 0.1:
                    binned_category = 'neg'
                elif value > 50:
                    binned_category = 'extreme_pos'
                elif value > 0:
                    binned_category = 'pos'
                elif value < -50:
                    binned_category = 'extreme_neg'
                else:
                    binned_category = 'neg'
                
                analysis = FeatureAnalysis(
                    feature_name=info['name'],
                    raw_value=value,
                    binned_category=binned_category,
                    impact_direction=impact_direction,
                    impact_magnitude=impact_magnitude,
                    explanation=explanation
                )
                analyses.append(analysis)
        
        return analyses
    
    def generate_prediction_summary(self, predictions: List[MatchPrediction], 
                                   round_name: str = "Round") -> str:
        """Generate a formatted prediction summary."""
        if not predictions:
            return "No predictions available."
        
        # Sort by confidence (descending)
        sorted_predictions = sorted(predictions, key=lambda x: x.confidence, reverse=True)
        
        summary = []
        summary.append(f"🏈 AFL {round_name} Prediction Summary")
        summary.append("=" * 60)
        summary.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        summary.append(f"Total Matches: {len(predictions)}")
        summary.append("")
        
        # Quick results
        summary.append("📊 PREDICTIONS")
        summary.append("-" * 30)
        for i, pred in enumerate(sorted_predictions, 1):
            winner_emoji = "🏆" if pred.predicted_winner == pred.home_team else "🥈"
            summary.append(f"{i:2d}. {winner_emoji} {pred.predicted_winner} "
                         f"({pred.confidence:.1%}) vs {pred.away_team if pred.predicted_winner == pred.home_team else pred.home_team}")
        summary.append("")
        
        # Confidence analysis
        high_confidence = [p for p in predictions if p.confidence >= 0.65]
        medium_confidence = [p for p in predictions if 0.55 <= p.confidence < 0.65]
        low_confidence = [p for p in predictions if p.confidence < 0.55]
        
        summary.append("🎯 CONFIDENCE ANALYSIS")
        summary.append("-" * 30)
        summary.append(f"High Confidence (≥65%): {len(high_confidence)} matches")
        for pred in high_confidence:
            summary.append(f"  • {pred.predicted_winner} vs {pred.away_team if pred.predicted_winner == pred.home_team else pred.home_team} ({pred.confidence:.1%})")
        
        summary.append(f"Medium Confidence (55-65%): {len(medium_confidence)} matches")
        for pred in medium_confidence:
            summary.append(f"  • {pred.predicted_winner} vs {pred.away_team if pred.predicted_winner == pred.home_team else pred.home_team} ({pred.confidence:.1%})")
        
        summary.append(f"Low Confidence (<55%): {len(low_confidence)} matches")
        for pred in low_confidence:
            summary.append(f"  • {pred.predicted_winner} vs {pred.away_team if pred.predicted_winner == pred.home_team else pred.home_team} ({pred.confidence:.1%})")
        summary.append("")
        
        # Home advantage analysis
        home_wins = sum(1 for p in predictions if p.predicted_winner == p.home_team)
        summary.append("🏠 HOME ADVANTAGE")
        summary.append("-" * 30)
        summary.append(f"Home teams predicted to win: {home_wins}/{len(predictions)} ({home_wins/len(predictions):.1%})")
        summary.append("")
        
        # Venue breakdown
        venue_stats = {}
        for pred in predictions:
            venue = pred.venue
            if venue not in venue_stats:
                venue_stats[venue] = {'total': 0, 'home_wins': 0}
            venue_stats[venue]['total'] += 1
            if pred.predicted_winner == pred.home_team:
                venue_stats[venue]['home_wins'] += 1
        
        summary.append("🏟️  VENUE BREAKDOWN")
        summary.append("-" * 30)
        for venue, stats in venue_stats.items():
            home_rate = stats['home_wins'] / stats['total'] if stats['total'] > 0 else 0
            summary.append(f"{venue}: {stats['home_wins']}/{stats['total']} home wins ({home_rate:.1%})")
        
        return "\n".join(summary)
    
    def generate_deep_dive_analysis(self, prediction: MatchPrediction) -> str:
        """Generate deep dive analysis for a single match."""
        analysis = []
        
        # Header
        analysis.append("="*80)
        analysis.append(f"🔍 DEEP DIVE: {prediction.home_team} vs {prediction.away_team}")
        analysis.append("="*80)
        analysis.append(f"📍 Venue: {prediction.venue}")
        analysis.append(f"📅 Date: {prediction.date_time}")
        analysis.append(f"🏆 Predicted Winner: {prediction.predicted_winner} ({prediction.confidence:.1%})")
        analysis.append("")
        
        # Win probabilities
        analysis.append("📊 WIN PROBABILITIES")
        analysis.append("-" * 40)
        analysis.append(f"{prediction.home_team} (Home): {prediction.home_win_prob:.1%}")
        analysis.append(f"{prediction.away_team} (Away): {prediction.away_win_prob:.1%}")
        analysis.append("")
        
        # Feature analysis
        feature_analyses = self.analyze_feature_impact(prediction.features)
        
        # Strong factors
        strong_factors = [f for f in feature_analyses if f.impact_magnitude == 'strong']
        if strong_factors:
            analysis.append("🔥 STRONG FACTORS")
            analysis.append("-" * 40)
            for factor in strong_factors:
                direction_emoji = "🏠" if factor.impact_direction == 'favors_home' else "✈️" if factor.impact_direction == 'favors_away' else "⚖️"
                analysis.append(f"{direction_emoji} {factor.feature_name}: {factor.raw_value:.1f}")
                analysis.append(f"    Impact: {factor.explanation}")
            analysis.append("")
        
        # Moderate factors
        moderate_factors = [f for f in feature_analyses if f.impact_magnitude == 'moderate']
        if moderate_factors:
            analysis.append("📈 MODERATE FACTORS")
            analysis.append("-" * 40)
            for factor in moderate_factors:
                direction_emoji = "🏠" if factor.impact_direction == 'favors_home' else "✈️" if factor.impact_direction == 'favors_away' else "⚖️"
                analysis.append(f"{direction_emoji} {factor.feature_name}: {factor.raw_value:.1f}")
                analysis.append(f"    Impact: {factor.explanation}")
            analysis.append("")
        
        # Team context
        analysis.append("🏟️  MATCH CONTEXT")
        analysis.append("-" * 40)
        
        # Venue advantage
        home_city = team_cities.get(prediction.home_team, 'Unknown')
        away_city = team_cities.get(prediction.away_team, 'Unknown')
        venue_city = venue_cities.get(prediction.venue, 'Unknown')
        
        analysis.append(f"Home Team: {prediction.home_team} ({home_city})")
        analysis.append(f"Away Team: {prediction.away_team} ({away_city})")
        analysis.append(f"Venue Location: {venue_city}")
        
        # Travel analysis
        away_travels = needs_travel.get(prediction.away_team, {}).get(prediction.venue, False)
        home_travels = needs_travel.get(prediction.home_team, {}).get(prediction.venue, False)
        
        if away_travels and not home_travels:
            analysis.append(f"✈️  {prediction.away_team} travels to {prediction.venue}")
        elif home_travels and not away_travels:
            analysis.append(f"✈️  {prediction.home_team} travels to {prediction.venue}")
        elif away_travels and home_travels:
            analysis.append(f"✈️  Both teams travel to {prediction.venue}")
        else:
            analysis.append(f"🏠 Both teams play locally at {prediction.venue}")
        
        analysis.append("")
        
        # Key insights
        analysis.append("💡 KEY INSIGHTS")
        analysis.append("-" * 40)
        
        # Confidence interpretation
        if prediction.confidence >= 0.65:
            analysis.append(f"🎯 High confidence prediction - {prediction.predicted_winner} has clear advantages")
        elif prediction.confidence >= 0.55:
            analysis.append(f"📊 Moderate confidence prediction - {prediction.predicted_winner} has slight edge")
        else:
            analysis.append(f"🎲 Low confidence prediction - very close contest expected")
        
        # Feature-based insights
        fantasy_diff = prediction.features.get('net_fantasy6', 0)
        inexperience_diff = prediction.features.get('net_inexperience', 0)
        form_diff = prediction.features.get('net_team_margin', 0)
        
        if abs(fantasy_diff) > 500:
            if fantasy_diff > 0:
                analysis.append(f"⭐ {prediction.home_team} has significantly better recent fantasy performance")
            else:
                analysis.append(f"⭐ {prediction.away_team} has significantly better recent fantasy performance")
        
        if abs(inexperience_diff) > 100:
            if inexperience_diff > 0:
                analysis.append(f"👶 {prediction.home_team} has much more inexperienced lineup")
            else:
                analysis.append(f"👶 {prediction.away_team} has much more inexperienced lineup")
        
        if abs(form_diff) > 50:
            if form_diff > 0:
                analysis.append(f"📈 {prediction.home_team} has much better recent form")
            else:
                analysis.append(f"📈 {prediction.away_team} has much better recent form")
        
        return "\n".join(analysis)
    
    def save_analysis_to_file(self, content: str, filename: str) -> str:
        """Save analysis to reports directory."""
        reports_dir = Path(__file__).parent.parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = reports_dir / f"{filename}_{timestamp}.txt"
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return str(file_path)

def main():
    """Main function for testing the pipeline."""
    # Sample Round 20 matches
    round_20_matches = [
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
    
    pipeline = PredictionPipeline()
    
    print("🏈 AFL Prediction Pipeline")
    print("=" * 50)
    print("Generating predictions...")
    
    predictions = pipeline.predict_round(round_20_matches)
    
    if predictions:
        # Generate summary
        summary = pipeline.generate_prediction_summary(predictions, "Round 20 2025")
        print("\n" + summary)
        
        # Save summary
        summary_file = pipeline.save_analysis_to_file(summary, "round_20_summary")
        print(f"\n📁 Summary saved to: {summary_file}")
        
        # Generate deep dive for first match as example
        if predictions:
            deep_dive = pipeline.generate_deep_dive_analysis(predictions[0])
            print("\n" + deep_dive)
            
            # Save deep dive
            deep_dive_file = pipeline.save_analysis_to_file(deep_dive, "deep_dive_example")
            print(f"\n📁 Deep dive saved to: {deep_dive_file}")

if __name__ == "__main__":
    main()