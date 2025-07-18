#!/usr/bin/env python3
"""
Simple script to predict next round matches by specifying teams and venue.
Works with basic Python dependencies and shows match setup.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
from config.mappings import team_cities, venue_cities, needs_travel

class NextRoundPredictor:
    """Simple predictor for next round matches."""
    
    def __init__(self):
        self.available_teams = list(team_cities.keys())
        self.available_venues = list(venue_cities.keys())
        print("AFL Next Round Predictor initialized")
        print(f"Available teams: {len(self.available_teams)}")
        print(f"Available venues: {len(self.available_venues)}")
    
    def validate_inputs(self, matches):
        """Validate that all teams and venues are recognized."""
        errors = []
        
        for i, match in enumerate(matches):
            home_team, away_team, venue = match
            
            if home_team not in self.available_teams:
                errors.append(f"Match {i+1}: Unknown home team '{home_team}'")
            
            if away_team not in self.available_teams:
                errors.append(f"Match {i+1}: Unknown away team '{away_team}'")
                
            if venue not in self.available_venues:
                errors.append(f"Match {i+1}: Unknown venue '{venue}'")
                
            if home_team == away_team:
                errors.append(f"Match {i+1}: Team cannot play itself")
        
        return errors
    
    def show_match_info(self, matches):
        """Display match information and travel details."""
        print("\\n" + "="*70)
        print("NEXT ROUND MATCH SETUP")
        print("="*70)
        
        for i, match in enumerate(matches):
            home_team, away_team, venue = match
            
            print(f"\\nMatch {i+1}: {home_team} vs {away_team}")
            print(f"  Venue: {venue} ({venue_cities.get(venue, 'Unknown City')})")
            print(f"  Home Team City: {team_cities.get(home_team, 'Unknown')}")
            print(f"  Away Team City: {team_cities.get(away_team, 'Unknown')}")
            
            # Travel information
            away_travels = needs_travel.get(away_team, {}).get(venue, False)
            home_travels = needs_travel.get(home_team, {}).get(venue, False)
            
            print(f"  Away Team Travels: {'Yes' if away_travels else 'No'}")
            print(f"  Home Team Travels: {'Yes' if home_travels else 'No'}")
            
            # Venue advantage
            if not home_travels and away_travels:
                print(f"  Venue Advantage: {home_team} (home ground)")
            elif home_travels and not away_travels:
                print(f"  Venue Advantage: {away_team} (home ground)")
            elif not home_travels and not away_travels:
                print(f"  Venue Advantage: Neutral (both teams local)")
            else:
                print(f"  Venue Advantage: Neutral (both teams travel)")
    
    def predict_round(self, matches):
        """Predict outcomes for a round of matches."""
        # Validate inputs
        errors = self.validate_inputs(matches)
        if errors:
            print("\\nValidation Errors:")
            for error in errors:
                print(f"  {error}")
            return None
        
        # Show match setup
        self.show_match_info(matches)
        
        # Try to load model and make predictions
        try:
            from scripts.predict_custom_match import CustomMatchPredictor
            
            print("\\n" + "="*70)
            print("PREDICTIONS")
            print("="*70)
            
            predictor = CustomMatchPredictor()
            results = []
            
            for i, match in enumerate(matches):
                home_team, away_team, venue = match
                print(f"\\n--- Match {i+1} ---")
                
                result = predictor.predict_match(home_team, away_team, venue)
                if result:
                    results.append(result)
                else:
                    print("Prediction failed for this match")
            
            return results
            
        except ImportError as e:
            print(f"\\nPrediction engine not available: {e}")
            print("Install required dependencies: pip install pandas scikit-learn joblib")
            print("\\nTo get predictions, run: python3 scripts/predict_custom_match.py <home_team> <away_team> <venue>")
            return None
    
    def list_teams(self):
        """List all available teams."""
        print("\\nAvailable AFL Teams:")
        print("="*30)
        for team in sorted(self.available_teams):
            city = team_cities[team]
            print(f"  {team:<20} ({city})")
    
    def list_venues(self):
        """List all available venues."""
        print("\\nAvailable AFL Venues:")
        print("="*30)
        for venue in sorted(self.available_venues):
            city = venue_cities[venue]
            print(f"  {venue:<25} ({city})")
    
    def suggest_round_20_matches(self):
        """Suggest realistic Round 20 matches based on typical AFL scheduling."""
        print("\\nSuggested Round 20 2025 Matches:")
        print("="*40)
        
        # Typical AFL Round 20 might include these matchups
        suggested_matches = [
            ("Richmond", "Carlton", "M.C.G."),
            ("Collingwood", "Essendon", "M.C.G."),
            ("Geelong", "Hawthorn", "M.C.G."),
            ("Adelaide", "Port Adelaide", "Adelaide Oval"),
            ("Brisbane Lions", "Gold Coast", "Gabba"),
            ("Sydney", "GWS", "S.C.G."),
            ("Fremantle", "West Coast", "Perth Stadium"),
            ("Melbourne", "Western Bulldogs", "M.C.G."),
            ("North Melbourne", "St Kilda", "Docklands")
        ]
        
        for i, (home, away, venue) in enumerate(suggested_matches):
            print(f"  {i+1}. {home} vs {away} at {venue}")
        
        print("\\nTo predict these matches, run:")
        print("predictor.predict_round(suggested_matches)")
        
        return suggested_matches

def main():
    """Main function with interactive interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict AFL next round outcomes")
    parser.add_argument("--list-teams", action="store_true", help="List available teams")
    parser.add_argument("--list-venues", action="store_true", help="List available venues")
    parser.add_argument("--suggest-round", action="store_true", help="Suggest Round 20 matches")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    
    args = parser.parse_args()
    
    predictor = NextRoundPredictor()
    
    if args.list_teams:
        predictor.list_teams()
        return
        
    if args.list_venues:
        predictor.list_venues()
        return
        
    if args.suggest_round:
        suggested = predictor.suggest_round_20_matches()
        
        # Ask if user wants to predict
        try:
            response = input("\\nPredict these matches? (y/n): ")
            if response.lower() == 'y':
                predictor.predict_round(suggested)
        except KeyboardInterrupt:
            print("\\nExiting...")
        return
    
    if args.interactive:
        print("\\nInteractive Mode - Enter matches one by one")
        print("Format: home_team,away_team,venue")
        print("Type 'done' when finished, 'help' for assistance")
        
        matches = []
        while True:
            try:
                user_input = input(f"\\nMatch {len(matches)+1}: ")
                
                if user_input.lower() == 'done':
                    break
                elif user_input.lower() == 'help':
                    print("\\nHelp:")
                    print("  Enter matches in format: home_team,away_team,venue")
                    print("  Example: Richmond,Carlton,M.C.G.")
                    print("  Use --list-teams to see available teams")
                    print("  Use --list-venues to see available venues")
                    continue
                elif user_input.lower().startswith('teams'):
                    predictor.list_teams()
                    continue
                elif user_input.lower().startswith('venues'):
                    predictor.list_venues()
                    continue
                
                # Parse input
                parts = user_input.split(',')
                if len(parts) != 3:
                    print("Invalid format. Use: home_team,away_team,venue")
                    continue
                
                home_team, away_team, venue = [p.strip() for p in parts]
                matches.append((home_team, away_team, venue))
                print(f"Added: {home_team} vs {away_team} at {venue}")
                
            except KeyboardInterrupt:
                print("\\nExiting...")
                break
        
        if matches:
            predictor.predict_round(matches)
        
        return
    
    # Default behavior - show usage
    print("\\nUsage examples:")
    print("  --list-teams          List available teams")
    print("  --list-venues         List available venues")
    print("  --suggest-round       Suggest Round 20 matches")
    print("  --interactive         Interactive mode to enter matches")
    print("\\nFor single match prediction:")
    print("  python3 scripts/predict_custom_match.py <home_team> <away_team> <venue>")

if __name__ == "__main__":
    main()