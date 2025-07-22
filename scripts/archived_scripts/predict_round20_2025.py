#!/usr/bin/env python3
"""
Predict AFL Round 20 2025 - All 9 matches
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

def predict_round20():
    """Predict Round 20 2025 fixture."""
    
    print("🏈 AFL ROUND 20 2025 PREDICTIONS")
    print("=" * 60)
    print("July 17-20, 2025")
    print()
    
    # Round 20 fixture (using exact team names from data)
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
    
    try:
        from scripts.predict_custom_match import CustomMatchPredictor
        
        predictor = CustomMatchPredictor()
        results = []
        
        for i, (home_team, away_team, venue, time) in enumerate(matches):
            print(f"🏟️  Match {i+1}: {home_team} vs {away_team}")
            print(f"   📍 {venue} - {time}")
            
            result = predictor.predict_match(home_team, away_team, venue)
            
            if result:
                results.append(result)
                print(f"   🏆 Prediction: {result['predicted_winner']} ({result['confidence']:.1%})")
            else:
                print("   ❌ Prediction failed")
            
            print("-" * 50)
        
        # Summary
        if results:
            print("\n📊 ROUND 20 SUMMARY")
            print("=" * 40)
            for result in results:
                print(f"{result['predicted_winner']} to beat {result['away_team'] if result['predicted_winner'] == result['home_team'] else result['home_team']} ({result['confidence']:.1%})")
        
        return results
        
    except ImportError as e:
        print(f"❌ Dependencies missing: {e}")
        print("\n📦 Install required packages:")
        print("pip install pandas scikit-learn joblib")
        print("\n🔧 Then run individual predictions:")
        
        for home_team, away_team, venue, time in matches:
            print(f"python3 scripts/predict_custom_match.py '{home_team}' '{away_team}' '{venue}'")
        
        return None
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    predict_round20()