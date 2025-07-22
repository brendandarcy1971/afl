#!/usr/bin/env python3
"""
Script to run the comprehensive AFL prediction pipeline.
Generates formatted summaries and deep dive analysis for specified rounds.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
from typing import List, Tuple
from pipelines.prediction_pipeline import PredictionPipeline

def get_round_20_matches() -> List[Tuple[str, str, str, str]]:
    """Get Round 20 2025 fixture."""
    return [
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

def get_sample_round_21_matches() -> List[Tuple[str, str, str, str]]:
    """Get sample Round 21 fixture."""
    return [
        ("Richmond", "Carlton", "M.C.G.", "Friday Jul 25, 7:30pm"),
        ("Geelong", "Collingwood", "M.C.G.", "Saturday Jul 26, 2:30pm"),
        ("Adelaide", "Port Adelaide", "Adelaide Oval", "Saturday Jul 26, 7:10pm"),
        ("Brisbane Lions", "Sydney", "Gabba", "Saturday Jul 26, 7:30pm"),
        ("Fremantle", "West Coast", "Perth Stadium", "Sunday Jul 27, 2:20pm"),
        ("Melbourne", "Western Bulldogs", "M.C.G.", "Sunday Jul 27, 3:20pm"),
        ("Essendon", "Hawthorn", "M.C.G.", "Sunday Jul 27, 4:40pm"),
        ("Gold Coast", "North Melbourne", "Carrara", "Sunday Jul 27, 4:40pm"),
        ("St Kilda", "Greater Western Sydney", "Docklands", "Sunday Jul 27, 7:20pm")
    ]

def run_round_analysis(pipeline: PredictionPipeline, matches: List[Tuple[str, str, str, str]], 
                      round_name: str, save_files: bool = True, show_deep_dive: bool = False):
    """Run complete analysis for a round."""
    print(f"\n🏈 {round_name} Analysis")
    print("=" * 60)
    print("Generating predictions...")
    
    # Get predictions
    predictions = pipeline.predict_round(matches)
    
    if not predictions:
        print("❌ No predictions could be generated.")
        return
    
    # Generate and display summary
    summary = pipeline.generate_prediction_summary(predictions, round_name)
    print("\n" + summary)
    
    if save_files:
        # Save summary
        summary_file = pipeline.save_analysis_to_file(summary, f"{round_name.lower().replace(' ', '_')}_summary")
        print(f"\n📁 Summary saved to: {summary_file}")
    
    if show_deep_dive:
        print(f"\n🔍 DEEP DIVE ANALYSIS")
        print("=" * 60)
        
        # Generate deep dive for all matches
        all_deep_dives = []
        for i, prediction in enumerate(predictions):
            print(f"\nGenerating deep dive for match {i+1}/{len(predictions)}: {prediction.home_team} vs {prediction.away_team}")
            deep_dive = pipeline.generate_deep_dive_analysis(prediction)
            all_deep_dives.append(deep_dive)
            
            # Show first match deep dive in console
            if i == 0:
                print("\n" + deep_dive)
        
        if save_files:
            # Save all deep dives to one file
            combined_deep_dive = "\n\n".join(all_deep_dives)
            deep_dive_file = pipeline.save_analysis_to_file(combined_deep_dive, f"{round_name.lower().replace(' ', '_')}_deep_dive")
            print(f"\n📁 Deep dive analysis saved to: {deep_dive_file}")
    
    return predictions

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="Run AFL Prediction Pipeline")
    parser.add_argument("--round", choices=["20", "21"], default="20", 
                       help="Round to analyze (default: 20)")
    parser.add_argument("--deep-dive", action="store_true", 
                       help="Generate deep dive analysis for all matches")
    parser.add_argument("--no-save", action="store_true", 
                       help="Don't save analysis files")
    parser.add_argument("--compare-rounds", action="store_true",
                       help="Compare multiple rounds")
    parser.add_argument("--summary-only", action="store_true",
                       help="Show only summary (no deep dive)")
    parser.add_argument("--verbose", action="store_true",
                       help="Show detailed calculation steps")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = PredictionPipeline()
    
    if args.compare_rounds:
        # Compare Round 20 and Round 21
        print("🔄 COMPARING ROUNDS")
        print("=" * 60)
        
        round_20_matches = get_round_20_matches()
        round_21_matches = get_sample_round_21_matches()
        
        r20_predictions = run_round_analysis(pipeline, round_20_matches, "Round 20 2025", 
                                           save_files=not args.no_save, show_deep_dive=False)
        r21_predictions = run_round_analysis(pipeline, round_21_matches, "Round 21 2025", 
                                           save_files=not args.no_save, show_deep_dive=False)
        
        if r20_predictions and r21_predictions:
            print("\n📊 ROUND COMPARISON")
            print("=" * 40)
            
            r20_avg_confidence = sum(p.confidence for p in r20_predictions) / len(r20_predictions)
            r21_avg_confidence = sum(p.confidence for p in r21_predictions) / len(r21_predictions)
            
            r20_home_wins = sum(1 for p in r20_predictions if p.predicted_winner == p.home_team)
            r21_home_wins = sum(1 for p in r21_predictions if p.predicted_winner == p.home_team)
            
            print(f"Round 20 - Average Confidence: {r20_avg_confidence:.1%}")
            print(f"Round 21 - Average Confidence: {r21_avg_confidence:.1%}")
            print(f"Round 20 - Home Wins: {r20_home_wins}/{len(r20_predictions)} ({r20_home_wins/len(r20_predictions):.1%})")
            print(f"Round 21 - Home Wins: {r21_home_wins}/{len(r21_predictions)} ({r21_home_wins/len(r21_predictions):.1%})")
        
        return
    
    # Single round analysis
    if args.round == "20":
        matches = get_round_20_matches()
        round_name = "Round 20 2025"
    else:
        matches = get_sample_round_21_matches()
        round_name = "Round 21 2025"
    
    show_deep_dive = args.deep_dive and not args.summary_only
    
    predictions = run_round_analysis(pipeline, matches, round_name, 
                                   save_files=not args.no_save, 
                                   show_deep_dive=show_deep_dive)
    
    if predictions:
        print(f"\n✅ Analysis complete for {round_name}")
        print(f"📈 {len(predictions)} matches analyzed")
        
        if not args.no_save:
            print(f"📁 Reports saved to: reports/")

if __name__ == "__main__":
    main()