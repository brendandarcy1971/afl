#!/usr/bin/env python3
"""
Quick test for prediction features using existing processed data.
"""

import sys
import pandas as pd
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import Settings, needs_travel

def quick_test():
    """Quick test of prediction logic."""
    settings = Settings()
    
    # Load existing processed data
    print("Loading existing processed data...")
    pldf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet")
    mdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "mdf_processed.parquet")
    
    print(f"Player data shape: {pldf.shape}")
    print(f"Match data shape: {mdf.shape}")
    print(f"Latest round in data: {pldf['rid'].max()}")
    
    # Test team stats aggregation
    latest_round = pldf['rid'].max()
    team_stats = (
        pldf[pldf['rid'] == latest_round]
        .groupby('team')[['fantasy6', 'disposal6', 'inexperience']]
        .sum()
        .reset_index()
    )
    
    print(f"\nTeam stats for round {latest_round}:")
    print(f"Teams available: {len(team_stats)}")
    print("Sample teams:", team_stats['team'].head().tolist())
    
    # Test travel calculation
    test_matches = [
        ("Richmond", "Carlton", "M.C.G."),
        ("Adelaide", "Port Adelaide", "Adelaide Oval"),
        ("Fremantle", "West Coast", "Perth Stadium")
    ]
    
    print("\nTravel calculation test:")
    for home, away, venue in test_matches:
        travel = 1 if needs_travel.get(away, {}).get(venue, False) else 0
        print(f"{away} @ {venue}: travel = {travel}")

if __name__ == "__main__":
    quick_test()