"""Main data processing pipeline."""

import subprocess
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.transformers.player_transformer import PlayerTransformer
from src.data_processing.transformers.match_transformer import MatchTransformer
from src.data_processing.transformers.lineup_transformer import LineupTransformer
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer
from config import Settings

PROJECT_ROOT = Path(__file__).parent.parent.parent


class DataPipeline:
    """Orchestrate the complete data processing pipeline."""
    
    def __init__(self):
        self.settings = Settings()
        self.settings.ensure_directories()
        
        self.player_transformer = PlayerTransformer()
        self.match_transformer = MatchTransformer()
        self.lineup_transformer = LineupTransformer()
        self.feature_engineer = TeamFeatureEngineer()

    def run_base_transformations(self):
        """Run player, match, lineup, and FW merge stages only."""
        print("\n=== Starting Base Data Processing Pipeline ===\n", flush=True)

        print("Step 1: Processing player data...", flush=True)
        pldf = self.player_transformer.transform()
        print(f"✓ Processed {len(pldf)} player records", flush=True)

        print("\nStep 2: Processing match data...", flush=True)
        mdf, ydf = self.match_transformer.transform()
        print(f"✓ Processed {len(mdf)} matches", flush=True)
        print(f"✓ Generated {len(ydf)} outcome records", flush=True)

        print("\nStep 3: Processing lineup data...", flush=True)
        ldf = self.lineup_transformer.transform()
        print(f"✓ Processed {len(ldf)} lineup records", flush=True)

        print("\nStep 3b: Merging FootyWire stats into player data...", flush=True)
        merge_script = PROJECT_ROOT / "scripts" / "merge_fw_raw.py"
        result = subprocess.run(
            [sys.executable, str(merge_script), "--write"],
            capture_output=False
        )
        if result.returncode != 0:
            print("Warning: merge_fw_raw.py returned non-zero exit code — continuing anyway", flush=True)
        else:
            print("\nStep 3c: Recomputing rolling features on patched player data...", flush=True)
            import pandas as pd
            pldf_patched = pd.read_parquet(
                self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet"
            )
            pldf_patched = self.player_transformer.add_features(pldf_patched, use_lag=True)
            pldf_patched.to_parquet(
                self.settings.PROCESSED_VERSION_DIR / "pldf_processed.parquet",
                engine=self.settings.PARQUET_ENGINE
            )
            pldf = pldf_patched
            print(f"✓ Rolling features recomputed ({len(pldf)} rows)", flush=True)

        return {
            'pldf': pldf,
            'mdf': mdf,
            'ydf': ydf,
            'ldf': ldf,
        }

    def run_feature_engineering(self):
        """Regenerate xdf only from already-processed intermediate tables."""
        print("\n=== Starting Feature-Only Processing ===\n", flush=True)
        print("Step 4: Engineering features...", flush=True)
        xdf = self.feature_engineer.engineer_features()
        print(f"✓ Generated {len(xdf)} feature records", flush=True)
        return {'xdf': xdf}
    
    def run_transformations(self):
        """Run all data transformations in sequence."""
        print("\n=== Starting Data Processing Pipeline ===\n", flush=True)
        base_data = self.run_base_transformations()
        feature_data = self.run_feature_engineering()
        pldf = base_data['pldf']
        mdf = base_data['mdf']
        ydf = base_data['ydf']
        ldf = base_data['ldf']
        xdf = feature_data['xdf']

        print("\n=== Pipeline Complete ===", flush=True)
        print(f"\nProcessed data saved to: {self.settings.PROCESSED_VERSION_DIR}", flush=True)

        # Print summary statistics
        print("\nData Summary:", flush=True)
        print(f"- Players: {pldf['player_name'].nunique()}", flush=True)
        print(f"- Years: {pldf['year'].min()} - {pldf['year'].max()}", flush=True)
        print(f"- Matches: {len(mdf)}", flush=True)
        print(f"- Feature dimensions: {xdf.shape}", flush=True)
        
        return {
            'pldf': pldf,
            'mdf': mdf,
            'ydf': ydf,
            'ldf': ldf,
            'xdf': xdf
        }
    
    def validate_output(self):
        """Validate the output data."""
        print("\nValidating output data...")
        
        # Check if all required files exist
        required_files = [
            "pldf_processed.parquet",
            "mdf_processed.parquet",
            "ydf.parquet",
            "ldf_processed.parquet",
            "xdf.parquet",
            "rid_map.json",
            "mid_map.json",
            "match_team_lookup.json",
            "round_match_team_lookup.json"
        ]
        
        all_exist = True
        for filename in required_files:
            filepath = self.settings.PROCESSED_VERSION_DIR / filename
            if not filepath.exists():
                print(f"✗ Missing: {filename}")
                all_exist = False
            else:
                print(f"✓ Found: {filename}")
        
        return all_exist


if __name__ == "__main__":
    pipeline = DataPipeline()
    
    # Run the pipeline
    data = pipeline.run_transformations()
    
    # Validate output
    if pipeline.validate_output():
        print("\n✓ All output files created successfully!")
    else:
        print("\n✗ Some output files are missing!")