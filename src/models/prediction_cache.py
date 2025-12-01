"""Centralized prediction cache for consistent predictions across train/test/web."""

import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split

from config import Settings
from src.utils.file_io import FileIO
from src.utils.feature_preparation import FeaturePreparator


class PredictionCache:
    """
    Centralized prediction generation and caching.

    Ensures all consumers (training, reporting, web) use identical predictions
    by generating once and caching to disk.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.cache_path = self.settings.PROCESSED_VERSION_DIR / "all_predictions.parquet"

    def generate_and_cache_predictions(
        self,
        model,
        xdf: pd.DataFrame,
        ydf: pd.DataFrame,
        X_prepared: pd.DataFrame,
        test_indices: pd.Index
    ) -> pd.DataFrame:
        """
        Generate predictions for ALL matches and cache to disk.

        Called during training to create single source of truth.

        Args:
            model: Trained model pipeline
            xdf: Raw feature dataframe with 'mid' column
            ydf: Target dataframe with 'mid' and 'home_team_won'
            X_prepared: Prepared feature matrix (same order as xdf after filtering)
            test_indices: Indices that belong to test set

        Returns:
            DataFrame with columns: mid, y_true, y_pred, y_prob, split
        """
        print("\nGenerating and caching predictions for all matches...")

        # Generate predictions for all prepared features
        y_pred = model.predict(X_prepared.values)
        y_proba_raw = model.predict_proba(X_prepared.values)

        # Handle both 1D and 2D probability arrays
        if len(y_proba_raw.shape) == 2:
            y_proba = y_proba_raw[:, 1]  # Probability of home win (class 1)
        else:
            y_proba = y_proba_raw

        # Get match IDs (must align with X_prepared after filtering)
        # X_prepared has been filtered for mid > 300, so use same filter
        filtered_xdf = xdf[xdf['mid'] > 300].reset_index(drop=True)
        match_ids = filtered_xdf['mid'].values

        # Get ground truth
        merged = filtered_xdf[['mid']].merge(
            ydf[['mid', 'home_team_won']],
            on='mid',
            how='left'
        )
        y_true = merged['home_team_won'].fillna(False).astype(int).values

        # Determine train/test split
        split = ['train'] * len(match_ids)
        for idx in test_indices:
            split[idx] = 'test'

        # Create predictions dataframe
        predictions_df = pd.DataFrame({
            'mid': match_ids,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_proba,
            'split': split
        })

        # Cache to disk
        predictions_df.to_parquet(self.cache_path, engine=self.settings.PARQUET_ENGINE)
        print(f"✅ Cached predictions to {self.cache_path}")
        print(f"   Train: {sum(predictions_df['split'] == 'train')} matches")
        print(f"   Test:  {sum(predictions_df['split'] == 'test')} matches")

        return predictions_df

    def load_cached_predictions(self, split: Optional[str] = None) -> pd.DataFrame:
        """
        Load cached predictions from disk.

        Args:
            split: Optional filter for 'train', 'test', or None for all

        Returns:
            DataFrame with cached predictions
        """
        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Prediction cache not found at {self.cache_path}. "
                "Run training first to generate predictions."
            )

        predictions = pd.read_parquet(self.cache_path)

        if split is not None:
            predictions = predictions[predictions['split'] == split].copy()

        return predictions

    def regenerate_if_needed(self) -> bool:
        """
        Check if predictions need regeneration.

        Returns:
            True if cache exists and is valid, False if needs regeneration
        """
        if not self.cache_path.exists():
            return False

        # Check if model is newer than cache
        model_path = self.settings.PROCESSED_VERSION_DIR / "model.pkl"
        if not model_path.exists():
            return False

        model_mtime = model_path.stat().st_mtime
        cache_mtime = self.cache_path.stat().st_mtime

        if model_mtime > cache_mtime:
            print("⚠️  Model is newer than prediction cache")
            return False

        return True
