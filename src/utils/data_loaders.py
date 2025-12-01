"""Centralized data loading utilities for AFL Data Analysis."""

import pandas as pd
import joblib
import json
from pathlib import Path
from typing import Dict, List, Optional, Any

from config import Settings


class DataLoader:
    """Centralized data loading utilities."""

    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize DataLoader.

        Args:
            settings: Settings object. If None, creates new Settings instance.
        """
        self.settings = settings or Settings()

    def load_processed_data(self, include: Optional[List[str]] = None, verbose: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Load processed data files.

        Args:
            include: List of data types to load ['xdf', 'ydf', 'pldf', 'mdf', 'xldf']
                    If None, loads all available.
            verbose: If True, print loading messages.

        Returns:
            Dictionary with data type as key and DataFrame as value.

        Example:
            loader = DataLoader()
            data = loader.load_processed_data(['xdf', 'ydf'])
            xdf = data['xdf']
            ydf = data['ydf']
        """
        if include is None:
            include = ['xdf', 'ydf', 'pldf', 'mdf', 'xldf']

        data = {}
        file_map = {
            'xdf': 'xdf.parquet',
            'ydf': 'ydf.parquet',
            'pldf': 'pldf_processed.parquet',
            'mdf': 'mdf_processed.parquet',
            'xldf': 'xldf.parquet'
        }

        for data_type in include:
            if data_type not in file_map:
                if verbose:
                    print(f"⚠️  Unknown data type: {data_type}")
                continue

            file_path = self.settings.PROCESSED_VERSION_DIR / file_map[data_type]

            if not file_path.exists():
                if verbose:
                    print(f"⚠️  File not found: {file_path}")
                continue

            try:
                data[data_type] = pd.read_parquet(file_path)
                if verbose:
                    print(f"✅ Loaded {data_type}: {len(data[data_type]):,} rows")
            except Exception as e:
                if verbose:
                    print(f"❌ Error loading {data_type}: {e}")

        return data

    def load_model_artifacts(
        self,
        include: Optional[List[str]] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Load model and preprocessors.

        Args:
            include: List of artifacts to load:
                    ['model', 'imputer', 'scaler', 'feature_bins', 'calibrator']
                    If None, loads all available.
            verbose: If True, print loading messages.

        Returns:
            Dictionary with artifact name as key and loaded object as value.

        Example:
            loader = DataLoader()
            artifacts = loader.load_model_artifacts(['model', 'imputer'])
            model = artifacts['model']
            imputer = artifacts['imputer']
        """
        if include is None:
            include = ['model', 'imputer', 'scaler', 'feature_bins', 'calibrator']

        artifacts = {}

        # Define artifact files
        artifact_files = {
            'model': 'model.pkl',
            'imputer': 'imputer.pkl',
            'scaler': 'scaler.pkl',
            'feature_bins': 'feature_bins.pkl',
        }

        # Load joblib artifacts
        for artifact_name in include:
            if artifact_name == 'calibrator':
                # Special handling for calibrator (method-specific)
                calibrator = self._load_calibrator(verbose)
                if calibrator is not None:
                    artifacts['calibrator'] = calibrator
                continue

            if artifact_name not in artifact_files:
                if verbose:
                    print(f"⚠️  Unknown artifact type: {artifact_name}")
                continue

            file_path = self.settings.PROCESSED_VERSION_DIR / artifact_files[artifact_name]

            if not file_path.exists():
                if verbose:
                    print(f"⚠️  Artifact not found: {artifact_name} ({file_path})")
                continue

            try:
                artifacts[artifact_name] = joblib.load(file_path)
                if verbose:
                    print(f"✅ Loaded {artifact_name}")
            except Exception as e:
                if verbose:
                    print(f"❌ Error loading {artifact_name}: {e}")

        return artifacts

    def _load_calibrator(self, verbose: bool = True) -> Optional[Any]:
        """Load calibrator based on settings."""
        if not self.settings.ENABLE_CALIBRATION:
            return None

        method = self.settings.CALIBRATION_METHOD
        calib_path = self.settings.PROCESSED_VERSION_DIR / f'calibrator_{method}.pkl'

        if not calib_path.exists():
            if verbose:
                print(f"⚠️  Calibrator ({method}) not found: {calib_path}")
            return None

        try:
            calibrator = joblib.load(calib_path)
            if verbose:
                print(f"✅ Loaded calibrator ({method})")
            return calibrator
        except Exception as e:
            if verbose:
                print(f"❌ Error loading calibrator: {e}")
            return None

    def load_test_predictions(self, verbose: bool = True) -> Optional[Dict[str, Any]]:
        """
        Load test predictions from JSON file.

        Args:
            verbose: If True, print loading messages.

        Returns:
            Dictionary with predictions data, or None if not found.
        """
        pred_path = self.settings.PROCESSED_VERSION_DIR / 'test_predictions.json'

        if not pred_path.exists():
            if verbose:
                print(f"⚠️  Test predictions not found: {pred_path}")
            return None

        try:
            with open(pred_path, 'r') as f:
                predictions = json.load(f)
            if verbose:
                print(f"✅ Loaded test predictions")
            return predictions
        except Exception as e:
            if verbose:
                print(f"❌ Error loading test predictions: {e}")
            return None

    def load_hyperparameter_results(self, verbose: bool = True) -> Optional[Dict[str, Any]]:
        """
        Load hyperparameter tuning results.

        Args:
            verbose: If True, print loading messages.

        Returns:
            Dictionary with tuning results, or None if not found.
        """
        results_path = self.settings.PROCESSED_VERSION_DIR / 'hyperparameter_tuning_results.json'

        if not results_path.exists():
            if verbose:
                print(f"⚠️  Hyperparameter results not found: {results_path}")
            return None

        try:
            with open(results_path, 'r') as f:
                results = json.load(f)
            if verbose:
                print(f"✅ Loaded hyperparameter tuning results")
            return results
        except Exception as e:
            if verbose:
                print(f"❌ Error loading hyperparameter results: {e}")
            return None

    def load_model_metrics(self, verbose: bool = True) -> Optional[Dict[str, Any]]:
        """
        Load model training metrics.

        Args:
            verbose: If True, print loading messages.

        Returns:
            Dictionary with metrics, or None if not found.
        """
        metrics_path = self.settings.PROCESSED_VERSION_DIR / 'model_metrics.json'

        if not metrics_path.exists():
            if verbose:
                print(f"⚠️  Model metrics not found: {metrics_path}")
            return None

        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            if verbose:
                print(f"✅ Loaded model metrics")
            return metrics
        except Exception as e:
            if verbose:
                print(f"❌ Error loading model metrics: {e}")
            return None


# Convenience function for quick loading
def load_all_data(verbose: bool = True) -> Dict[str, Any]:
    """
    Load all processed data and model artifacts.

    Args:
        verbose: If True, print loading messages.

    Returns:
        Dictionary with all loaded data and artifacts.

    Example:
        data = load_all_data()
        xdf = data['xdf']
        model = data['model']
    """
    loader = DataLoader()

    result = {}

    # Load processed data
    processed_data = loader.load_processed_data(verbose=verbose)
    result.update(processed_data)

    # Load model artifacts
    artifacts = loader.load_model_artifacts(verbose=verbose)
    result.update(artifacts)

    # Load additional files
    test_preds = loader.load_test_predictions(verbose=verbose)
    if test_preds is not None:
        result['test_predictions'] = test_preds

    metrics = loader.load_model_metrics(verbose=verbose)
    if metrics is not None:
        result['metrics'] = metrics

    return result
