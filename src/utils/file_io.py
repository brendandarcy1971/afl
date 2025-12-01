"""Centralized file I/O operations for AFL Data Analysis."""

import json
import joblib
from pathlib import Path
from typing import Any, Optional
from datetime import datetime


class FileIO:
    """Centralized file I/O operations."""

    @staticmethod
    def save_json(data: Any, path: Path, verbose: bool = True, indent: int = 2) -> None:
        """
        Save data to JSON file.

        Args:
            data: Data to save (must be JSON serializable)
            path: Path to save file
            verbose: If True, print confirmation message
            indent: JSON indentation level

        Example:
            FileIO.save_json({'accuracy': 0.65}, Path('metrics.json'))
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(data, f, indent=indent)

        if verbose:
            print(f"✅ Saved JSON to: {path}")

    @staticmethod
    def load_json(path: Path, verbose: bool = True) -> Optional[Any]:
        """
        Load data from JSON file.

        Args:
            path: Path to JSON file
            verbose: If True, print messages

        Returns:
            Loaded data, or None if file not found

        Example:
            metrics = FileIO.load_json(Path('metrics.json'))
        """
        path = Path(path)

        if not path.exists():
            if verbose:
                print(f"⚠️  JSON file not found: {path}")
            return None

        try:
            with open(path, 'r') as f:
                data = json.load(f)
            if verbose:
                print(f"✅ Loaded JSON from: {path}")
            return data
        except Exception as e:
            if verbose:
                print(f"❌ Error loading JSON: {e}")
            return None

    @staticmethod
    def save_model(model: Any, path: Path, verbose: bool = True) -> None:
        """
        Save model using joblib.

        Args:
            model: Model object to save
            path: Path to save file
            verbose: If True, print confirmation message

        Example:
            FileIO.save_model(trained_model, Path('model.pkl'))
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, path)

        if verbose:
            print(f"✅ Model saved to: {path}")

    @staticmethod
    def load_model(path: Path, verbose: bool = True) -> Optional[Any]:
        """
        Load model using joblib.

        Args:
            path: Path to model file
            verbose: If True, print messages

        Returns:
            Loaded model, or None if file not found

        Example:
            model = FileIO.load_model(Path('model.pkl'))
        """
        path = Path(path)

        if not path.exists():
            if verbose:
                print(f"⚠️  Model file not found: {path}")
            return None

        try:
            model = joblib.load(path)
            if verbose:
                print(f"✅ Loaded model from: {path}")
            return model
        except Exception as e:
            if verbose:
                print(f"❌ Error loading model: {e}")
            return None

    @staticmethod
    def save_report(
        content: str,
        path: Path,
        timestamp: bool = False,
        verbose: bool = True
    ) -> Path:
        """
        Save report to file with optional timestamp.

        Args:
            content: Report content string
            path: Path to save file
            timestamp: If True, append timestamp to filename
            verbose: If True, print confirmation message

        Returns:
            Actual path where file was saved

        Example:
            FileIO.save_report(report_text, Path('report.txt'), timestamp=True)
            # Saves to report_20231130_123456.txt
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if timestamp:
            stem = path.stem
            suffix = path.suffix
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = path.parent / f"{stem}_{ts}{suffix}"

        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)

        if verbose:
            print(f"✅ Report saved to: {path}")

        return path

    @staticmethod
    def load_report(path: Path, verbose: bool = True) -> Optional[str]:
        """
        Load report from file.

        Args:
            path: Path to report file
            verbose: If True, print messages

        Returns:
            Report content as string, or None if file not found

        Example:
            content = FileIO.load_report(Path('report.txt'))
        """
        path = Path(path)

        if not path.exists():
            if verbose:
                print(f"⚠️  Report file not found: {path}")
            return None

        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            if verbose:
                print(f"✅ Loaded report from: {path}")
            return content
        except Exception as e:
            if verbose:
                print(f"❌ Error loading report: {e}")
            return None

    @staticmethod
    def save_artifact(obj: Any, path: Path, verbose: bool = True) -> None:
        """
        Save any pickleable object using joblib (generic method).

        Args:
            obj: Object to save
            path: Path to save file
            verbose: If True, print confirmation message

        Example:
            FileIO.save_artifact(scaler, Path('scaler.pkl'))
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(obj, path)

        if verbose:
            artifact_name = path.stem
            print(f"✅ Saved {artifact_name} to: {path}")

    @staticmethod
    def load_artifact(path: Path, verbose: bool = True) -> Optional[Any]:
        """
        Load any pickleable object using joblib (generic method).

        Args:
            path: Path to artifact file
            verbose: If True, print messages

        Returns:
            Loaded object, or None if file not found

        Example:
            scaler = FileIO.load_artifact(Path('scaler.pkl'))
        """
        path = Path(path)

        if not path.exists():
            if verbose:
                artifact_name = path.stem
                print(f"⚠️  {artifact_name} not found: {path}")
            return None

        try:
            obj = joblib.load(path)
            if verbose:
                artifact_name = path.stem
                print(f"✅ Loaded {artifact_name} from: {path}")
            return obj
        except Exception as e:
            if verbose:
                artifact_name = path.stem
                print(f"❌ Error loading {artifact_name}: {e}")
            return None


# Convenience functions for common operations
def save_training_artifacts(
    model: Any,
    imputer: Any,
    feature_bins: Any,
    scaler: Optional[Any],
    save_dir: Path,
    verbose: bool = True
) -> None:
    """
    Save all training artifacts in one call.

    Args:
        model: Trained model
        imputer: Fitted imputer
        feature_bins: Calculated feature bins
        scaler: Fitted scaler (optional)
        save_dir: Directory to save artifacts
        verbose: If True, print messages

    Example:
        save_training_artifacts(
            model, imputer, feature_bins, scaler,
            Path('data/processed/v1/')
        )
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    FileIO.save_model(model, save_dir / 'model.pkl', verbose=verbose)
    FileIO.save_artifact(imputer, save_dir / 'imputer.pkl', verbose=verbose)
    FileIO.save_artifact(feature_bins, save_dir / 'feature_bins.pkl', verbose=verbose)

    if scaler is not None:
        FileIO.save_artifact(scaler, save_dir / 'scaler.pkl', verbose=verbose)


def load_training_artifacts(
    load_dir: Path,
    load_scaler: bool = True,
    verbose: bool = True
) -> dict:
    """
    Load all training artifacts in one call.

    Args:
        load_dir: Directory containing artifacts
        load_scaler: Whether to load scaler
        verbose: If True, print messages

    Returns:
        Dictionary with loaded artifacts

    Example:
        artifacts = load_training_artifacts(Path('data/processed/v1/'))
        model = artifacts['model']
        imputer = artifacts['imputer']
    """
    load_dir = Path(load_dir)

    artifacts = {
        'model': FileIO.load_model(load_dir / 'model.pkl', verbose=verbose),
        'imputer': FileIO.load_artifact(load_dir / 'imputer.pkl', verbose=verbose),
        'feature_bins': FileIO.load_artifact(load_dir / 'feature_bins.pkl', verbose=verbose),
    }

    if load_scaler:
        artifacts['scaler'] = FileIO.load_artifact(load_dir / 'scaler.pkl', verbose=verbose)

    return artifacts
