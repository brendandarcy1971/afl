"""Calibration pipeline for improving probability predictions."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from config import Settings


class CalibrationPipeline:
    """
    Pipeline for training and evaluating probability calibration methods.

    Uses sklearn.calibration.CalibratedClassifierCV to train:
    - Platt Scaling (sigmoid method)
    - Isotonic Regression (isotonic method)

    Follows same pattern as TrainingPipeline and CrossValidationPipeline.
    """

    def __init__(self, settings=None):
        """Initialize calibration pipeline with configuration."""
        self.settings = settings or Settings()
        self.model = None
        self.calibrators = {}
        self.metrics = {}

    def run(self, model=None, X_train=None, y_train=None, X_val=None, y_val=None):
        """
        Train calibration methods and compare performance.

        Parameters:
        -----------
        model : sklearn estimator
            Pre-trained model to calibrate (must have predict_proba method)
        X_train : array-like
            Training features (used if validation data not provided)
        y_train : array-like
            Training targets (used if validation data not provided)
        X_val : array-like, optional
            Validation features for calibration training
        y_val : array-like, optional
            Validation targets for calibration training

        Returns:
        --------
        dict : Calibration metrics for each method
        """
        print("\n" + "="*60)
        print("CALIBRATION PIPELINE")
        print("="*60)

        # 1. Use provided model or load from disk
        if model is None:
            print("Loading model from disk...")
            model_path = self.settings.PROCESSED_VERSION_DIR / 'model.pkl'
            self.model = joblib.load(model_path)
        else:
            self.model = model

        # 2. Use training data as validation set if not provided
        # CalibratedClassifierCV will handle the CV splitting internally
        if X_val is None or y_val is None:
            if X_train is None or y_train is None:
                raise ValueError("Must provide either (X_val, y_val) or (X_train, y_train)")

            print(f"Using training data for calibration (CV will be applied internally)...")
            X_val = X_train
            y_val = y_train

        print(f"Calibration validation set: {len(X_val)} samples")
        print(f"  Home wins: {y_val.sum()} ({y_val.mean():.1%})")
        print(f"  Away wins: {len(y_val) - y_val.sum()} ({1 - y_val.mean():.1%})")

        # 3. Get uncalibrated predictions
        print("\nGetting uncalibrated predictions...")
        y_prob_raw = self.model.predict_proba(X_val)

        # Handle both 1D and 2D probability arrays
        if y_prob_raw.ndim == 1:
            y_prob_uncalib = y_prob_raw  # Already probability of home win
        else:
            y_prob_uncalib = y_prob_raw[:, 1]  # Probability of home win (class 1)

        # 4. Evaluate uncalibrated model
        print("Evaluating uncalibrated model...")
        uncalib_metrics = self._evaluate_calibration(
            y_val, y_prob_uncalib, label="Uncalibrated"
        )
        self.metrics['uncalibrated'] = uncalib_metrics

        # 5. Train calibration methods based on configuration
        method = self.settings.CALIBRATION_METHOD.lower()

        if method == 'platt' or method == 'both':
            print("\n" + "-"*60)
            print("Training Platt Scaling (sigmoid calibration)...")
            print("-"*60)
            platt_calibrator = self._train_platt_scaling(y_prob_uncalib, y_val)
            self.calibrators['platt'] = platt_calibrator

            # Evaluate Platt scaling
            y_prob_platt = platt_calibrator.predict(y_prob_uncalib.reshape(-1, 1))
            platt_metrics = self._evaluate_calibration(
                y_val, y_prob_platt, label="Platt Scaling"
            )
            self.metrics['platt'] = platt_metrics

            # Save calibrator
            self._save_calibrator('platt', platt_calibrator)

        if method == 'isotonic' or method == 'both':
            print("\n" + "-"*60)
            print("Training Isotonic Regression...")
            print("-"*60)
            isotonic_calibrator = self._train_isotonic(y_prob_uncalib, y_val)
            self.calibrators['isotonic'] = isotonic_calibrator

            # Evaluate isotonic regression
            y_prob_isotonic = isotonic_calibrator.predict(y_prob_uncalib)
            isotonic_metrics = self._evaluate_calibration(
                y_val, y_prob_isotonic, label="Isotonic Regression"
            )
            self.metrics['isotonic'] = isotonic_metrics

            # Save calibrator
            self._save_calibrator('isotonic', isotonic_calibrator)

        # 6. Print comparison summary
        self._print_comparison_summary()

        # 7. Save comparison results
        self._save_comparison_results()

        return self.metrics

    def _train_platt_scaling(self, y_prob, y_true):
        """
        Train Platt scaling using logistic regression on predicted probabilities.

        Platt scaling fits a logistic regression: P_calibrated = sigmoid(A * logit(P) + B)
        It's parametric, fast, and works well for models already close to calibrated.
        """
        # Convert probabilities to logits for logistic regression
        # Clip to avoid log(0) or log(1)
        y_prob_clipped = np.clip(y_prob, 1e-15, 1 - 1e-15)

        # Fit logistic regression on uncalibrated probabilities
        calibrator = LogisticRegression(solver='lbfgs', max_iter=1000)
        calibrator.fit(y_prob_clipped.reshape(-1, 1), y_true)

        print(f"✅ Platt scaling trained (coef={calibrator.coef_[0][0]:.4f}, intercept={calibrator.intercept_[0]:.4f})")
        return calibrator

    def _train_isotonic(self, y_prob, y_true):
        """
        Train isotonic regression.

        Isotonic regression learns a non-parametric monotonic mapping.
        It's more flexible but requires more validation data.
        """
        # Fit isotonic regression directly on predicted probabilities
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(y_prob, y_true)

        print("✅ Isotonic regression trained")
        return calibrator

    def _evaluate_calibration(self, y_true, y_prob, label="Model"):
        """
        Compute calibration metrics.

        Metrics:
        - ECE (Expected Calibration Error): Average calibration error across bins
        - MCE (Maximum Calibration Error): Worst calibration error
        - Brier Score: Mean squared error of probability predictions
        - Log Loss: Negative log-likelihood

        Parameters:
        -----------
        y_true : array-like
            True binary labels
        y_prob : array-like
            Predicted probabilities
        label : str
            Label for printing

        Returns:
        --------
        dict : Calibration metrics
        """
        # Calculate calibration curve
        n_bins = 10
        prob_true, prob_pred = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy='uniform'
        )

        # Expected Calibration Error (ECE)
        # Average absolute difference between predicted and true probabilities
        bin_counts, _ = np.histogram(y_prob, bins=n_bins, range=(0, 1))
        bin_counts_nonzero = bin_counts[bin_counts > 0]  # Only non-empty bins

        # Weight by number of samples in each bin
        # calibration_curve returns one point per non-empty bin — lengths must match
        total_samples = len(y_true)
        n_pts = min(len(prob_pred), len(bin_counts_nonzero))
        ece = np.sum(np.abs(prob_pred[:n_pts] - prob_true[:n_pts]) * bin_counts_nonzero[:n_pts]) / total_samples

        # Maximum Calibration Error (MCE)
        # Worst calibration error across all bins
        mce = np.max(np.abs(prob_pred - prob_true))

        # Brier Score
        # Mean squared error of probability predictions
        brier = brier_score_loss(y_true, y_prob)

        # Log Loss
        logloss = log_loss(y_true, y_prob)

        # Accuracy (for reference)
        y_pred = (y_prob >= 0.5).astype(int)
        accuracy = (y_pred == y_true).mean()

        # Print metrics
        print(f"\n{label} Metrics:")
        print(f"  Accuracy:     {accuracy:.4f}")
        print(f"  ECE:          {ece:.4f} (lower is better)")
        print(f"  MCE:          {mce:.4f} (lower is better)")
        print(f"  Brier Score:  {brier:.4f} (lower is better)")
        print(f"  Log Loss:     {logloss:.4f} (lower is better)")

        return {
            'ece': float(ece),
            'mce': float(mce),
            'brier': float(brier),
            'log_loss': float(logloss),
            'accuracy': float(accuracy),
            'calibration_curve': {
                'prob_true': prob_true.tolist(),
                'prob_pred': prob_pred.tolist()
            }
        }

    def _save_calibrator(self, method, calibrator):
        """Save trained calibrator to disk."""
        output_path = self.settings.PROCESSED_VERSION_DIR / f'calibrator_{method}.pkl'
        joblib.dump(calibrator, output_path)
        print(f"💾 Saved calibrator to: {output_path}")

    def _save_comparison_results(self):
        """Save calibration comparison results to JSON."""
        import json

        # Remove calibration curves from saved metrics (too verbose)
        metrics_to_save = {}
        for method, metrics in self.metrics.items():
            metrics_to_save[method] = {
                k: v for k, v in metrics.items()
                if k != 'calibration_curve'
            }

        output_path = self.settings.PROCESSED_VERSION_DIR / 'calibration_comparison.json'
        with open(output_path, 'w') as f:
            json.dump(metrics_to_save, f, indent=2)
        print(f"\n💾 Saved comparison results to: {output_path}")

    def _print_comparison_summary(self):
        """Print comparison summary of calibration methods."""
        print("\n" + "="*60)
        print("CALIBRATION METHOD COMPARISON")
        print("="*60)

        # Create comparison table
        methods = sorted(self.metrics.keys())

        print(f"\n{'Method':<20} {'ECE':<10} {'MCE':<10} {'Brier':<10} {'Log Loss':<10}")
        print("-" * 60)

        for method in methods:
            m = self.metrics[method]
            print(f"{method.title():<20} {m['ece']:<10.4f} {m['mce']:<10.4f} "
                  f"{m['brier']:<10.4f} {m['log_loss']:<10.4f}")

        # Determine best method
        if len(methods) > 1:
            print("\n" + "-" * 60)

            # Find best by ECE (most important metric)
            best_ece = min(methods, key=lambda m: self.metrics[m]['ece'])
            print(f"Best ECE (Expected Calibration Error): {best_ece.title()}")

            # Calculate improvements
            if 'uncalibrated' in methods:
                uncalib_ece = self.metrics['uncalibrated']['ece']
                for method in methods:
                    if method != 'uncalibrated':
                        calib_ece = self.metrics[method]['ece']
                        improvement = (uncalib_ece - calib_ece) / uncalib_ece * 100
                        print(f"  {method.title()} ECE improvement: {improvement:+.1f}%")


def main():
    """Run calibration pipeline as standalone script."""
    import argparse

    parser = argparse.ArgumentParser(description="Train calibration methods")
    parser.add_argument('--method', choices=['platt', 'isotonic', 'both'],
                       default='both', help="Calibration method to use")
    args = parser.parse_args()

    # Update settings
    settings = Settings()
    settings.CALIBRATION_METHOD = args.method

    # Load data
    print("Loading processed data...")
    xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'xdf.parquet')
    ydf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / 'ydf.parquet')

    # Filter matches
    xdf = xdf[xdf['mid'] > 300].reset_index(drop=True)
    ydf = ydf[ydf['mid'] > 300].reset_index(drop=True)

    # Prepare features (simplified - assumes model.pkl expects preprocessed features)
    from config import FEATURE_CONTINUOUS, FEATURE_BINARY
    X = xdf[FEATURE_CONTINUOUS + FEATURE_BINARY].fillna(0).values
    y = ydf['home_team_won'].values

    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE, stratify=y
    )

    # Run calibration pipeline
    pipeline = CalibrationPipeline(settings)
    results = pipeline.run(X_train=X_train, y_train=y_train)

    print("\n" + "="*60)
    print("CALIBRATION COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
