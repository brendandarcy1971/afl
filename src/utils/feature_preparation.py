"""Unified feature preparation for training and prediction."""

import warnings
import pandas as pd
import numpy as np

try:
    pd.set_option('future.no_silent_downcasting', True)
except Exception:
    # Pandas version in this environment does not expose that option.
    pass
from typing import Optional, Dict, Any
from sklearn.preprocessing import StandardScaler

from config import Settings, FEATURE_CONTINUOUS, FEATURE_BINARY, FEATURE_ZSCORE


class FeaturePreparator:
    """
    Unified feature preparation for training and prediction.

    Ensures identical feature transformations between training and prediction
    to prevent train/test skew.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        scaler: Optional[StandardScaler] = None,
        feature_bins: Optional[Dict[str, np.ndarray]] = None,
        imputer: Optional[Any] = None
    ):
        """
        Initialize FeaturePreparator.

        Args:
            settings: Settings object. If None, creates new instance.
            scaler: Pre-fitted StandardScaler. If None and fit=True, creates new.
            feature_bins: Pre-calculated feature bins dict. If None and fit=True, calculates.
            imputer: Pre-fitted imputer. If None and fit=True, creates new.
        """
        self.settings = settings or Settings()
        self.scaler = scaler
        self.feature_bins = feature_bins if feature_bins is not None else {}
        self.imputer = imputer

    def prepare_features(self, x: pd.DataFrame, fit: bool = False, nn_mode: bool = False) -> pd.DataFrame:
        """
        Prepare features with flexible continuous/binned configuration.

        Args:
            x: Input DataFrame with raw features
            fit: If True, fit transformers (training mode).
                 If False, use pre-fitted transformers (prediction mode).
            nn_mode: If True, skip quantile binning and apply StandardScaler to all
                     continuous features. Used for neural network pipelines that need
                     real-valued inputs, not ordinal-encoded integers.

        Returns:
            Preprocessed feature matrix ready for model input.

        Example:
            # Training (logistic)
            preparator = FeaturePreparator()
            X_train = preparator.prepare_features(x_train, fit=True)

            # Training (NN)
            preparator = FeaturePreparator()
            X_train = preparator.prepare_features(x_train, fit=True, nn_mode=True)

            # Prediction
            preparator = FeaturePreparator(scaler=saved_scaler, feature_bins=saved_bins)
            X_pred = preparator.prepare_features(x_pred, fit=False)
        """
        # Extract all continuous and binary features (including z-scores if enabled)
        continuous_cols = FEATURE_CONTINUOUS.copy()
        if self.settings.USE_ZSCORE_FEATURES:
            continuous_cols += FEATURE_ZSCORE

        # Ensure binary features exist in all pipelines.
        x = x.copy()
        if 'home_team_dummy' not in x.columns:
            x['home_team_dummy'] = 1
        if 'away_team_travel' not in x.columns:
            x['away_team_travel'] = 0

        # Apply mean imputation to continuous features
        if fit:
            x_cont = x[continuous_cols]
            x_bin = x[FEATURE_BINARY].fillna(0).astype(int)
            from sklearn.impute import SimpleImputer
            self.imputer = SimpleImputer(strategy='mean')
            x_cont_values = self.imputer.fit_transform(x_cont)
        else:
            if self.imputer is None:
                raise ValueError("Imputer must be provided when fit=False")
            # Use the imputer's own feature list — decouples prediction from the global
            # FEATURE_CONTINUOUS config so adding new features doesn't break saved imputers.
            if hasattr(self.imputer, 'feature_names_in_'):
                continuous_cols = list(self.imputer.feature_names_in_)
            x_cont = x.reindex(columns=continuous_cols, fill_value=0.0)
            x_bin = x[FEATURE_BINARY].fillna(0).astype(int)
            x_cont_values = self.imputer.transform(x_cont)

        x_cont_imputed = pd.DataFrame(
            x_cont_values,
            columns=continuous_cols,
            index=x_cont.index
        )

        feature_components = []

        if nn_mode:
            # NN path: impute + StandardScaler on all continuous features, add binary as-is
            if fit:
                self.scaler = StandardScaler()
                x_scaled = pd.DataFrame(
                    self.scaler.fit_transform(x_cont_imputed),
                    columns=continuous_cols,
                    index=x_cont_imputed.index
                )
            else:
                if self.scaler is None:
                    raise ValueError("Scaler must be provided when fit=False in nn_mode")
                x_scaled = pd.DataFrame(
                    self.scaler.transform(x_cont_imputed),
                    columns=continuous_cols,
                    index=x_cont_imputed.index
                )
            feature_components.append(x_scaled)
            feature_components.append(x_bin.astype(float))
        else:
            # Logistic path: split into continuous (scaled) + binned (ordinal) + binary
            continuous_features = self.settings.CONTINUOUS_FEATURES
            binned_features = self.settings.get_binned_features()

            # Process continuous features (keep as-is, optionally scale)
            if continuous_features:
                x_continuous = x_cont_imputed[continuous_features]

                if self.settings.SCALE_CONTINUOUS:
                    if fit:
                        self.scaler = StandardScaler()
                        x_continuous_scaled = pd.DataFrame(
                            self.scaler.fit_transform(x_continuous),
                            columns=continuous_features,
                            index=x_continuous.index
                        )
                        feature_components.append(x_continuous_scaled)
                    else:
                        if self.scaler is None:
                            raise ValueError("Scaler must be provided when fit=False and SCALE_CONTINUOUS=True")
                        x_continuous_scaled = pd.DataFrame(
                            self.scaler.transform(x_continuous),
                            columns=continuous_features,
                            index=x_continuous.index
                        )
                        feature_components.append(x_continuous_scaled)
                else:
                    feature_components.append(x_continuous)

            # Process binned features with ordinal encoding
            # Filter to cols available after imputation (imputer may not include all BINNED_FEATURES
            # if new features were added after the last training run).
            binned_features = [f for f in binned_features if f in x_cont_imputed.columns]
            if binned_features:
                x_to_bin = x_cont_imputed[binned_features]

                if self.settings.BINNING_METHOD == 'quantile':
                    X_binned_df = self._apply_quantile_binning(x_to_bin, fit=fit)
                    feature_components.append(X_binned_df)
                else:
                    # Use fixed bins (legacy)
                    X_binned_df = self._apply_fixed_binning(x_to_bin)
                    feature_components.append(X_binned_df)

            # Add binary features
            feature_components.append(x_bin)

        # Combine all feature types in the same order as training
        X = pd.concat(feature_components, axis=1)

        return X

    def _apply_quantile_binning(self, x_to_bin: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Apply quantile binning with ordinal encoding.

        Args:
            x_to_bin: DataFrame with features to bin
            fit: If True, calculate bins. If False, use pre-stored bins.

        Returns:
            DataFrame with binned features (ordinal encoded).
        """

        X_binned_df = x_to_bin.copy()

        for col in x_to_bin.columns:
            if fit:
                # Calculate quantile bins
                try:
                    _, bins = pd.qcut(
                        x_to_bin[col],
                        q=self.settings.N_QUANTILE_BINS,
                        retbins=True,
                        duplicates='drop'
                    )
                    self.feature_bins[col] = bins
                except Exception as e:
                    print(f"  ⚠️  Error binning {col}: {e}. Using default bins.")
                    bins = self.settings.CUSTOM_BINS
                    self.feature_bins[col] = bins
            else:
                # Use pre-calculated bins
                if col not in self.feature_bins:
                    raise ValueError(f"Bins for feature '{col}' not found. Must fit first.")
                bins = self.feature_bins[col]

            # Number of actual bins
            n_bins = len(bins) - 1

            # Create symmetric labels maintaining spacing from intended N_QUANTILE_BINS
            intended_bins = self.settings.N_QUANTILE_BINS
            intended_labels = list(range(-(intended_bins//2), (intended_bins//2) + 1))

            if n_bins == intended_bins:
                labels = intended_labels
            else:
                # Duplicates dropped, pick evenly spaced labels
                step = (len(intended_labels) - 1) / (n_bins - 1) if n_bins > 1 else 0
                indices = [int(round(i * step)) for i in range(n_bins)]
                labels = [intended_labels[idx] for idx in indices]

            if fit:
                print(f"  {col}: bins={[f'{b:.2f}' for b in bins]} ({n_bins} bins, labels={labels})")

            # Apply bins and ordinal encoding
            binned = pd.cut(X_binned_df[col], bins=bins, labels=labels, include_lowest=True)

            # Fill NaN values with 0 (neutral bin) before converting to int
            if 0 not in binned.cat.categories:
                binned = binned.cat.add_categories([0])
            X_binned_df[col] = binned.fillna(0).astype(int)

        if fit:
            print(f"Binned features with quantile ordinal encoding: {X_binned_df.shape}")

        return X_binned_df

    def _apply_fixed_binning(self, x_to_bin: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fixed binning with ordinal encoding (legacy method).

        Args:
            x_to_bin: DataFrame with features to bin

        Returns:
            DataFrame with binned features (ordinal encoded).
        """
        custom_bins = self.settings.CUSTOM_BINS
        bin_labels = self.settings.BIN_LABELS
        ordinal_map = self.settings.BIN_ORDINAL_MAP

        X_binned_df = x_to_bin.copy()

        for col in x_to_bin.columns:
            # Bin the feature
            binned = pd.cut(X_binned_df[col], bins=custom_bins, labels=bin_labels)
            # Map to ordinal values
            X_binned_df[col] = binned.map(ordinal_map)

        return X_binned_df

    def get_transformers(self) -> Dict[str, Any]:
        """
        Get all fitted transformers for saving/reuse.

        Returns:
            Dictionary with 'scaler', 'feature_bins', and 'imputer'.
        """
        return {
            'scaler': self.scaler,
            'feature_bins': self.feature_bins,
            'imputer': self.imputer
        }


# Convenience function for direct use
def prepare_features_for_training(x: pd.DataFrame, settings: Optional[Settings] = None) -> tuple:
    """
    Prepare features for training (fit transformers).

    Args:
        x: Raw feature DataFrame
        settings: Settings object

    Returns:
        Tuple of (prepared_features, preparator_with_fitted_transformers)

    Example:
        X_train, preparator = prepare_features_for_training(x_train)
        # Save preparator.get_transformers() for prediction
    """
    preparator = FeaturePreparator(settings=settings)
    X = preparator.prepare_features(x, fit=True)
    return X, preparator


def prepare_features_for_prediction(
    x: pd.DataFrame,
    scaler: Optional[StandardScaler],
    feature_bins: Dict[str, np.ndarray],
    imputer: Any,
    settings: Optional[Settings] = None
) -> pd.DataFrame:
    """
    Prepare features for prediction (use pre-fitted transformers).

    Args:
        x: Raw feature DataFrame
        scaler: Pre-fitted StandardScaler
        feature_bins: Pre-calculated feature bins
        imputer: Pre-fitted imputer
        settings: Settings object

    Returns:
        Prepared feature matrix

    Example:
        X_pred = prepare_features_for_prediction(
            x_pred, saved_scaler, saved_bins, saved_imputer
        )
    """
    preparator = FeaturePreparator(
        settings=settings,
        scaler=scaler,
        feature_bins=feature_bins,
        imputer=imputer
    )
    X = preparator.prepare_features(x, fit=False)
    return X
