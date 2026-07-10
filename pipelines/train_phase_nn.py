"""Training pipeline for Phase NN model.

Reuses existing data loading, feature preparation, and calibration utilities.
Writes artifacts to data/processed/v2/ (separate from logistic model v1).
"""

import sys
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from config.columns import PHASE_FEATURES
from src.models.phase_nn import PhaseNN
from src.models.model_utils import ModelEvaluator
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from src.utils.file_io import FileIO, save_training_artifacts
from scripts.utils.calibration_pipeline import CalibrationPipeline


def build_phase_feature_indices(feature_cols: list, phase_features: dict) -> dict:
    """Map phase feature names to their column indices in the prepared feature matrix.

    The prepared feature matrix may have different column ordering or additional
    OHE-expanded columns. This maps each phase's net features to their indices.

    Args:
        feature_cols: list of column names in the prepared X matrix
        phase_features: dict from PHASE_FEATURES (phase → list of net feature names)

    Returns:
        dict mapping phase name → list of integer column indices
    """
    col_index = {col: i for i, col in enumerate(feature_cols)}
    indices = {}
    for phase, features in phase_features.items():
        phase_indices = []
        for feat in features:
            # Feature preparator may bin features into ordinal-encoded single columns
            # Look for exact match first, then binned variant
            if feat in col_index:
                phase_indices.append(col_index[feat])
            else:
                # Try binned column name (FeaturePreparator renames to feat_binned or similar)
                candidates = [c for c in col_index if c.startswith(feat)]
                phase_indices.extend([col_index[c] for c in candidates])
        if not phase_indices:
            print(f"  WARNING: No columns found for phase '{phase}' features: {features}")
        indices[phase] = phase_indices
    return indices


def load_margin_targets(settings: Settings, y: pd.DataFrame) -> np.ndarray:
    """Load actual match margins aligned to the y dataframe by mid."""
    data_loader = DataLoader(settings=settings)
    data = data_loader.load_processed_data(include=['mdf'], verbose=False)
    mdf = data['mdf']

    # Compute margin: team_1 score minus team_2 score (team_1 is home by convention)
    mdf['actual_margin'] = (
        mdf['team_1_final_goals'] * 6 + mdf['team_1_final_behinds']
        - mdf['team_2_final_goals'] * 6 - mdf['team_2_final_behinds']
    )

    merged = y[['mid']].merge(mdf[['mid', 'actual_margin']], on='mid', how='left')
    margins = merged['actual_margin'].fillna(0).values.astype(np.float32)
    return margins


def run(run_cv: bool = False):
    print("\n=== Phase NN Training Pipeline ===\n")

    settings = Settings()

    # Ensure v2 output directory exists
    v2_dir = settings.PHASE_MODEL_DIR
    v2_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data (reuses existing DataLoader) ---
    data_loader = DataLoader(settings=settings)
    data = data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=True)
    x = data['xdf']
    y = data['ydf']

    # Same filter as logistic pipeline
    x = x[x['mid'] > 300].copy()
    y = y[y['mid'] > 300].copy()
    merged = x.merge(y[['mid', 'home_team_won']], on='mid', how='inner')
    x = merged.drop('home_team_won', axis=1).reset_index(drop=True)
    y = merged[['mid', 'home_team_won']].reset_index(drop=True)
    print(f"X shape: {x.shape}, Y shape: {y.shape}")

    # --- Prepare features (nn_mode=True: impute + StandardScaler, skip ordinal binning) ---
    # Save artifacts to v2/ so the prediction pipeline can load them independently
    feature_preparator = FeaturePreparator(settings=settings)
    X = feature_preparator.prepare_features(x, fit=True, nn_mode=True)
    feature_cols = list(X.columns)
    print(f"Prepared feature matrix: {X.shape}")

    # Save preprocessing artifacts to v2/
    transformers = feature_preparator.get_transformers()
    save_training_artifacts(
        model=None,
        imputer=transformers['imputer'],
        feature_bins=transformers['feature_bins'],
        scaler=transformers['scaler'],
        save_dir=v2_dir,
        verbose=True
    )
    # Also save feature column list so prediction pipeline can reconstruct indices
    FileIO.save_json(feature_cols, v2_dir / 'feature_cols.json', verbose=True)

    # --- Load margin targets ---
    y_array = y['home_team_won'].fillna(False).astype(int).values
    y_margin = load_margin_targets(settings, y)
    print(f"Margins range: {y_margin.min():.0f} to {y_margin.max():.0f}")

    # Normalise margins to unit std so Gaussian NLL and BCE losses are comparable.
    # The model outputs normalised margin; we denormalise at inference time.
    margin_std = float(np.std(y_margin)) or 1.0
    margin_mean = float(np.mean(y_margin))
    y_margin_norm = ((y_margin - margin_mean) / margin_std).astype(np.float32)
    print(f"Margin normalisation: mean={margin_mean:.2f}, std={margin_std:.2f}")

    # --- Same train/test split as logistic model ---
    X_arr = X.values.astype(np.float32)
    (X_train, X_test,
     y_train, y_test,
     m_train_norm, m_test_norm,
     m_train_raw, m_test_raw,
     idx_train, idx_test) = train_test_split(
        X_arr, y_array, y_margin_norm, y_margin, X.index,
        test_size=settings.TEST_SIZE,
        stratify=y_array,
        random_state=settings.RANDOM_STATE
    )
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # --- Build phase feature index map ---
    phase_indices = build_phase_feature_indices(feature_cols, PHASE_FEATURES)
    print("Phase feature indices:")
    for phase, idxs in phase_indices.items():
        print(f"  {phase}: {len(idxs)} features → indices {idxs}")

    # Save phase indices for prediction pipeline
    FileIO.save_json(
        {k: v for k, v in phase_indices.items()},
        v2_dir / 'phase_feature_indices.json',
        verbose=True
    )

    # --- Instantiate and train PhaseNN ---
    model = PhaseNN(
        phase_feature_indices=phase_indices,
        hidden_dim=settings.PHASE_NN_HIDDEN_DIM,
        dropout=settings.PHASE_NN_DROPOUT,
        n_layers=settings.PHASE_NN_N_LAYERS,
        fusion_dim=settings.PHASE_NN_FUSION_DIM,
    )

    print("\nTraining PhaseNN...")
    model.fit(
        X_train=X_train,
        y_train=y_train,
        y_margin_train=m_train_norm,
        X_val=X_test,
        y_val=y_test,
        max_epochs=settings.PHASE_NN_MAX_EPOCHS,
        lr=settings.PHASE_NN_LR,
        weight_decay=settings.PHASE_NN_WEIGHT_DECAY,
        bce_lambda=settings.PHASE_NN_BCE_LAMBDA,
        early_stopping_patience=settings.PHASE_NN_EARLY_STOPPING_PATIENCE,
    )

    # --- Evaluate ---
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(model, X_test, y_test, X_train, y_train)

    # Margin MAE — denormalise model outputs back to real points
    pred_margin_norm, pred_sigma_norm = model.predict_margin_sigma(X_test)
    pred_margin = pred_margin_norm * margin_std + margin_mean
    pred_sigma = pred_sigma_norm * margin_std  # sigma scales with the same factor
    margin_mae = float(np.mean(np.abs(pred_margin - m_test_raw)))
    margin_rmse = float(np.sqrt(np.mean((pred_margin - m_test_raw) ** 2)))
    avg_sigma = float(np.mean(pred_sigma))
    metrics['margin_mae'] = round(margin_mae, 2)
    metrics['margin_rmse'] = round(margin_rmse, 2)
    metrics['avg_predicted_sigma'] = round(avg_sigma, 2)
    metrics['margin_mean'] = round(margin_mean, 4)
    metrics['margin_std'] = round(margin_std, 4)

    print(f"\n=== Phase NN Results ===")
    print(f"  Test accuracy:   {metrics.get('test_accuracy', 0):.4f}")
    print(f"  Test log loss:   {metrics.get('test_log_loss', 0):.4f}")
    print(f"  Margin MAE:      {margin_mae:.2f} pts")
    print(f"  Margin RMSE:     {margin_rmse:.2f} pts")
    print(f"  Avg sigma:       {avg_sigma:.2f} pts")

    # --- Calibration (reuses CalibrationPipeline) ---
    print("\nRunning calibration...")
    calib_pipeline = CalibrationPipeline(settings)
    calib_results = calib_pipeline.run(
        model=model,
        X_train=X_train,
        y_train=y_train
    )
    metrics['calibration'] = calib_results

    # Save calibrator to v2/
    calib_src = settings.PROCESSED_VERSION_DIR / f"calibrator_{settings.CALIBRATION_METHOD}.pkl"
    calib_dst = v2_dir / f"calibrator_{settings.CALIBRATION_METHOD}.pkl"
    if calib_src.exists():
        import shutil
        shutil.copy(calib_src, calib_dst)
        print(f"  Copied calibrator to {calib_dst}")

    # --- Save model ---
    model_path = v2_dir / 'phase_model.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'phase_feature_indices': phase_indices,
        'hidden_dim': settings.PHASE_NN_HIDDEN_DIM,
        'dropout': settings.PHASE_NN_DROPOUT,
        'n_layers': settings.PHASE_NN_N_LAYERS,
        'fusion_dim': settings.PHASE_NN_FUSION_DIM,
        'feature_cols': feature_cols,
        'margin_mean': margin_mean,
        'margin_std': margin_std,
    }, model_path)
    print(f"  Saved model → {model_path}")

    metrics_path = v2_dir / 'phase_model_metrics.json'
    FileIO.save_json(metrics, metrics_path, verbose=True)

    print("\n=== Phase NN Training Complete ===")
    return model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cv', action='store_true', help='Skip cross-validation')
    args = parser.parse_args()
    run(run_cv=not args.no_cv)
