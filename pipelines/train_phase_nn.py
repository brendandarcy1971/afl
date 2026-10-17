"""Training pipeline for Phase NN model.

Reuses existing data loading, feature preparation, and calibration utilities.
Writes artifacts to data/processed/<PHASE_MODEL_VERSION>/ (separate from logistic model v1).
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
from config.columns import get_phase_features
from src.models.phase_nn import PhaseNN
from src.models.model_utils import ModelEvaluator
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from src.utils.file_io import FileIO, save_training_artifacts
from scripts.utils.calibration_pipeline import CalibrationPipeline
from scripts.utils.phase_signal_feature_builder import (
    SignalFeatureConfig,
    build_phase_signal_features,
)


def _load_phase_model_checkpoint(ckpt_path: Path, device: str = 'cpu'):
    if not ckpt_path.exists():
        return None
    return torch.load(ckpt_path, map_location=device)


def _build_cc_interaction_feature(
    baseline_model: PhaseNN,
    X_train: np.ndarray,
    X_test: np.ndarray,
    threshold_scale: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build 3-state chance/context interaction feature from baseline phase scores.

    +1 when chance/context are both above train high threshold.
    -1 when chance/context are both below train low threshold.
     0 otherwise.
    """
    train_scores = baseline_model.phase_scores_numpy(X_train)
    test_scores = baseline_model.phase_scores_numpy(X_test)

    c_train = train_scores['chance']
    x_train = train_scores['context']

    chance_mean, chance_std = float(np.mean(c_train)), float(np.std(c_train))
    context_mean, context_std = float(np.mean(x_train)), float(np.std(x_train))

    chance_high = chance_mean + threshold_scale * chance_std
    chance_low = chance_mean - threshold_scale * chance_std
    context_high = context_mean + threshold_scale * context_std
    context_low = context_mean - threshold_scale * context_std

    def to_interaction(chance_scores: np.ndarray, context_scores: np.ndarray) -> np.ndarray:
        high = (chance_scores > chance_high) & (context_scores > context_high)
        low = (chance_scores < chance_low) & (context_scores < context_low)
        out = np.zeros(len(chance_scores), dtype=np.float32)
        out[high] = 1.0
        out[low] = -1.0
        return out

    train_feature = to_interaction(c_train, x_train)
    test_feature = to_interaction(test_scores['chance'], test_scores['context'])

    metadata = {
        'threshold_scale': threshold_scale,
        'chance': {
            'mean': chance_mean,
            'std': chance_std,
            'low_threshold': float(chance_low),
            'high_threshold': float(chance_high),
        },
        'context': {
            'mean': context_mean,
            'std': context_std,
            'low_threshold': float(context_low),
            'high_threshold': float(context_high),
        },
        'train_counts': {
            'plus_one': int(np.sum(train_feature == 1.0)),
            'minus_one': int(np.sum(train_feature == -1.0)),
            'zero': int(np.sum(train_feature == 0.0)),
        },
        'test_counts': {
            'plus_one': int(np.sum(test_feature == 1.0)),
            'minus_one': int(np.sum(test_feature == -1.0)),
            'zero': int(np.sum(test_feature == 0.0)),
        },
    }

    return train_feature, test_feature, metadata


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


def run(
    run_cv: bool = False,
    use_cc_interaction: bool = False,
    use_phase_signal_features: bool = False,
    phase_signal_scale: float = 0.5,
    phase_signal_min_matches: int = 30,
    phase_feature_profile: str = 'new',
    interaction_baseline_version: str | None = None,
    phase_model_version: str | None = None,
    hidden_dim: int = 24,
    n_layers: int = 3,
    fusion_dim: int = 24,
    max_epochs: int = 300,
    early_stopping_patience: int = 30,
):
    print("\n=== Phase NN Training Pipeline ===\n")

    settings = Settings()
    settings.PHASE_NN_HIDDEN_DIM = hidden_dim
    settings.PHASE_NN_N_LAYERS = n_layers
    settings.PHASE_NN_FUSION_DIM = fusion_dim
    settings.PHASE_NN_MAX_EPOCHS = max_epochs
    settings.PHASE_NN_EARLY_STOPPING_PATIENCE = early_stopping_patience
    if phase_model_version:
        settings.PHASE_MODEL_VERSION = str(phase_model_version)
        settings.PHASE_MODEL_DIR = settings.PROCESSED_DATA_DIR / settings.PHASE_MODEL_VERSION

    # Ensure phase-model output directory exists (versioned via settings)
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
    # Save artifacts to phase model dir so prediction pipeline can load them independently
    feature_preparator = FeaturePreparator(settings=settings)
    X = feature_preparator.prepare_features(x, fit=True, nn_mode=True)
    feature_cols = list(X.columns)
    print(f"Prepared feature matrix: {X.shape}")

    # Save preprocessing artifacts to phase model dir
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
    phase_features = get_phase_features(phase_feature_profile)
    phase_indices = build_phase_feature_indices(feature_cols, phase_features)
    print("Phase feature indices:")
    for phase, idxs in phase_indices.items():
        print(f"  {phase}: {len(idxs)} features → indices {idxs}")

    # Save phase indices for prediction pipeline
    FileIO.save_json(
        {k: v for k, v in phase_indices.items()},
        v2_dir / 'phase_feature_indices.json',
        verbose=True
    )

    interaction_metadata = None
    signal_feature_metadata = None
    if use_cc_interaction:
        print("\nBuilding hard-coded chance/context interaction feature (0.5 SD)...")
        ckpt_path = v2_dir / 'phase_model.pt'
        if interaction_baseline_version:
            ckpt_path = settings.PROCESSED_DATA_DIR / interaction_baseline_version / 'phase_model.pt'
        baseline_ckpt = _load_phase_model_checkpoint(ckpt_path)
        if baseline_ckpt is None:
            print(f"  WARNING: Baseline checkpoint not found at {ckpt_path}; skipping interaction feature.")
        else:
            baseline_model = PhaseNN(
                phase_feature_indices=baseline_ckpt['phase_feature_indices'],
                hidden_dim=baseline_ckpt['hidden_dim'],
                dropout=baseline_ckpt['dropout'],
                n_layers=baseline_ckpt['n_layers'],
                fusion_dim=baseline_ckpt['fusion_dim'],
            )
            baseline_model.load_state_dict(baseline_ckpt['model_state_dict'])
            baseline_model.eval()

            interaction_train, interaction_test, interaction_metadata = _build_cc_interaction_feature(
                baseline_model,
                X_train,
                X_test,
                threshold_scale=0.5,
            )

            X_train = np.hstack([X_train, interaction_train.reshape(-1, 1)]).astype(np.float32)
            X_test = np.hstack([X_test, interaction_test.reshape(-1, 1)]).astype(np.float32)
            feature_cols.append('phase_cc_interaction_0p5sd')

            # Route this interaction through the context phase sub-network.
            phase_indices = {k: list(v) for k, v in phase_indices.items()}
            phase_indices['context'].append(X_train.shape[1] - 1)

            FileIO.save_json(
                {k: v for k, v in phase_indices.items()},
                v2_dir / 'phase_feature_indices.json',
                verbose=True
            )
            FileIO.save_json(feature_cols, v2_dir / 'feature_cols.json', verbose=True)

            print("  Added feature: phase_cc_interaction_0p5sd")
            print(
                "  Train counts (+1/-1/0): "
                f"{interaction_metadata['train_counts']['plus_one']}/"
                f"{interaction_metadata['train_counts']['minus_one']}/"
                f"{interaction_metadata['train_counts']['zero']}"
            )
            print(
                "  Test counts (+1/-1/0): "
                f"{interaction_metadata['test_counts']['plus_one']}/"
                f"{interaction_metadata['test_counts']['minus_one']}/"
                f"{interaction_metadata['test_counts']['zero']}"
            )

    if use_phase_signal_features:
        print("\nBuilding train-derived high-signal phase combo features...")
        ckpt_path = v2_dir / 'phase_model.pt'
        if interaction_baseline_version:
            ckpt_path = settings.PROCESSED_DATA_DIR / interaction_baseline_version / 'phase_model.pt'
        baseline_ckpt = _load_phase_model_checkpoint(ckpt_path)
        if baseline_ckpt is None:
            print(f"  WARNING: Baseline checkpoint not found at {ckpt_path}; skipping signal features.")
        else:
            baseline_model = PhaseNN(
                phase_feature_indices=baseline_ckpt['phase_feature_indices'],
                hidden_dim=baseline_ckpt['hidden_dim'],
                dropout=baseline_ckpt['dropout'],
                n_layers=baseline_ckpt['n_layers'],
                fusion_dim=baseline_ckpt['fusion_dim'],
            )
            baseline_model.load_state_dict(baseline_ckpt['model_state_dict'])
            baseline_model.eval()

            train_scores = baseline_model.phase_scores_numpy(X_train)
            test_scores = baseline_model.phase_scores_numpy(X_test)
            signal_cfg = SignalFeatureConfig(
                threshold_scale=phase_signal_scale,
                min_matches=phase_signal_min_matches,
                h_min_home_win_rate=80.0,
                a_max_home_win_rate=30.0,
            )
            signal_result = build_phase_signal_features(
                scores_train=train_scores,
                y_train=y_train,
                scores_test=test_scores,
                cfg=signal_cfg,
            )

            if signal_result.train_features.shape[1] > 0:
                X_train = np.hstack([X_train, signal_result.train_features]).astype(np.float32)
                X_test = np.hstack([X_test, signal_result.test_features]).astype(np.float32)

                start_idx = X_train.shape[1] - signal_result.train_features.shape[1]
                feature_cols.extend(signal_result.feature_names)

                # Route discovered signal features through context subnet.
                phase_indices = {k: list(v) for k, v in phase_indices.items()}
                phase_indices['context'].extend(
                    list(range(start_idx, start_idx + signal_result.train_features.shape[1]))
                )

                FileIO.save_json(
                    {k: v for k, v in phase_indices.items()},
                    v2_dir / 'phase_feature_indices.json',
                    verbose=True
                )
                FileIO.save_json(feature_cols, v2_dir / 'feature_cols.json', verbose=True)

                signal_feature_metadata = signal_result.metadata
                print(f"  Added {signal_result.train_features.shape[1]} signal features")
                print(f"  H combos selected: {len(signal_result.metadata['selected_h_combos'])}")
                print(f"  A combos selected: {len(signal_result.metadata['selected_a_combos'])}")
            else:
                signal_feature_metadata = signal_result.metadata
                print("  No signal features met selection criteria for this run")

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

    # Margin metrics — denormalise model outputs back to real points
    pred_margin_train_norm, pred_sigma_train_norm = model.predict_margin_sigma(X_train)
    pred_margin_train = pred_margin_train_norm * margin_std + margin_mean
    pred_sigma_train = pred_sigma_train_norm * margin_std
    margin_errors_train = pred_margin_train - m_train_raw
    train_margin_mae = float(np.mean(np.abs(margin_errors_train)))
    train_margin_med_ae = float(np.median(np.abs(margin_errors_train)))
    train_margin_rmse = float(np.sqrt(np.mean(margin_errors_train ** 2)))

    pred_margin_norm, pred_sigma_norm = model.predict_margin_sigma(X_test)
    pred_margin = pred_margin_norm * margin_std + margin_mean
    pred_sigma = pred_sigma_norm * margin_std  # sigma scales with the same factor
    margin_errors = pred_margin - m_test_raw
    margin_mae = float(np.mean(np.abs(margin_errors)))
    margin_med_ae = float(np.median(np.abs(margin_errors)))
    margin_rmse = float(np.sqrt(np.mean(margin_errors ** 2)))
    avg_sigma = float(np.mean(pred_sigma))

    metrics['train_margin_mae'] = round(train_margin_mae, 2)
    metrics['train_margin_med_ae'] = round(train_margin_med_ae, 2)
    metrics['train_margin_rmse'] = round(train_margin_rmse, 2)
    metrics['margin_mae'] = round(margin_mae, 2)
    metrics['margin_med_ae'] = round(margin_med_ae, 2)
    metrics['margin_rmse'] = round(margin_rmse, 2)
    metrics['avg_predicted_sigma'] = round(avg_sigma, 2)
    metrics['margin_mean'] = round(margin_mean, 4)
    metrics['margin_std'] = round(margin_std, 4)
    if interaction_metadata is not None:
        metrics['phase_cc_interaction_0p5sd'] = interaction_metadata
    if signal_feature_metadata is not None:
        metrics['phase_signal_features'] = signal_feature_metadata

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

    # Save calibrator to phase model dir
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
        'phase_features': phase_features,
        'phase_feature_profile': phase_feature_profile,
        'use_cc_interaction': bool(use_cc_interaction and interaction_metadata is not None),
        'interaction_baseline_version': interaction_baseline_version,
        'use_phase_signal_features': bool(use_phase_signal_features),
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
    metrics['phase_feature_profile'] = phase_feature_profile
    metrics['use_cc_interaction'] = bool(use_cc_interaction and interaction_metadata is not None)
    if interaction_baseline_version:
        metrics['interaction_baseline_version'] = interaction_baseline_version
    FileIO.save_json(metrics, metrics_path, verbose=True)

    run_cfg = {
        'phase_model_version': settings.PHASE_MODEL_VERSION,
        'phase_feature_profile': phase_feature_profile,
        'use_cc_interaction': bool(use_cc_interaction and interaction_metadata is not None),
        'interaction_baseline_version': interaction_baseline_version,
        'use_phase_signal_features': bool(use_phase_signal_features),
        'phase_signal_scale': phase_signal_scale,
        'phase_signal_min_matches': phase_signal_min_matches,
    }
    FileIO.save_json(run_cfg, v2_dir / 'phase_model_run_config.json', verbose=True)

    print("\n=== Phase NN Training Complete ===")
    return model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cv', action='store_true', help='Skip cross-validation')
    parser.add_argument(
        '--use-cc-interaction',
        action='store_true',
        help='Add hard-coded chance/context interaction feature (+1/-1/0) using train 0.5 SD thresholds from baseline phase scores.'
    )
    parser.add_argument(
        '--use-phase-signal-features',
        action='store_true',
        help='Add train-derived high-signal phase combo features (H>=80 percent / A<=30 percent with minimum match support).'
    )
    parser.add_argument(
        '--phase-signal-scale',
        type=float,
        default=0.5,
        help='Threshold scale k for mean±k*SD when deriving signal combo bits from phase scores (default: 0.5).'
    )
    parser.add_argument(
        '--phase-signal-min-matches',
        type=int,
        default=30,
        help='Minimum train matches required for a combo to become a feature (default: 30).'
    )
    parser.add_argument(
        '--phase-feature-profile',
        choices=['legacy', 'new', 'home_context_test', 'context_momentum', 'context_momentum_pruned', 'context_momentum_meld', 'v13_hybrid'],
        default='v13_hybrid',
        help='Phase feature mapping profile to use: legacy (v2/v3), new (v4/v5), home_context_test (explicit home context + pressure routing test), context_momentum (six-phase brief-aligned grouping), context_momentum_pruned (redundancy-reduced six-phase grouping), context_momentum_meld (v4 signal mix + corrected six-phase routing), or v13_hybrid (hybrid Elo-style team-strength stream + six-phase network).'
    )
    parser.add_argument(
        '--interaction-baseline-version',
        type=str,
        default=None,
        help='Optional phase model version to load baseline checkpoint from when deriving interaction/signal features.'
    )
    parser.add_argument(
        '--phase-model-version',
        type=str,
        default=None,
        help='Optional output version directory for this phase-model run (e.g. v6). Defaults to settings.PHASE_MODEL_VERSION.'
    )
    parser.add_argument(
        '--hidden-dim',
        type=int,
        default=24,
        help='Hidden width for each phase subnet (default: 24).'
    )
    parser.add_argument(
        '--n-layers',
        type=int,
        default=3,
        help='Hidden layers per phase subnet (default: 3).'
    )
    parser.add_argument(
        '--fusion-dim',
        type=int,
        default=24,
        help='Hidden width of the fusion head (default: 24).'
    )
    parser.add_argument(
        '--max-epochs',
        type=int,
        default=300,
        help='Maximum training epochs before early stopping (default: 300).'
    )
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        default=30,
        help='Validation patience before stopping (default: 30).'
    )
    args = parser.parse_args()
    run(
        run_cv=not args.no_cv,
        use_cc_interaction=args.use_cc_interaction,
        use_phase_signal_features=args.use_phase_signal_features,
        phase_signal_scale=args.phase_signal_scale,
        phase_signal_min_matches=args.phase_signal_min_matches,
        phase_feature_profile=args.phase_feature_profile,
        interaction_baseline_version=args.interaction_baseline_version,
        phase_model_version=args.phase_model_version,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        fusion_dim=args.fusion_dim,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
    )
