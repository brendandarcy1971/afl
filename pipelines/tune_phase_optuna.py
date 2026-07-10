"""Bayesian hyperparameter search for Phase NN using Optuna.

Finds good configs in ~50 trials vs hundreds for grid search.
Uses 3-fold CV on the training set only; test set never touched.

Usage:
    python3 pipelines/tune_phase_optuna.py              # 50 trials
    python3 pipelines/tune_phase_optuna.py --trials 30  # faster
"""

import sys
import json
import argparse
import numpy as np
import torch
import optuna
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from config.columns import PHASE_FEATURES
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from pipelines.train_phase_nn import build_phase_feature_indices, load_margin_targets


N_FOLDS = 3
MAX_EPOCHS = 250
EARLY_STOPPING_PATIENCE = 20
BATCH_SIZE = 256
OBJECTIVE = 'log_loss'  # 'log_loss' or 'top_30_accuracy'


def load_data(settings):
    data_loader = DataLoader(settings=settings)
    data = data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=False)
    xdf, ydf = data['xdf'], data['ydf']

    xdf = xdf[xdf['mid'] > 300].copy()
    ydf = ydf[ydf['mid'] > 300].copy()
    merged = xdf.merge(ydf[['mid', 'home_team_won']], on='mid', how='inner')
    xdf = merged.drop('home_team_won', axis=1).reset_index(drop=True)
    ydf = merged[['mid', 'home_team_won']].reset_index(drop=True)

    fp = FeaturePreparator(settings=settings)
    X = fp.prepare_features(xdf, fit=True, nn_mode=True)
    feature_cols = list(X.columns)

    y_array = ydf['home_team_won'].fillna(False).astype(int).values
    y_margin = load_margin_targets(settings, ydf)
    margin_mean = float(np.mean(y_margin))
    margin_std = float(np.std(y_margin)) or 1.0
    y_margin_norm = ((y_margin - margin_mean) / margin_std).astype(np.float32)

    phase_indices = build_phase_feature_indices(feature_cols, PHASE_FEATURES)
    return X.values.astype(np.float32), y_array, y_margin_norm, phase_indices


def run_trial(trial, X, y, y_margin, phase_indices):
    cfg = {
        'hidden_dim':   trial.suggest_categorical('hidden_dim', [16, 32, 48]),
        'n_layers':     trial.suggest_int('n_layers', 1, 3),
        'fusion_dim':   trial.suggest_categorical('fusion_dim', [8, 16, 32]),
        'dropout':      trial.suggest_float('dropout', 0.05, 0.5),
        'lr':           trial.suggest_float('lr', 1e-4, 5e-3, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True),
        'bce_lambda':   trial.suggest_float('bce_lambda', 0.2, 0.8),
    }

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_losses = []

    for train_idx, val_idx in skf.split(X, y):
        model = PhaseNN(
            phase_feature_indices=phase_indices,
            hidden_dim=cfg['hidden_dim'],
            dropout=cfg['dropout'],
            n_layers=cfg['n_layers'],
            fusion_dim=cfg['fusion_dim'],
        )
        model.fit(
            X_train=X[train_idx],
            y_train=y[train_idx],
            y_margin_train=y_margin[train_idx],
            X_val=X[val_idx],
            y_val=y[val_idx],
            max_epochs=MAX_EPOCHS,
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
            bce_lambda=cfg['bce_lambda'],
            batch_size=BATCH_SIZE,
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            verbose=False,
        )

        model.eval()
        with torch.no_grad():
            wp = model.predict_proba(X[val_idx])
        wp = np.clip(wp, 1e-7, 1 - 1e-7)

        if OBJECTIVE == 'log_loss':
            score = float(-np.mean(y[val_idx] * np.log(wp) + (1 - y[val_idx]) * np.log(1 - wp)))
        else:
            # top_30_accuracy: accuracy on the 30% most confident predictions
            confidence = np.maximum(wp, 1 - wp)
            n_top = max(1, int(len(wp) * 0.30))
            top_idx = np.argsort(-confidence)[:n_top]
            acc = np.mean((wp[top_idx] >= 0.5).astype(int) == y[val_idx][top_idx])
            score = float(-acc)  # negate: Optuna minimises

        fold_losses.append(score)

        # Pruning: stop bad trials early after first fold
        trial.report(np.mean(fold_losses), step=len(fold_losses))
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return float(np.mean(fold_losses))


def run(n_trials=50, objective='log_loss'):
    global OBJECTIVE
    OBJECTIVE = objective
    print(f"\n=== Phase NN Optuna Search ({n_trials} trials, {N_FOLDS}-fold CV, objective={OBJECTIVE}) ===\n")
    settings = Settings()

    print("Loading data...")
    X, y, y_margin, phase_indices = load_data(settings)
    print(f"  {X.shape[0]} matches, {X.shape[1]} features\n")

    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )

    completed = [0]
    def callback(study, trial):
        completed[0] += 1
        best = study.best_value
        print(f"  Trial {completed[0]:3d}/{n_trials}  "
              f"score={trial.value:.4f}  best={best:.4f}  "
              f"hidden={trial.params.get('hidden_dim')} "
              f"layers={trial.params.get('n_layers')} "
              f"drop={trial.params.get('dropout', 0):.2f} "
              f"lr={trial.params.get('lr', 0):.0e}")

    study.optimize(
        lambda t: run_trial(t, X, y, y_margin, phase_indices),
        n_trials=n_trials,
        callbacks=[callback],
        show_progress_bar=False,
    )

    best = study.best_trial
    best_display = -best.value if OBJECTIVE == 'top_30_accuracy' else best.value
    metric_label = 'Top 30% accuracy' if OBJECTIVE == 'top_30_accuracy' else 'Val log loss'
    print(f"\n{'='*60}")
    print(f"Best {metric_label}: {best_display:.4f}")
    print(f"Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # ── Report ────────────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = Path(__file__).parent.parent / 'reports' / f'phase_optuna_{timestamp}.txt'

    lines = []
    w = lines.append
    w("PHASE NN OPTUNA SEARCH RESULTS")
    w("=" * 60)
    w(f"Date:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Objective: {OBJECTIVE}")
    w(f"Trials:    {n_trials}  (+ pruned)")
    w(f"CV folds:  {N_FOLDS}")
    w(f"Matches:   {X.shape[0]}")
    w("")
    w(f"Best {metric_label}: {best_display:.4f}")
    w("")
    w("TOP 10 TRIALS")
    w("-" * 60)
    top = sorted([t for t in study.trials if t.value is not None], key=lambda t: t.value)[:10]
    for rank, t in enumerate(top, 1):
        w(f"  {rank}. log_loss={t.value:.4f}  {t.params}")
    w("")
    w("SETTINGS.PY SNIPPET")
    w("-" * 60)
    p = best.params
    w(f"  PHASE_NN_HIDDEN_DIM = {p['hidden_dim']}")
    w(f"  PHASE_NN_N_LAYERS   = {p['n_layers']}")
    w(f"  PHASE_NN_FUSION_DIM = {p['fusion_dim']}")
    w(f"  PHASE_NN_DROPOUT    = {round(p['dropout'], 3)}")
    w(f"  PHASE_NN_LR         = {round(p['lr'], 6)}")
    w(f"  PHASE_NN_WEIGHT_DECAY = {round(p['weight_decay'], 6)}")
    w(f"  PHASE_NN_BCE_LAMBDA = {round(p['bce_lambda'], 3)}")

    report_path.write_text('\n'.join(lines))
    print(f"\nSaved → {report_path}")

    return best.params


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=50)
    parser.add_argument('--objective', choices=['log_loss', 'top_30_accuracy'], default='log_loss')
    args = parser.parse_args()
    run(n_trials=args.trials, objective=args.objective)
