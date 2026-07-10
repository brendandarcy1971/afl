"""Hyperparameter search for Phase NN using stratified k-fold cross-validation.

Searches over architecture depth, width, dropout, learning rate, weight decay,
and BCE lambda. Ranks configs by mean val log loss across folds. Writes results
to reports/phase_nn_tuning_<timestamp>.txt and prints the best config.

Usage:
    python3 pipelines/tune_phase_nn.py
    python3 pipelines/tune_phase_nn.py --folds 3 --epochs 200
"""

import sys
import json
import argparse
import itertools
import numpy as np
import torch
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from config.columns import PHASE_FEATURES
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from pipelines.train_phase_nn import build_phase_feature_indices, load_margin_targets


# ── Search space ──────────────────────────────────────────────────────────────
# Focused on the dimensions that matter most for small datasets:
# regularisation (dropout, weight_decay) and lr. Architecture swept lightly.
SEARCH_SPACE = {
    'hidden_dim':    [16, 32],
    'n_layers':      [2, 3],
    'fusion_dim':    [16, 32],
    'dropout':       [0.1, 0.2, 0.3, 0.4],
    'lr':            [1e-3, 5e-4, 2e-4],
    'weight_decay':  [1e-4, 5e-4, 1e-3],
    'bce_lambda':    [0.3, 0.5, 0.7],
}

# Fixed during search
BATCH_SIZE = 256
EARLY_STOPPING_PATIENCE = 15


def load_data(settings):
    """Load and prepare the full feature matrix (train+test combined for CV)."""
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

    return X.values.astype(np.float32), y_array, y_margin_norm, feature_cols, phase_indices


def evaluate_config(cfg, X, y, y_margin, phase_indices, n_folds, max_epochs):
    """Run stratified k-fold CV for one config. Returns mean/std val log loss and accuracy."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_log_losses = []
    fold_accuracies = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        m_tr = y_margin[train_idx]

        model = PhaseNN(
            phase_feature_indices=phase_indices,
            hidden_dim=cfg['hidden_dim'],
            dropout=cfg['dropout'],
            n_layers=cfg['n_layers'],
            fusion_dim=cfg['fusion_dim'],
        )

        model.fit(
            X_train=X_tr,
            y_train=y_tr,
            y_margin_train=m_tr,
            X_val=X_val,
            y_val=y_val,
            max_epochs=max_epochs,
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
            bce_lambda=cfg['bce_lambda'],
            batch_size=BATCH_SIZE,
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )

        # Evaluate on val fold
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val, dtype=torch.float32)
            wp, _, _ = model(xv)
            wp = wp.numpy()

        wp = np.clip(wp, 1e-7, 1 - 1e-7)
        log_loss = -np.mean(y_val * np.log(wp) + (1 - y_val) * np.log(1 - wp))
        accuracy = np.mean((wp >= 0.5).astype(int) == y_val)

        fold_log_losses.append(log_loss)
        fold_accuracies.append(accuracy)

    return {
        'mean_log_loss': float(np.mean(fold_log_losses)),
        'std_log_loss':  float(np.std(fold_log_losses)),
        'mean_accuracy': float(np.mean(fold_accuracies)),
        'std_accuracy':  float(np.std(fold_accuracies)),
    }


def run(n_folds=5, max_epochs=300, max_configs=None):
    print("\n=== Phase NN Hyperparameter Search ===\n")
    settings = Settings()

    print("Loading data...")
    X, y, y_margin, feature_cols, phase_indices = load_data(settings)
    print(f"  {X.shape[0]} matches, {X.shape[1]} features, {n_folds}-fold CV\n")

    # Build full grid
    keys = list(SEARCH_SPACE.keys())
    all_configs = [dict(zip(keys, v)) for v in itertools.product(*SEARCH_SPACE.values())]
    np.random.seed(42)
    np.random.shuffle(all_configs)
    if max_configs:
        all_configs = all_configs[:max_configs]

    print(f"Search space: {len(all_configs)} configs")
    print(f"Running with max_epochs={max_epochs}, early_stopping={EARLY_STOPPING_PATIENCE}\n")

    results = []
    for i, cfg in enumerate(all_configs):
        n_params = sum(
            p.numel() for p in PhaseNN(
                phase_feature_indices=phase_indices,
                hidden_dim=cfg['hidden_dim'],
                dropout=cfg['dropout'],
                n_layers=cfg['n_layers'],
                fusion_dim=cfg['fusion_dim'],
            ).parameters()
        )
        print(f"[{i+1:3d}/{len(all_configs)}] "
              f"hidden={cfg['hidden_dim']} layers={cfg['n_layers']} fusion={cfg['fusion_dim']} "
              f"drop={cfg['dropout']} lr={cfg['lr']} wd={cfg['weight_decay']} bce={cfg['bce_lambda']} "
              f"params={n_params:,} ...", end=' ', flush=True)

        metrics = evaluate_config(cfg, X, y, y_margin, phase_indices, n_folds, max_epochs)
        cfg_result = {**cfg, **metrics, 'n_params': n_params}
        results.append(cfg_result)

        print(f"log_loss={metrics['mean_log_loss']:.4f} ± {metrics['std_log_loss']:.4f}  "
              f"acc={metrics['mean_accuracy']*100:.1f}%")

    # Sort by mean val log loss
    results.sort(key=lambda r: r['mean_log_loss'])

    # ── Report ────────────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = Path(__file__).parent.parent / 'reports' / f'phase_nn_tuning_{timestamp}.txt'
    report_path.parent.mkdir(exist_ok=True)

    lines = []
    w = lines.append
    w("PHASE NN HYPERPARAMETER SEARCH RESULTS")
    w("=" * 70)
    w(f"Date:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Matches:       {X.shape[0]}")
    w(f"Features:      {X.shape[1]}")
    w(f"CV folds:      {n_folds}")
    w(f"Max epochs:    {max_epochs}")
    w(f"Configs tried: {len(results)}")
    w("")
    w("TOP 20 CONFIGS (ranked by mean val log loss)")
    w("-" * 70)
    w(f"{'Rank':<5} {'LogLoss':>9} {'±':>7} {'Acc':>7} {'hidden':>7} {'layers':>7} "
      f"{'fusion':>7} {'drop':>6} {'lr':>8} {'wd':>8} {'bce':>6} {'params':>8}")
    w("-" * 70)

    for rank, r in enumerate(results[:20], 1):
        w(f"{rank:<5} {r['mean_log_loss']:>9.4f} {r['std_log_loss']:>7.4f} "
          f"{r['mean_accuracy']*100:>6.1f}% "
          f"{r['hidden_dim']:>7} {r['n_layers']:>7} {r['fusion_dim']:>7} "
          f"{r['dropout']:>6.1f} {r['lr']:>8.0e} {r['weight_decay']:>8.0e} "
          f"{r['bce_lambda']:>6.1f} {r['n_params']:>8,}")

    w("")
    w("BEST CONFIG")
    w("-" * 70)
    best = results[0]
    for k, v in best.items():
        w(f"  {k}: {v}")

    w("")
    w("SETTINGS.PY SNIPPET FOR BEST CONFIG")
    w("-" * 70)
    w(f"  PHASE_NN_HIDDEN_DIM = {best['hidden_dim']}")
    w(f"  PHASE_NN_N_LAYERS   = {best['n_layers']}")
    w(f"  PHASE_NN_FUSION_DIM = {best['fusion_dim']}")
    w(f"  PHASE_NN_DROPOUT    = {best['dropout']}")
    w(f"  PHASE_NN_LR         = {best['lr']}")
    w(f"  PHASE_NN_WEIGHT_DECAY = {best['weight_decay']}")
    w(f"  PHASE_NN_BCE_LAMBDA = {best['bce_lambda']}")

    report_text = '\n'.join(lines)
    print("\n" + report_text)
    report_path.write_text(report_text)
    print(f"\nSaved → {report_path}")

    # Also save raw results as JSON for further analysis
    json_path = report_path.with_suffix('.json')
    json_path.write_text(json.dumps(results, indent=2))
    print(f"Raw results → {json_path}")

    return results, best


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds',   type=int, default=5,   help='CV folds (default 5)')
    parser.add_argument('--epochs',  type=int, default=300, help='Max epochs per fold (default 300)')
    parser.add_argument('--configs', type=int, default=None, help='Max configs to try (default: all)')
    args = parser.parse_args()

    run(n_folds=args.folds, max_epochs=args.epochs, max_configs=args.configs)
