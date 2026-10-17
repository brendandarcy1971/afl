"""Generate a detailed training report for the Phase NN model.

Matches the format of detailed_model_report_*.md from the logistic model.

Usage:
    python3 scripts/phase_model_report.py
    python3 scripts/phase_model_report.py --save
"""
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from config.columns import FEATURE_BINARY, FEATURE_CONTINUOUS
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).parent.parent


def phase_feature_names_from_indices(phase_indices: dict, feature_cols: list[str]) -> dict[str, list[str]]:
    """Resolve phase feature names from saved index mapping and feature columns."""
    names: dict[str, list[str]] = {}
    for phase, idxs in phase_indices.items():
        cols: list[str] = []
        for idx in idxs:
            if isinstance(idx, int) and 0 <= idx < len(feature_cols):
                cols.append(feature_cols[idx])
        names[phase] = cols
    return names


def bar(val, max_val=1.0, width=30):
    filled = int(round(val / max_val * width)) if max_val > 0 else 0
    return '█' * filled


def pct_of_rows(count, total_rows):
    if total_rows <= 0:
        return 0.0
    return 100.0 * float(count) / float(total_rows)


def count_with_row_pct(count, total_rows):
    return f"{int(count):,} [{pct_of_rows(count, total_rows):.1f}% of rows]"


def table_shape_line(n_rows, n_cols):
    return f"Rows: {int(n_rows):,} | Columns: {int(n_cols)}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean markdown table with flexible column widths."""
    if not headers:
        return ""
    if not rows:
        rows = [[] for _ in headers]

    widths = []
    for i, header in enumerate(headers):
        widths.append(len(str(header)))
        for row in rows:
            if i < len(row):
                widths[i] = max(widths[i], len(str(row[i])))

    def fmt_cell(value, width):
        text = "" if value is None else str(value)
        return text.ljust(width)

    header_line = "| " + " | ".join(fmt_cell(h, widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = []
    for row in rows:
        padded = [fmt_cell(row[i] if i < len(row) else "", widths[i]) for i in range(len(headers))]
        body_lines.append("| " + " | ".join(padded) + " |")
    return "\n".join([header_line, sep_line] + body_lines)


def summarize_feature_importance(model, X_test, feature_cols, phase_indices, max_rows=256):
    """Return mean absolute input-gradient attribution for each feature."""
    if len(X_test) == 0:
        return [], []

    subset = X_test[: min(max_rows, len(X_test))]
    xt = torch.tensor(subset, dtype=torch.float32, requires_grad=True)
    model.eval()
    with torch.no_grad():
        pass

    model.zero_grad(set_to_none=True)
    win_prob, _, _ = model(xt)
    grad = torch.autograd.grad(outputs=win_prob.sum(), inputs=xt)[0]
    mean_abs = grad.abs().mean(dim=0).detach().numpy()

    rows = []
    for idx, name in enumerate(feature_cols):
        rows.append((name, float(mean_abs[idx]), idx))

    rows.sort(key=lambda x: x[1], reverse=True)
    return rows, mean_abs


def find_latest_phase_tuning_report(report_dir: Path):
    """Return the newest saved Phase NN tuning report, if present."""
    if not report_dir.exists():
        return None
    reports = sorted(report_dir.glob('phase_nn_tuning_*.txt'))
    return reports[-1] if reports else None


def find_latest_phase_tuning_json(report_dir: Path):
    """Return the newest saved Phase NN tuning JSON, if present."""
    if not report_dir.exists():
        return None
    reports = sorted(report_dir.glob('phase_nn_tuning_*.json'))
    return reports[-1] if reports else None


def summarize_phase_tuning_matrix(report_dir: Path, max_rows=5):
    """Return a compact matrix-style summary for the most recent Phase NN tuning sweep."""
    tuning_json = find_latest_phase_tuning_json(report_dir)
    if tuning_json is None:
        return []

    try:
        with tuning_json.open('r', encoding='utf-8') as fh:
            results = json.load(fh)
    except Exception:
        return []

    if not results:
        return []

    lines = []
    lines.append("Top validation sweep matrix (ranked by mean val log loss)")
    lines.append("-" * 95)
    lines.append(f"{'Rank':<5} {'LogLoss':>9} {'Acc':>7} {'hidden':>7} {'layers':>7} {'fusion':>7} {'drop':>6} {'lr':>8} {'wd':>8} {'bce':>6}")
    lines.append("-" * 95)
    for rank, r in enumerate(results[:max_rows], 1):
        lines.append(
            f"{rank:<5} {r['mean_log_loss']:>9.4f} {r['mean_accuracy']*100:>6.1f}% "
            f"{r['hidden_dim']:>7} {r['n_layers']:>7} {r['fusion_dim']:>7} "
            f"{r['dropout']:>6.1f} {r['lr']:>8.0e} {r['weight_decay']:>8.0e} "
            f"{r['bce_lambda']:>6.1f}"
        )
    return lines


def load_logistic_metrics() -> dict | None:
    """Load saved logistic model metrics for side-by-side benchmarks."""
    path = PROJECT_ROOT / 'data' / 'processed' / 'v1' / 'model_metrics.json'
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def top_percent_accuracy(y_true, probs, pct=0.30):
    """Return accuracy on the most confident p% of predictions."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    if len(y_arr) == 0:
        return np.nan
    p_arr = np.clip(p_arr, 1e-9, 1 - 1e-9)
    conf = np.maximum(p_arr, 1 - p_arr)
    threshold = np.percentile(conf, 100 * (1 - pct))
    mask = conf >= threshold
    if not np.any(mask):
        return np.nan
    pred = (p_arr >= 0.5).astype(int)
    return float(np.mean(pred[mask] == y_arr[mask]))


def bootstrap_classification_metrics(y_true, probs, n_boot=200, seed=42):
    """Bootstrap holdout predictions to estimate metric stability."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    n = len(y_arr)
    if n == 0:
        return {}

    rng = np.random.default_rng(seed)
    acc_samples = []
    top30_samples = []
    logloss_samples = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y_b = y_arr[idx]
        p_b = np.clip(p_arr[idx], 1e-9, 1 - 1e-9)
        pred_b = (p_b >= 0.5).astype(int)
        acc_samples.append(float(np.mean(pred_b == y_b)))

        conf_b = np.maximum(p_b, 1 - p_b)
        thr = np.percentile(conf_b, 70)
        mask = conf_b >= thr
        top30_samples.append(float(np.mean(pred_b[mask] == y_b[mask])) if np.any(mask) else np.nan)

        ll = -np.mean(y_b * np.log(p_b) + (1 - y_b) * np.log(1 - p_b))
        logloss_samples.append(float(ll))

    def _summ(v):
        vals = np.asarray(v, dtype=float)
        vals = vals[~np.isnan(vals)]
        return {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            'p05': float(np.percentile(vals, 5)),
            'p95': float(np.percentile(vals, 95)),
        }

    return {
        'n_boot': n_boot,
        'accuracy': _summ(acc_samples),
        'top30_accuracy': _summ(top30_samples),
        'log_loss': _summ(logloss_samples),
    }


def load_model_and_data(metrics_path: Path | None = None):
    settings = Settings()
    v2_dir = settings.PHASE_MODEL_DIR

    checkpoint = torch.load(v2_dir / 'phase_model.pt', map_location='cpu', weights_only=False)
    phase_indices = checkpoint['phase_feature_indices']
    feature_cols = checkpoint['feature_cols']
    margin_mean = checkpoint.get('margin_mean', 0.0)
    margin_std = checkpoint.get('margin_std', 1.0)
    checkpoint_meta = {
        'profile': checkpoint.get('phase_feature_profile', 'unknown'),
        'hidden_dim': checkpoint.get('hidden_dim', settings.PHASE_NN_HIDDEN_DIM),
        'dropout': checkpoint.get('dropout', settings.PHASE_NN_DROPOUT),
        'n_layers': checkpoint.get('n_layers', settings.PHASE_NN_N_LAYERS),
        'fusion_dim': checkpoint.get('fusion_dim', settings.PHASE_NN_FUSION_DIM),
        'phase_count': len(phase_indices),
        'phase_names': list(phase_indices.keys()),
        'use_cc_interaction': bool(checkpoint.get('use_cc_interaction', False)),
        'interaction_baseline_version': checkpoint.get('interaction_baseline_version'),
        'use_phase_signal_features': bool(checkpoint.get('use_phase_signal_features', False)),
    }

    model = PhaseNN(
        phase_feature_indices=phase_indices,
        hidden_dim=checkpoint_meta['hidden_dim'],
        dropout=checkpoint_meta['dropout'],
        n_layers=checkpoint_meta['n_layers'],
        fusion_dim=checkpoint_meta['fusion_dim'],
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    import joblib
    _ = joblib.load(v2_dir / 'imputer.pkl')
    _ = joblib.load(v2_dir / 'scaler.pkl')

    calib_path = v2_dir / f"calibrator_{settings.CALIBRATION_METHOD}.pkl"
    calibrator = joblib.load(calib_path) if calib_path.exists() else None

    metrics_source = metrics_path or (v2_dir / 'phase_model_metrics.json')
    metrics = json.loads(metrics_source.read_text())

    if 'phase_feature_profile' in metrics and metrics.get('phase_feature_profile') != checkpoint_meta['profile']:
        print(f"WARNING: metrics file phase_feature_profile={metrics.get('phase_feature_profile')} does not match checkpoint profile={checkpoint_meta['profile']}; using checkpoint as source of truth.")

    return model, calibrator, feature_cols, phase_indices, margin_mean, margin_std, metrics, settings, checkpoint_meta


def rebuild_test_split(settings):
    """Rebuild the same train/test split used during training."""
    data_loader = DataLoader(settings=settings)
    data = data_loader.load_processed_data(include=['xdf', 'ydf', 'mdf'], verbose=False)
    x, y, mdf = data['xdf'], data['ydf'], data['mdf']

    x = x[x['mid'] > 300].copy()
    y = y[y['mid'] > 300].copy()
    merged = x.merge(y[['mid', 'home_team_won']], on='mid', how='inner')
    x = merged.drop('home_team_won', axis=1).reset_index(drop=True)
    y = merged[['mid', 'home_team_won']].reset_index(drop=True)

    fp = FeaturePreparator(settings=settings)
    X = fp.prepare_features(x, fit=True, nn_mode=True)

    mdf['actual_margin'] = (
        mdf['team_1_final_goals'] * 6 + mdf['team_1_final_behinds']
        - mdf['team_2_final_goals'] * 6 - mdf['team_2_final_behinds']
    )
    merged2 = y[['mid']].merge(mdf[['mid', 'actual_margin']], on='mid', how='left')
    y_margin = merged2['actual_margin'].fillna(0).values.astype(np.float32)
    y_array  = y['home_team_won'].fillna(False).astype(int).values

    margin_std  = float(np.std(y_margin)) or 1.0
    margin_mean = float(np.mean(y_margin))
    y_margin_norm = ((y_margin - margin_mean) / margin_std).astype(np.float32)

    X_arr = X.values.astype(np.float32)
    (X_train, X_test,
     y_train, y_test,
     _, m_test_norm,
     _, m_test_raw,
     _, X_test_index) = train_test_split(
        X_arr, y_array, y_margin_norm, y_margin, X.index,
        test_size=settings.TEST_SIZE,
        stratify=y_array,
        random_state=settings.RANDOM_STATE,
    )

    test_meta = x.iloc[np.asarray(X_test_index, dtype=int)].copy()
    test_meta = test_meta[['mid']].merge(mdf[['mid', 'year', 'round_num']], on='mid', how='left')

    # Also return full dataset stats
    total_matches = len(X_arr)

    return (X_train, X_test, y_train, y_test,
            test_meta, m_test_raw, margin_mean, margin_std,
            total_matches, x, y_array)


def align_matrix_to_feature_count(X: np.ndarray, expected_cols: int) -> np.ndarray:
    """Pad/truncate matrix to match checkpoint feature count.

    When a checkpoint includes derived features (e.g., v3 signal flags) that are
    not recreated in this report pipeline, pad those missing columns with zeros
    so model forward passes remain valid for report generation.
    """
    if X.shape[1] == expected_cols:
        return X
    if X.shape[1] < expected_cols:
        pad = np.zeros((X.shape[0], expected_cols - X.shape[1]), dtype=X.dtype)
        return np.hstack([X, pad])
    return X[:, :expected_cols]


def calibration_table(probs, actuals, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi)
        if i == len(edges) - 2:
            mask = (probs >= lo) & (probs <= hi)
        n = mask.sum()
        if n == 0:
            continue
        pred_mean = probs[mask].mean()
        actual_mean = actuals[mask].mean()
        rows.append((lo, hi, pred_mean, actual_mean, n))
    return rows


def accuracy_and_log_loss(y_true, probs):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 1e-9, 1 - 1e-9)
    pred = (probs >= 0.5).astype(int)
    acc = float(np.mean(pred == y_true))
    log_loss = float(-np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs)))
    return acc, log_loss


def generate_report(model, calibrator, feature_cols, phase_indices,
                    margin_mean, margin_std, metrics, settings,
                    X_train, X_test, y_train, y_test,
                    m_test_raw, total_matches, x_raw, y_all,
                    report_version='Phase NN v2',
                    metrics_source='data/processed/<phase_version>/phase_model_metrics.json',
                    checkpoint_meta=None,
                    test_meta=None):
    phase_feature_names = phase_feature_names_from_indices(phase_indices, feature_cols)
    checkpoint_meta = checkpoint_meta or {
        'profile': metrics.get('phase_feature_profile', 'unknown'),
        'hidden_dim': settings.PHASE_NN_HIDDEN_DIM,
        'dropout': settings.PHASE_NN_DROPOUT,
        'n_layers': settings.PHASE_NN_N_LAYERS,
        'fusion_dim': settings.PHASE_NN_FUSION_DIM,
        'phase_count': len(phase_indices),
        'phase_names': list(phase_indices.keys()),
    }

    lines = []
    w = lines.append

    generated_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    w(f"Generated Timestamp: {generated_ts}")
    w("")
    w("PHASE NN MODEL REPORT")
    w("=" * 80)
    w(f"Version: {report_version}")
    w(f"Metrics Source: {metrics_source}")
    w(f"Checkpoint Profile: {checkpoint_meta.get('profile', 'unknown')}")
    w(f"Checkpoint phase set: {', '.join(checkpoint_meta.get('phase_names', [])) or 'none'}")
    w(f"Generated: {generated_ts}")
    w("")

    # ── Dataset overview ─────────────────────────────────────────────────
    w("📊 DATASET OVERVIEW & COVERAGE")
    w("=" * 60)
    rid_map_path = settings.PROCESSED_VERSION_DIR / 'rid_map.json'
    rid_to_year = {v: int(k) // 100 for k, v in json.load(open(rid_map_path)).items()}
    year_min = rid_to_year.get(int(x_raw['rid'].min()), 0)
    year_max = rid_to_year.get(int(x_raw['rid'].max()), 0)
    n_train, n_test = len(X_train), len(X_test)
    test_home_wins = int(y_test.sum())
    w(markdown_table([
        "Section",
        "Value",
    ], [
        ["Full dataset: total matches", count_with_row_pct(total_matches, total_matches)],
        ["Year range", f"{year_min}-{year_max}"],
        ["Training set", count_with_row_pct(n_train, n_train + n_test)],
        ["Test set", count_with_row_pct(n_test, n_train + n_test)],
        ["Test home wins", count_with_row_pct(test_home_wins, n_test)],
        ["Test away wins", count_with_row_pct(n_test - test_home_wins, n_test)],
    ]))
    w("")

    # ── Architecture ─────────────────────────────────────────────────────
    w("🏗️ MODEL ARCHITECTURE")
    w("=" * 60)
    interaction_keys = [c for c in feature_cols if c.startswith('phase_') and 'interaction' in c]
    arch_rows = [
        ["Model type", "Phase Neural Network"],
        ["Architecture", f"{checkpoint_meta.get('phase_count', len(phase_indices))}-phase sub-networks + margin/sigma heads"],
        ["Phase names", ', '.join(checkpoint_meta.get('phase_names', list(phase_indices.keys())))],
        ["Hidden dim per phase", str(checkpoint_meta.get('hidden_dim', settings.PHASE_NN_HIDDEN_DIM))],
        ["Hidden layers per phase", str(checkpoint_meta.get('n_layers', settings.PHASE_NN_N_LAYERS))],
        ["Fusion head dim", str(checkpoint_meta.get('fusion_dim', settings.PHASE_NN_FUSION_DIM))],
        ["Dropout", str(checkpoint_meta.get('dropout', settings.PHASE_NN_DROPOUT))],
        ["Max epochs", str(settings.PHASE_NN_MAX_EPOCHS)],
        ["Learning rate", str(settings.PHASE_NN_LR)],
        ["Weight decay", str(settings.PHASE_NN_WEIGHT_DECAY)],
        ["BCE lambda", str(settings.PHASE_NN_BCE_LAMBDA)],
        ["Early stopping", f"{settings.PHASE_NN_EARLY_STOPPING_PATIENCE} epochs patience"],
        ["Rolling window", f"{settings.ROLLING_WINDOW} games"],
        ["Exponential decay", f"{settings.USE_EXPONENTIAL_DECAY} (factor={settings.DECAY_FACTOR})"],
        ["Total input features", str(len(feature_cols))],
        ["Margin normalisation", f"mean={margin_mean:.2f}, std={margin_std:.2f}"],
        ["Interaction features", ', '.join(interaction_keys) if interaction_keys else 'none'],
        ["Source of truth", "saved checkpoint metadata"],
    ]
    w(markdown_table(["Metric", "Value"], arch_rows))
    w("")
    w("Phase Sub-networks:")
    phase_rows = []
    for phase, idxs in phase_indices.items():
        feat_names = phase_feature_names.get(phase, [])
        phase_rows.append([phase, str(len(idxs)), ', '.join(feat_names)])
    w(markdown_table(["Phase", "Feature count", "Features"], phase_rows))
    w("")

    # ── Performance metrics ───────────────────────────────────────────────
    w("🎯 PERFORMANCE METRICS")
    w("=" * 60)
    w("Performance table: train split and test split are shown separately below.")
    train_row = [
        "Train",
        f"{metrics['train_accuracy']:.4f}",
        f"{metrics['train_log_loss']:.4f}",
        f"{metrics['top_10_percent_accuracy']:.2f}%",
        f"{metrics['top_30_percent_accuracy']:.2f}%",
    ]
    test_row = [
        "Test",
        f"{metrics['test_accuracy']:.4f}",
        f"{metrics['test_log_loss']:.4f}",
        f"{metrics['top_10_percent_accuracy']:.2f}%",
        f"{metrics['top_30_percent_accuracy']:.2f}%",
    ]
    w(markdown_table([
        "Split",
        "Accuracy",
        "Log loss",
        "Top 10% acc",
        "Top 30% acc",
    ], [train_row, test_row]))
    w("")
    gap = metrics['train_accuracy'] - metrics['test_accuracy']
    gap_flag = "✅ Excellent generalization" if abs(gap) < 0.005 else ("✅ Good" if abs(gap) < 0.015 else "⚠️  Check for overfitting")
    w(f"Model Generalization:")
    w(f"  Train-Test Accuracy Gap: {gap:+.4f}  {gap_flag}")
    w("")
    w(f"Margin Prediction (by split):")
    train_mae = metrics.get('train_margin_mae', np.nan)
    train_med_ae = metrics.get('train_margin_med_ae', np.nan)
    train_rmse = metrics.get('train_margin_rmse', np.nan)
    test_mae = metrics.get('margin_mae', np.nan)
    test_med_ae = metrics.get('margin_med_ae', np.nan)
    test_rmse = metrics.get('margin_rmse', np.nan)
    margin_rows = [
        ["Train", f"{train_mae:.1f} pts" if np.isfinite(train_mae) else "n/a", f"{train_med_ae:.1f} pts" if np.isfinite(train_med_ae) else "n/a", f"{train_rmse:.1f} pts" if np.isfinite(train_rmse) else "n/a"],
        ["Test", f"{test_mae:.1f} pts" if np.isfinite(test_mae) else "n/a", f"{test_med_ae:.1f} pts" if np.isfinite(test_med_ae) else "n/a", f"{test_rmse:.1f} pts" if np.isfinite(test_rmse) else "n/a"],
    ]
    w(markdown_table(["Split", "MAE", "MedAE", "RMSE"], margin_rows))
    w(f"  Avg predicted sigma (test): {metrics['avg_predicted_sigma']:.1f} pts")
    sigma_ratio = metrics['avg_predicted_sigma'] / metrics['margin_rmse']
    sigma_flag = "✅ Well-matched" if 0.85 < sigma_ratio < 1.15 else "⚠️  Mis-matched"
    w(f"  Sigma/RMSE ratio (test):  {sigma_ratio:.2f}  {sigma_flag}")
    w("")

    # ── Naive baselines ───────────────────────────────────────────────────
    w("🎯 NAIVE BASELINE ESTIMATORS (Test Set)")
    w("=" * 60)
    home_rate = test_home_wins / n_test
    w(f"  Always Home Wins    : {100*home_rate:.1f}%")
    w(f"  Majority Class      : {100*max(home_rate, 1-home_rate):.1f}%")
    w(f"  Random Prediction   : 50.0%")
    w(f"  Always Away Wins    : {100*(1-home_rate):.1f}%")
    w(f"")
    lift_10 = metrics['top_10_percent_accuracy'] - 100*home_rate
    lift_30 = metrics['top_30_percent_accuracy'] - 100*home_rate
    w(f"Lift over always-home baseline:")
    w(f"  Top 10% lift: +{lift_10:.1f} percentage points")
    w(f"  Top 30% lift: +{lift_30:.1f} percentage points")
    w("")

    # ── Lift chart ────────────────────────────────────────────────────────
    w("📊 CUMULATIVE ACCURACY LIFT CHART")
    w("=" * 65)
    w("Lift = actual accuracy / naive home-win baseline")
    w("NOTE: this lift table uses the TEST set.")

    with torch.no_grad():
        X_t = torch.FloatTensor(X_test)
        raw_probs = model.predict_proba(X_test)

    # Calibrate for the calibration analysis, but keep raw model probabilities as the
    # canonical source for headline test-set accuracy since those are what the saved
    # metrics JSON reports.
    if calibrator is not None:
        if hasattr(calibrator, 'predict_proba'):
            cal_probs = calibrator.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
        else:
            cal_probs = calibrator.predict(raw_probs)
    else:
        cal_probs = raw_probs

    confidence = np.maximum(cal_probs, 1 - cal_probs)
    order = np.argsort(-confidence)

    lift_rows = []
    prev_n = 0
    for pct in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        n = max(1, int(n_test * pct / 100))
        top_idx = order[:n]
        pred_win = cal_probs[top_idx]
        actual = y_test[top_idx]
        pred_acc = float(np.mean(np.round(pred_win) == actual))
        pred_conf = float(np.mean(np.maximum(pred_win, 1 - pred_win)))
        lift = pred_acc / max(home_rate, 1e-9)
        label = "Final" if pct == 100 else f"{pct}%"
        volume_label = count_with_row_pct(n, n_test)

        if pct == 10:
            marginal_idx = order[:n]
        else:
            marginal_idx = order[prev_n:n]
        marginal_actual = y_test[marginal_idx]
        marginal_pred = cal_probs[marginal_idx]
        marginal_acc = float(np.mean(np.round(marginal_pred) == marginal_actual)) if len(marginal_idx) > 0 else 0.0

        prev_n = n
        lift_rows.append([
            label,
            f"{100*pred_conf:.1f}%",
            f"{100*pred_acc:.1f}% ({100*marginal_acc:.1f}% marginal)",
            f"{lift:.2f}x",
            volume_label,
        ])

    w(markdown_table([
        "Top %",
        "Predicted confidence",
        "Actual accuracy (marginal)",
        "Lift",
        "Volume",
    ], lift_rows))
    w(f"Baseline (home wins): {100*home_rate:.1f}%")
    w(f"Overall model accuracy: {100*metrics['test_accuracy']:.1f}%")
    w(f"Lift = actual accuracy / naive home-win baseline")
    w("")

    # ── Calibration ───────────────────────────────────────────────────────
    w("📈 CALIBRATION ANALYSIS")
    w("=" * 60)
    calib = metrics.get('calibration', {})
    uncalib = calib.get('uncalibrated', {})
    isotonic = calib.get('isotonic', {})

    # Use the actual test-set probability distribution, matching the logistic report.
    edges = np.linspace(0, 1, 11)
    bins = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (cal_probs >= lo) & (cal_probs < hi)
        if i == len(edges) - 2:
            mask = (cal_probs >= lo) & (cal_probs <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        pred_mean = float(cal_probs[mask].mean())
        actual_mean = float(y_test[mask].mean()) if len(y_test[mask]) else 0.0
        ratio = actual_mean / pred_mean if pred_mean > 0 else 0.0
        bins.append((lo, hi, pred_mean, actual_mean, n, ratio))

    w(f"Calibration by Probability Bins (after isotonic calibration):")
    w(markdown_table([
        "Bin range",
        "Predicted",
        "Actual",
        "Count",
        "Calibration",
    ], [
        [f"{lo:.1f}-{hi:.1f}", f"{pred_mean:.3f}", f"{actual_mean:.3f}", count_with_row_pct(n, n_test), f"{ratio:.3f}"]
        for lo, hi, pred_mean, actual_mean, n, ratio in bins
    ]))
    w("")
    w(f"Overall Calibration Metrics:")
    w(f"  Mean Predicted Probability: {float(np.mean(cal_probs)):.4f}")
    w(f"  Mean Actual Win Rate:       {float(np.mean(y_test)):.4f}")
    w(f"  Calibration Ratio:          {float(np.mean(y_test) / np.mean(cal_probs)):.4f}")
    w("")
    w(f"{'─'*60}")
    w("CALIBRATION METHOD COMPARISON")
    w(f"{'─'*60}")
    rows = []
    if uncalib:
        rows.append(["Uncalibrated", f"{uncalib.get('ece', 0):.4f}", f"{uncalib.get('mce', 0):.4f}", f"{uncalib.get('brier', 0):.4f}", f"{uncalib.get('log_loss', 0):.4f}"])
    if isotonic:
        rows.append(["Isotonic", f"{isotonic.get('ece', 0):.4f}", f"{isotonic.get('mce', 0):.4f}", f"{isotonic.get('brier', 0):.4f}", f"{isotonic.get('log_loss', 0):.4f}"])
    w(markdown_table(["Method", "ECE", "MCE", "Brier", "Log loss"], rows))
    w("")
    if uncalib and isotonic:
        ece_imp = (1 - isotonic['ece'] / max(uncalib['ece'], 1e-9)) * 100
        w(f"Calibration Improvements (vs Uncalibrated):")
        w(f"  Isotonic: +{ece_imp:.1f}% reduction in ECE ✅")
    w("")

    # ── Training convergence summary ─────────────────────────────────────
    w("TRAINING CONVERGENCE")
    w("=" * 60)
    if hasattr(model, 'loss_history_') and model.loss_history_:
        loss_history = list(model.loss_history_)
        start_loss = float(loss_history[0])
        end_loss = float(loss_history[-1])
        delta = end_loss - start_loss
        w(f"  Initial Loss:     {start_loss:.4f}")
        w(f"  Final Loss:       {end_loss:.4f}")
        w(f"  Net Change:       {delta:+.4f} ({(delta / max(start_loss, 1e-9) * 100):+.1f}%)")
        w(f"  Epochs Tracked:   {len(loss_history)}")
        w(f"  Status:           {'✅ Converged' if len(loss_history) > 1 and abs(delta) < 0.2 else '⚠️  Learning still evolving'}")
        w(f"")
        w(f"  Loss Trace (first/last 5 shown):")
        preview = loss_history[:5] + loss_history[-5:]
        for i, val in enumerate(preview, start=1):
            marker = "first" if i <= 5 else "last"
            w(f"    {marker:<5} epoch {i if i <= 5 else len(loss_history)-5 + i}: {val:.4f}")
    else:
        w("  No training loss history was saved for this model.")
        w("  This is common when reusing a checkpoint without the training metadata.")
    w("")

    # ── Feature analysis ───────────────────────────────────────────────────
    w("📊 FEATURE ANALYSIS")
    w("=" * 60)
    w(f"Raw Input Features:     {len(feature_cols)}")
    w(f"  Continuous Features:  {len(FEATURE_CONTINUOUS)}")
    w(f"  Binary Features:      {len(FEATURE_BINARY)}")
    w("")
    w("Model Features (After Transformation):")
    w(f"  Total Model Features: {len(feature_cols)}")
    w(f"  Continuous Features:  {len(FEATURE_CONTINUOUS)}")
    w(f"  Binary Features:      {len(FEATURE_BINARY)}")
    w(f"  Bias Term:            0")
    w("")
    w("Raw Feature Categories:")
    categories = {
        'player_stats': [name for name in feature_cols if name in ('net_disposal6', 'net_fantasy6', 'net_inexperience', 'net_mg6', 'net_si6', 'net_to6', 'net_ed6', 'net_cp6', 'net_cl6', 'net_i50_6', 'net_r50_6')],
        'team_metrics': [name for name in feature_cols if 'team' in name or 'advantage' in name or 'margin' in name or 'won' in name],
        'match_context': [name for name in feature_cols if name == 'away_team_travel']
    }
    for cat_name, cat_features in categories.items():
        w(f"  {cat_name}: {len(cat_features)} features")
        if cat_features:
            for feat in cat_features[:8]:
                w(f"    - {feat}")
            if len(cat_features) > 8:
                w(f"    - ... and {len(cat_features) - 8} more")
    w("")

    # ── Predictor importance summary ─────────────────────────────────────
    w("🏆 TOP FEATURES BY IMPORTANCE")
    w("=" * 60)
    rows, _ = summarize_feature_importance(model, X_test, feature_cols, phase_indices)
    if rows:
        top_rows = []
        for name, importance, idx in rows[:15]:
            phase_name = next(
                phase for phase, idxs in phase_indices.items() if idx in idxs
            ) if idx is not None else 'global'
            top_rows.append([name, f"{importance:.4f}", phase_name])
        w(markdown_table(["Feature", "Abs grad", "Phase"], top_rows))
    else:
        w("  No feature-attribution data available for this checkpoint.")
    w("")

    # ── Phase feature breakdown ───────────────────────────────────────────
    w("PHASE FEATURE BREAKDOWN")
    w("=" * 60)
    total_feats = 0
    rows = []
    for phase, idxs in phase_indices.items():
        feat_names = phase_feature_names.get(phase, [])
        idxs = phase_indices.get(phase, [])
        total_feats += len(idxs)
        rows.append([phase, str(len(idxs)), ", ".join(feat_names)])
    rows.append(["TOTAL", str(total_feats), f"of {len(feature_cols)} total input features"])
    w(markdown_table(["Phase", "Feature count", "Columns"], rows))
    w("")

    # ── Phase score summary on test set ──────────────────────────────────
    w("PHASE SCORE ANALYSIS (Test Set)")
    w("=" * 60)
    w("Mean absolute phase score by phase (higher = more decisive predictions):")
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test)
        phase_scores_dict = model.phase_scores_numpy(X_test)

    score_rows = []
    for phase in PhaseNN.PHASE_NAMES:
        scores = phase_scores_dict.get(phase, np.zeros(len(X_test)))
        mean_abs = float(np.mean(np.abs(scores)))
        std_s    = float(np.std(scores))
        home_pct = float(np.mean(scores > 0) * 100)
        score_rows.append([phase, f"{mean_abs:.3f}", f"{std_s:.3f}", f"{home_pct:.1f}%", bar(mean_abs, 0.5, 25)])
    w(markdown_table(["Phase", "Mean abs score", "Std", "Home adv%", "Bar"], score_rows))
    w("")

    # ── Margin prediction analysis ────────────────────────────────────────
    w("MARGIN PREDICTION ANALYSIS (Test Set)")
    w("=" * 60)
    with torch.no_grad():
        pred_margin_norm, pred_sigma_norm = model.predict_margin_sigma(X_test)
    pred_margin = pred_margin_norm * margin_std + margin_mean
    pred_sigma  = pred_sigma_norm  * margin_std

    errors = pred_margin - m_test_raw
    abs_errors = np.abs(errors)
    w(f"Forecast Margin Uncertainty vs Realized Margin Error (test set):")
    w(f"Note: this table checks the model's margin-calibration logic. It compares the predicted margin spread (sigma) against the realized absolute error in the margin forecast.")
    sigma_order = np.argsort(pred_sigma)
    decile_size = n_test // 10
    decile_rows = []
    for d in range(10):
        idx = sigma_order[d * decile_size:(d + 1) * decile_size]
        sigma_mean = float(np.mean(pred_sigma[idx]))
        mae = float(np.mean(abs_errors[idx]))
        medae = float(np.median(abs_errors[idx]))
        decile_count = count_with_row_pct(len(idx), n_test)
        decile_rows.append([
            f"{d+1} ({'lowest' if d == 0 else 'low' if d == 1 else 'mid' if d < 8 else 'high' if d < 9 else 'highest'} sigma)",
            f"{sigma_mean:.1f} pts",
            f"{mae:.1f}",
            f"{medae:.1f}",
            decile_count,
        ])
    w(markdown_table(["Sigma decile", "Mean predicted sigma", "Realized MAE", "Realized MedAE", "N"], decile_rows))
    w("")
    w(f"Overall margin stats (test set):")
    w(f"  MAE:              {metrics['margin_mae']:.1f} pts")
    w(f"  MedAE:            {metrics.get('margin_med_ae', float(np.median(abs_errors))):.1f} pts")
    w(f"  RMSE:             {metrics['margin_rmse']:.1f} pts")
    w(f"  Avg sigma:        {metrics['avg_predicted_sigma']:.1f} pts  (model's own uncertainty estimate)")
    w(f"  Actual std:       {float(np.std(m_test_raw)):.1f} pts")
    w(f"  Mean actual:      {float(np.mean(m_test_raw)):+.1f} pts  (home advantage)")
    w("")

    # ── Cross-validation and stability summary ───────────────────────────
    w("📊 CROSS-VALIDATION RESULTS")
    w("=" * 60)
    cv = metrics.get('cross_validation')
    if isinstance(cv, dict) and cv:
        fold_results = cv.get('fold_results') or cv.get('cv_results') or cv.get('fold_metrics')
        k = cv.get('n_folds') or cv.get('folds') or 'N/A'
        acc_mean = cv.get('test_accuracy_mean') or cv.get('mean_test_accuracy')
        acc_std = cv.get('test_accuracy_std') or cv.get('std_test_accuracy')
        ll_mean = cv.get('test_log_loss_mean') or cv.get('mean_test_log_loss')
        ll_std = cv.get('test_log_loss_std') or cv.get('std_test_log_loss')
        w(f"Saved CV summary detected (folds={k}).")
        if acc_mean is not None:
            std_txt = f" ± {acc_std:.4f}" if isinstance(acc_std, (int, float)) else ""
            w(f"  Validation accuracy summary: {float(acc_mean):.4f}{std_txt}")
        if ll_mean is not None:
            std_txt = f" ± {ll_std:.4f}" if isinstance(ll_std, (int, float)) else ""
            w(f"  Validation log loss summary: {float(ll_mean):.4f}{std_txt}")

        if isinstance(fold_results, list) and fold_results:
            rows = []
            for fr in fold_results:
                rows.append([
                    f"Fold {fr.get('fold', '?')}",
                    f"{fr.get('train_accuracy', np.nan):.4f}",
                    f"{fr.get('train_log_loss', np.nan):.4f}",
                    f"{fr.get('val_accuracy', np.nan):.4f}",
                    f"{fr.get('val_log_loss', np.nan):.4f}",
                    f"{fr.get('val_size', 0)}",
                ])
            w("")
            w("Fold-level validation table (VALIDATION fold metrics, not the final holdout test set):")
            w(markdown_table([
                "Fold",
                "Train accuracy",
                "Train log loss",
                "Val accuracy",
                "Val log loss",
                "Val size",
            ], rows))
        else:
            w("No fold-level metrics were saved in this checkpoint.")
    else:
        boot = bootstrap_classification_metrics(y_test, cal_probs, n_boot=200, seed=settings.RANDOM_STATE)
        w("Saved fold-level CV metrics were not found for this checkpoint.")
        w("Using holdout bootstrap (200 resamples) to provide a stability summary for the TEST split:")
        w(markdown_table([
            "Metric",
            "Mean",
            "Std",
            "90% interval",
        ], [
            [
                "Accuracy (test)",
                f"{boot['accuracy']['mean']:.4f}",
                f"{boot['accuracy']['std']:.4f}",
                f"[{boot['accuracy']['p05']:.4f}, {boot['accuracy']['p95']:.4f}]",
            ],
            [
                "Top 30% accuracy (test)",
                f"{boot['top30_accuracy']['mean']:.4f}",
                f"{boot['top30_accuracy']['std']:.4f}",
                f"[{boot['top30_accuracy']['p05']:.4f}, {boot['top30_accuracy']['p95']:.4f}]",
            ],
            [
                "Log loss (test)",
                f"{boot['log_loss']['mean']:.4f}",
                f"{boot['log_loss']['std']:.4f}",
                f"[{boot['log_loss']['p05']:.4f}, {boot['log_loss']['p95']:.4f}]",
            ],
        ]))
    w("")

    if test_meta is not None and not test_meta.empty:
        test_meta = test_meta.copy()
        if 'year' not in test_meta.columns:
            test_meta['year'] = np.nan
        if 'round_num' not in test_meta.columns:
            test_meta['round_num'] = np.nan

        w("📅 TEST SET ACCURACY BY YEAR")
        w("=" * 60)
        year_rows = []
        for year in sorted(pd.to_numeric(test_meta['year'], errors='coerce').dropna().unique().astype(int)):
            mask = pd.to_numeric(test_meta['year'], errors='coerce').astype(float).eq(float(year))
            y_year = y_test[mask.to_numpy()]
            p_year = raw_probs[mask.to_numpy()]
            acc, log_loss = accuracy_and_log_loss(y_year, p_year)
            top30 = top_percent_accuracy(y_year, p_year, pct=0.30)
            year_rows.append([str(int(year)), f"{acc:.4f}", f"{top30:.4f}", f"{log_loss:.4f}", str(mask.sum())])
        total_top30 = top_percent_accuracy(y_test, raw_probs, pct=0.30)
        year_rows.append(["Total", f"{metrics.get('test_accuracy', 0.0):.4f}", f"{total_top30:.4f}", f"{metrics.get('test_log_loss', 0.0):.4f}", str(len(y_test))])
        w(markdown_table(["Year", "Accuracy", "Top 30% acc", "Log loss", "Matches"], year_rows))
        w("")

        w("🏟️ TEST SET ACCURACY BY ROUND BUCKET")
        w("=" * 60)
        round_num = pd.to_numeric(test_meta['round_num'], errors='coerce').astype(float)
        bucket_defs = [
            ("Rounds 0-10", lambda r: (r >= 0) & (r <= 10)),
            ("Rounds 11+ (excluding finals)", lambda r: (r >= 11) & (r <= 23)),
            ("Finals", lambda r: r >= 24),
            ("Total", lambda r: pd.notna(r)),
        ]
        bucket_rows = []
        for name, pred in bucket_defs:
            mask = pred(round_num).to_numpy() if hasattr(pred(round_num), 'to_numpy') else pred(round_num)
            if not np.any(mask):
                continue
            y_bucket = y_test[mask]
            p_bucket = raw_probs[mask]
            acc, log_loss = accuracy_and_log_loss(y_bucket, p_bucket)
            top30 = top_percent_accuracy(y_bucket, p_bucket, pct=0.30)
            bucket_rows.append([name, f"{acc:.4f}", f"{top30:.4f}", f"{log_loss:.4f}", str(mask.sum())])
        total_row = ["Total", f"{metrics.get('test_accuracy', 0.0):.4f}", f"{total_top30:.4f}", f"{metrics.get('test_log_loss', 0.0):.4f}", str(len(y_test))]
        if not any(row[0] == "Total" for row in bucket_rows):
            bucket_rows.append(total_row)
        else:
            bucket_rows = [row for row in bucket_rows if row[0] != "Total"] + [total_row]
        w(markdown_table(["Bucket", "Accuracy", "Top 30% acc", "Log loss", "Matches"], bucket_rows))
        w("")

    w("⚡ BENCHMARK SUMMARY")
    w("=" * 60)
    logistic_metrics = load_logistic_metrics()
    phase_test_acc_pct = float(metrics.get('test_accuracy', 0.0)) * 100.0
    phase_top30 = float(metrics.get('top_30_percent_accuracy', 0.0))
    baseline_home_pct = 100.0 * home_rate
    baseline_random_pct = 50.0
    baseline_away_pct = 100.0 * (1 - home_rate)
    logistic_test_acc_pct = None
    logistic_top30 = None
    if logistic_metrics is not None:
        logistic_test_acc_pct = 100.0 * float(logistic_metrics.get('test_accuracy', 0.0))
        logistic_top30 = float(logistic_metrics.get('top_30_percent_accuracy', 0.0))

    rows = [
        ["Phase NN (test)", f"{phase_test_acc_pct:.2f}%", f"{phase_top30:.2f}%"],
        ["Always Home (test)", f"{baseline_home_pct:.2f}%", "-"],
        ["Random (test)", f"{baseline_random_pct:.2f}%", "-"],
        ["Always Away (test)", f"{baseline_away_pct:.2f}%", "-"],
    ]
    if logistic_test_acc_pct is not None and logistic_top30 is not None:
        rows.insert(1, ["Logistic v1 (test)", f"{logistic_test_acc_pct:.2f}%", f"{logistic_top30:.2f}%"])
    w("Benchmark table: all metrics below are on the TEST split unless stated otherwise.")
    w(markdown_table(["Model", "Test accuracy", "Top 30% acc"], rows))
    if logistic_test_acc_pct is not None:
        delta = phase_test_acc_pct - logistic_test_acc_pct
        w("")
        w(f"Phase NN vs Logistic (test acc): {delta:+.2f} percentage points")
    w(f"Phase NN vs Always-Home baseline: {phase_test_acc_pct - baseline_home_pct:+.2f} percentage points")
    w("")

    w("🔧 HYPERPARAMETER TUNING RESULTS")
    w("=" * 60)
    w("Current checkpoint hyperparameters and latest saved sweep summary:")
    w(f"  hidden_dim={settings.PHASE_NN_HIDDEN_DIM}, n_layers={settings.PHASE_NN_N_LAYERS}, fusion_dim={settings.PHASE_NN_FUSION_DIM}, dropout={settings.PHASE_NN_DROPOUT}")
    w(f"  lr={settings.PHASE_NN_LR}, weight_decay={settings.PHASE_NN_WEIGHT_DECAY}, bce_lambda={settings.PHASE_NN_BCE_LAMBDA}")
    tuning_report = find_latest_phase_tuning_report(PROJECT_ROOT / 'reports')
    if tuning_report:
        w(f"Saved tuning report: {tuning_report.name}")
        w("Best validation configuration found in that sweep:")
        with tuning_report.open('r', encoding='utf-8') as fh:
            preview = [line.rstrip() for line in fh.readlines() if line.strip()]
        for line in preview[-10:]:
            w(f"  {line}")

        compact_matrix = summarize_phase_tuning_matrix(PROJECT_ROOT / 'reports', max_rows=5)
        if compact_matrix:
            w("")
            for line in compact_matrix:
                w(line)
            w("")
    else:
        w("No Phase NN tuning sweep was found for this checkpoint.")
        w("Run 'python3 pipelines/tune_phase_nn.py' to generate a validation-loss matrix and best config.")
    w("")

    # ── Feature win-rate appendix matching the detailed logistic report ──
    w("📊 FEATURE WIN RATE ANALYSIS")
    w("=" * 40)
    w("Home team win rate by feature value")
    w("")
    w("Note: This section is included as background feature intuition only.")
    w("It is not a direct Phase NN coefficient table and is not used in the decision rule.")
    w("The network learns nonlinear interactions across phase-specific sub-networks, so raw feature win rates")
    w("are best read as exploratory context rather than true model weights.")
    w("")

    if x_raw is not None and len(y_all) > 0:
        feature_df = x_raw.copy()
        feature_df['home_team_won'] = np.asarray(y_all, dtype=int)
        representative_features = [
            'net_team_won',
            'net_team_margin',
            'net_team_more_shots',
            'net_team_shot_margin',
            'net_advantage_count',
            'net_i50_6',
            'net_si6',
            'away_team_travel',
        ]

        for feature in representative_features:
            if feature not in feature_df.columns:
                continue
            w(f"{feature}:")

            if feature == 'away_team_travel':
                stats = feature_df.groupby(feature)['home_team_won'].agg(['count', 'sum', 'mean']).round(3)
                travel_rows = []
                for value in [False, True]:
                    if value in stats.index:
                        row = stats.loc[value]
                        label = 'No Travel' if value is False else 'Travel'
                        travel_rows.append([
                            label,
                            count_with_row_pct(int(row['count']), len(feature_df)),
                            count_with_row_pct(int(row['sum']), len(feature_df)),
                            f"{row['mean']:.1%}",
                        ])
                w(markdown_table(["Value", "Count", "Home wins", "Win rate"], travel_rows))
                w("")
                continue

            series = pd.to_numeric(feature_df[feature], errors='coerce')
            values = series.dropna()
            if len(values) < 4:
                w("  Insufficient data for a representative win-rate summary.")
                w("")
                continue

            quantiles = values.quantile([0.25, 0.5, 0.75]).tolist()
            edges = [-np.inf] + quantiles + [np.inf]
            labels = ['Q1', 'Q2', 'Q3', 'Q4']
            binned = pd.cut(series, bins=edges, labels=labels, include_lowest=True)
            stats = feature_df.assign(_bin=binned).groupby('_bin', observed=True)['home_team_won'].agg(['count', 'sum', 'mean']).round(3)
            bin_rows = []
            for label in labels:
                if label in stats.index:
                    row = stats.loc[label]
                    bin_rows.append([
                        label,
                        count_with_row_pct(int(row['count']), len(feature_df)),
                        count_with_row_pct(int(row['sum']), len(feature_df)),
                        f"{row['mean']:.1%}",
                    ])
            w(markdown_table(["Bin", "Count", "Home wins", "Win rate"], bin_rows))
            w("")

        rows, _ = summarize_feature_importance(model, X_test, feature_cols, phase_indices)
        if rows:
            w("Representative directional tendencies (background context):")
            for name, importance, idx in rows[:8]:
                phase_name = next(
                    phase for phase, idxs in phase_indices.items() if idx in idxs
                ) if idx is not None else 'global'
                w(f"  {name:<30} abs_grad={importance:>7.4f}  phase={phase_name}")
        w("")
        w("Interpretation:")
        w("  - these are background feature trends, not model coefficients")
        w("  - positive/negative direction is contextual only")
        w("  - the actual prediction uses learned phase interactions and hidden representations")
    else:
        w("  No feature table data was available for this checkpoint.")
    w("")

    # ── Hyperparameter tuning summary ─────────────────────────────────────
    w("PHASE NN HYPERPARAMETER SEARCH SUMMARY")
    w("=" * 60)
    w("Historical tuning result only: this summary reflects the best config found in a previous sweep, not necessarily the checkpoint currently loaded.")
    tuning_report = find_latest_phase_tuning_report(PROJECT_ROOT / 'reports')
    if tuning_report:
        w(f"Saved tuning report: {tuning_report.name}")
        w("Recent sweep summary:")
        with tuning_report.open('r', encoding='utf-8') as fh:
            preview = [line.rstrip() for line in fh.readlines() if line.strip()]
        for line in preview[-12:]:
            w(f"  {line}")
    else:
        w("  No saved Phase NN sweep report was found.")
        w("  Run: python3 pipelines/tune_phase_nn.py")
        w("  This report will then include the best validation loss / accuracy grid for the phase model.")
    w("")

    # ── Settings summary ──────────────────────────────────────────────────
    w("PHASE NN HYPERPARAMETER SETTINGS (current checkpoint)")
    w("=" * 60)
    w(f"  PHASE_NN_HIDDEN_DIM:              {checkpoint_meta.get('hidden_dim', settings.PHASE_NN_HIDDEN_DIM)}")
    w(f"  PHASE_NN_N_LAYERS:                {checkpoint_meta.get('n_layers', settings.PHASE_NN_N_LAYERS)}")
    w(f"  PHASE_NN_FUSION_DIM:              {checkpoint_meta.get('fusion_dim', settings.PHASE_NN_FUSION_DIM)}")
    w(f"  PHASE_NN_DROPOUT:                 {checkpoint_meta.get('dropout', settings.PHASE_NN_DROPOUT)}")
    w(f"  PHASE_NN_MAX_EPOCHS:              {settings.PHASE_NN_MAX_EPOCHS}")
    w(f"  PHASE_NN_LR:                      {settings.PHASE_NN_LR}")
    w(f"  PHASE_NN_WEIGHT_DECAY:            {settings.PHASE_NN_WEIGHT_DECAY}")
    w(f"  PHASE_NN_BCE_LAMBDA:              {settings.PHASE_NN_BCE_LAMBDA}")
    w(f"  PHASE_NN_EARLY_STOPPING_PATIENCE: {settings.PHASE_NN_EARLY_STOPPING_PATIENCE}")
    w(f"  ROLLING_WINDOW:                   {settings.ROLLING_WINDOW}")
    w(f"  DECAY_FACTOR:                     {settings.DECAY_FACTOR}")
    w(f"  TEST_SIZE:                        {settings.TEST_SIZE}")
    w(f"  RANDOM_STATE:                     {settings.RANDOM_STATE}")
    w(f"  CHECKPOINT_PROFILE:               {checkpoint_meta.get('profile', 'unknown')}")
    w(f"  CHECKPOINT_PHASES:                {', '.join(checkpoint_meta.get('phase_names', [])) or 'none'}")
    w("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help='Save report to reports/ directory')
    args = parser.parse_args()

    print("Loading model and data...")
    settings = Settings()
    metrics_path = settings.PHASE_MODEL_DIR / 'phase_model_metrics.json'
    model, calibrator, feature_cols, phase_indices, margin_mean, margin_std, metrics_v2, settings, checkpoint_meta = load_model_and_data(metrics_path)

    print("Rebuilding train/test split for analysis...")
    (X_train, X_test, y_train, y_test,
     test_meta, m_test_raw, _, _,
     total_matches, x_raw, y_all) = rebuild_test_split(settings)

    expected_cols = len(feature_cols)
    X_train = align_matrix_to_feature_count(X_train, expected_cols)
    X_test = align_matrix_to_feature_count(X_test, expected_cols)

    print("Generating report...\n")
    report_v2 = generate_report(
        model, calibrator, feature_cols, phase_indices,
        margin_mean, margin_std, metrics_v2, settings,
        X_train, X_test, y_train, y_test,
        m_test_raw, total_matches, x_raw, y_all,
        report_version=f"Phase NN {settings.PHASE_MODEL_VERSION}",
        metrics_source=str(metrics_path.relative_to(PROJECT_ROOT)),
        checkpoint_meta=checkpoint_meta,
        test_meta=test_meta,
    )

    print(report_v2)

    if args.save:
        month_tag = datetime.now().strftime('%m-%y')
        version_tag = settings.PHASE_MODEL_VERSION.lower()
        out_v2 = PROJECT_ROOT / 'reports' / f'phase_nn_report_{version_tag}_({month_tag}).md'
        out_v2.write_text(report_v2)
        print(f"\nSaved to {out_v2}")


if __name__ == '__main__':
    main()
