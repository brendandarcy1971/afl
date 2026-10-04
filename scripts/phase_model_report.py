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
from config.columns import PHASE_FEATURES, FEATURE_BINARY, FEATURE_CONTINUOUS
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).parent.parent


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


def load_model_and_data():
    settings = Settings()
    v2_dir = settings.PHASE_MODEL_DIR

    checkpoint = torch.load(v2_dir / 'phase_model.pt', map_location='cpu', weights_only=False)
    phase_indices = checkpoint['phase_feature_indices']
    feature_cols = checkpoint['feature_cols']
    margin_mean = checkpoint.get('margin_mean', 0.0)
    margin_std = checkpoint.get('margin_std', 1.0)
    hidden_dim = checkpoint['hidden_dim']
    dropout = checkpoint.get('dropout', 0.1)
    n_layers = checkpoint.get('n_layers', 2)
    fusion_dim = checkpoint.get('fusion_dim', 16)

    model = PhaseNN(
        phase_feature_indices=phase_indices,
        hidden_dim=hidden_dim,
        dropout=dropout,
        n_layers=n_layers,
        fusion_dim=fusion_dim,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    import joblib
    imputer = joblib.load(v2_dir / 'imputer.pkl')
    scaler  = joblib.load(v2_dir / 'scaler.pkl')

    calib_path = v2_dir / f"calibrator_{settings.CALIBRATION_METHOD}.pkl"
    calibrator = joblib.load(calib_path) if calib_path.exists() else None

    metrics = json.loads((v2_dir / 'phase_model_metrics.json').read_text())

    return model, calibrator, feature_cols, phase_indices, margin_mean, margin_std, metrics, settings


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
     _, _) = train_test_split(
        X_arr, y_array, y_margin_norm, y_margin, X.index,
        test_size=settings.TEST_SIZE,
        stratify=y_array,
        random_state=settings.RANDOM_STATE,
    )

    # Also return full dataset stats
    total_matches = len(X_arr)

    return (X_train, X_test, y_train, y_test,
            m_test_raw, margin_mean, margin_std,
            total_matches, x, y_array)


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


def generate_report(model, calibrator, feature_cols, phase_indices,
                    margin_mean, margin_std, metrics, settings,
                    X_train, X_test, y_train, y_test,
                    m_test_raw, total_matches, x_raw, y_all):
    lines = []
    w = lines.append

    generated_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    w(f"Generated Timestamp: {generated_ts}")
    w("")
    w("PHASE NN MODEL REPORT")
    w("=" * 80)
    w(f"Version: Phase NN v2")
    w(f"Generated: {generated_ts}")
    w("")

    # ── Dataset overview ─────────────────────────────────────────────────
    w("📊 DATASET OVERVIEW & COVERAGE")
    w("=" * 60)
    rid_map_path = settings.PROCESSED_VERSION_DIR / 'rid_map.json'
    rid_to_year = {v: int(k) // 100 for k, v in json.load(open(rid_map_path)).items()}
    year_min = rid_to_year.get(int(x_raw['rid'].min()), 0)
    year_max = rid_to_year.get(int(x_raw['rid'].max()), 0)
    w(f"Full Dataset:")
    w(f"  Total Matches:          {count_with_row_pct(total_matches, total_matches)}")
    w(f"  Year Range:             {year_min}-{year_max}")
    w(f"")
    n_train, n_test = len(X_train), len(X_test)
    test_home_wins = int(y_test.sum())
    w(f"Train/Test Split:")
    w(f"  Training set:           {count_with_row_pct(n_train, n_train + n_test)}")
    w(f"  Test set:               {count_with_row_pct(n_test, n_train + n_test)}")
    w(f"  Test home wins:         {count_with_row_pct(test_home_wins, n_test)}")
    w(f"  Test away wins:         {count_with_row_pct(n_test - test_home_wins, n_test)}")
    w("")

    # ── Architecture ─────────────────────────────────────────────────────
    w("🏗️ MODEL ARCHITECTURE")
    w("=" * 60)
    w(f"Model Type:             Phase Neural Network")
    w(f"Architecture:           5-phase sub-networks + margin/sigma heads")
    w(f"Hidden Dim per Phase:   {settings.PHASE_NN_HIDDEN_DIM}")
    w(f"Hidden Layers per Phase:{settings.PHASE_NN_N_LAYERS}")
    w(f"Fusion Head Dim:        {settings.PHASE_NN_FUSION_DIM}")
    w(f"Dropout:                {settings.PHASE_NN_DROPOUT}")
    w(f"Max Epochs:             {settings.PHASE_NN_MAX_EPOCHS}")
    w(f"Learning Rate:          {settings.PHASE_NN_LR}")
    w(f"Weight Decay:           {settings.PHASE_NN_WEIGHT_DECAY}")
    w(f"BCE Lambda:             {settings.PHASE_NN_BCE_LAMBDA}")
    w(f"Early Stopping:         {settings.PHASE_NN_EARLY_STOPPING_PATIENCE} epochs patience")
    w(f"Rolling Window:         {settings.ROLLING_WINDOW} games")
    w(f"Exponential Decay:      {settings.USE_EXPONENTIAL_DECAY}  (factor={settings.DECAY_FACTOR})")
    w(f"Total Input Features:   {len(feature_cols)}")
    w(f"Margin Normalisation:   mean={margin_mean:.2f}, std={margin_std:.2f}")
    w("")
    w("Phase Sub-networks:")
    for phase, idxs in phase_indices.items():
        feat_names = PHASE_FEATURES.get(phase, [])
        w(f"  {phase:<14}  {len(idxs)} features: {', '.join(feat_names)}")
    w("")

    # ── Performance metrics ───────────────────────────────────────────────
    w("🎯 PERFORMANCE METRICS")
    w("=" * 60)
    w(f"Training Set Performance:")
    w(f"  Accuracy:    {metrics['train_accuracy']:.4f}")
    w(f"  Log Loss:    {metrics['train_log_loss']:.4f}")
    w(f"")
    w(f"Test Set Performance:")
    w(f"  Accuracy:    {metrics['test_accuracy']:.4f}")
    w(f"  Log Loss:    {metrics['test_log_loss']:.4f}")
    w(f"")
    gap = metrics['train_accuracy'] - metrics['test_accuracy']
    gap_flag = "✅ Excellent generalization" if abs(gap) < 0.005 else ("✅ Good" if abs(gap) < 0.015 else "⚠️  Check for overfitting")
    w(f"Model Generalization:")
    w(f"  Train-Test Accuracy Gap: {gap:+.4f}  {gap_flag}")
    w("")
    w(f"High Confidence Predictions:")
    w(f"  Top 10% Accuracy: {metrics['top_10_percent_accuracy']:.2f}%")
    w(f"  Top 30% Accuracy: {metrics['top_30_percent_accuracy']:.2f}%")
    w("")
    w(f"Margin Prediction:")
    w(f"  MAE:               {metrics['margin_mae']:.1f} pts")
    w(f"  RMSE:              {metrics['margin_rmse']:.1f} pts")
    w(f"  Avg predicted sigma: {metrics['avg_predicted_sigma']:.1f} pts")
    sigma_ratio = metrics['avg_predicted_sigma'] / metrics['margin_rmse']
    sigma_flag = "✅ Well-matched" if 0.85 < sigma_ratio < 1.15 else "⚠️  Mis-matched"
    w(f"  Sigma/RMSE ratio:  {sigma_ratio:.2f}  {sigma_flag}")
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
    w(table_shape_line(10, 6))
    w(f"Top %  | Predicted  | Actual   | Lift | Volume  | Chart")
    w(f"-------|------------|----------|------|---------|" + "-" * 35)
    w("Lift = actual accuracy / naive home-win baseline")
    w("NOTE: this lift table uses the TEST set.")

    with torch.no_grad():
        X_t = torch.FloatTensor(X_test)
        raw_probs = model.predict_proba(X_test)

    # Calibrate
    if calibrator is not None:
        if hasattr(calibrator, 'predict_proba'):
            cal_probs = calibrator.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
        else:
            cal_probs = calibrator.predict(raw_probs)
    else:
        cal_probs = raw_probs

    confidence = np.maximum(cal_probs, 1 - cal_probs)
    order = np.argsort(-confidence)

    for pct in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        n = max(1, int(n_test * pct / 100))
        top_idx = order[:n]
        pred_win = cal_probs[top_idx]
        actual   = y_test[top_idx]
        pred_acc = float(np.mean(pred_win >= 0.5) * 0 + np.mean(np.round(pred_win) == actual))
        # predicted confidence = mean of max(p, 1-p)
        pred_conf = float(np.mean(np.maximum(pred_win, 1 - pred_win)))
        lift = pred_acc / max(home_rate, 1e-9)
        label = "Final" if pct == 100 else f"  {pct}%"
        flag  = "🟢" if pred_acc >= home_rate else "🔴"
        volume_label = count_with_row_pct(n, n_test)
        w(f" {label:>5}  |  {100*pred_conf:6.1f}%   | {flag} {100*pred_acc:5.1f}%  | {lift:5.2f}x | {volume_label:<24} | {bar(pred_acc, 1.0, 30)}")

    w(f"-------|------------|----------|------|---------|" + "-" * 35)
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
    w(table_shape_line(len(bins), 5))
    w(f"Bin Range    | Predicted | Actual | Count | Calibration")
    w(f"-------------------------------------------------------")
    for lo, hi, pred_mean, actual_mean, n, ratio in bins:
        count_label = count_with_row_pct(n, n_test)
        w(f"{lo:.1f}-{hi:.1f}    |     {pred_mean:.3f} |  {actual_mean:.3f} | {count_label:<24} |       {ratio:.3f}")
    w("")
    w(f"Overall Calibration Metrics:")
    w(f"  Mean Predicted Probability: {float(np.mean(cal_probs)):.4f}")
    w(f"  Mean Actual Win Rate:       {float(np.mean(y_test)):.4f}")
    w(f"  Calibration Ratio:          {float(np.mean(y_test) / np.mean(cal_probs)):.4f}")
    w("")
    w(f"{'─'*60}")
    w(f"CALIBRATION METHOD COMPARISON")
    w(f"{'─'*60}")
    w(f"{'Method':<20} {'ECE':<10} {'MCE':<10} {'Brier':<10} {'Log Loss'}")
    w(f"{'─'*60}")
    if uncalib:
        w(f"{'Uncalibrated':<20} {uncalib.get('ece',0):.4f}     {uncalib.get('mce',0):.4f}     {uncalib.get('brier',0):.4f}     {uncalib.get('log_loss',0):.4f}")
    if isotonic:
        w(f"{'Isotonic':<20} {isotonic.get('ece',0):.4f}     {isotonic.get('mce',0):.4f}     {isotonic.get('brier',0):.4f}     {isotonic.get('log_loss',0):.4f}")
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
        n_top = min(15, len(rows))
        w(table_shape_line(n_top, 3))
        w(f"{'Feature':<32} {'Abs grad':>10}  {'Phase'}")
        w(f"{'─'*60}")
        for name, importance, idx in rows[:15]:
            phase_name = next(
                phase for phase, idxs in phase_indices.items() if idx in idxs
            ) if idx is not None else 'global'
            w(f"  {name:<30} {importance:>9.4f}  {phase_name}")
    else:
        w("  No feature-attribution data available for this checkpoint.")
    w("")

    # ── Phase feature breakdown ───────────────────────────────────────────
    w("PHASE FEATURE BREAKDOWN")
    w("=" * 60)
    w(table_shape_line(len(PHASE_FEATURES) + 1, 3))
    w(f"{'Phase':<16} {'Features':>8}  Columns")
    w(f"{'─'*60}")
    total_feats = 0
    for phase, feat_names in PHASE_FEATURES.items():
        idxs = phase_indices.get(phase, [])
        w(f"  {phase:<14}  {len(idxs):>3} cols   {', '.join(feat_names)}")
        total_feats += len(idxs)
    w(f"  {'TOTAL':<14}  {total_feats:>3} cols   (of {len(feature_cols)} total input features)")
    w("")

    # ── Phase score summary on test set ──────────────────────────────────
    w("PHASE SCORE ANALYSIS (Test Set)")
    w("=" * 60)
    w("Mean absolute phase score by phase (higher = more decisive predictions):")
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test)
        phase_scores_dict = model.phase_scores_numpy(X_test)

    w(table_shape_line(len(PhaseNN.PHASE_NAMES), 5))
    w(f"{'Phase':<16} {'Mean |score|':>12}  {'Std':>8}  {'Home adv%':>10}  Bar")
    w(f"{'─'*65}")
    for phase in PhaseNN.PHASE_NAMES:
        scores = phase_scores_dict.get(phase, np.zeros(len(X_test)))
        mean_abs = float(np.mean(np.abs(scores)))
        std_s    = float(np.std(scores))
        home_pct = float(np.mean(scores > 0) * 100)
        w(f"  {phase:<14}  {mean_abs:>10.3f}   {std_s:>8.3f}   {home_pct:>8.1f}%  {bar(mean_abs, 0.5, 25)}")
    w("")

    # ── Margin prediction analysis ────────────────────────────────────────
    w("MARGIN PREDICTION ANALYSIS (Test Set)")
    w("=" * 60)
    with torch.no_grad():
        pred_margin_norm, pred_sigma_norm = model.predict_margin_sigma(X_test)
    pred_margin = pred_margin_norm * margin_std + margin_mean
    pred_sigma  = pred_sigma_norm  * margin_std

    errors = pred_margin - m_test_raw
    w(f"Predicted vs Actual Margin by Confidence Decile:")
    w(table_shape_line(10, 5))
    w(f"{'Decile':<10} {'Pred margin':>12} {'Actual margin':>14} {'Error':>8} {'N':>6}")
    w(f"{'─'*55}")
    order_conf = np.argsort(-confidence)
    decile_size = n_test // 10
    for d in range(10):
        idx = order_conf[d * decile_size:(d + 1) * decile_size]
        pm  = float(np.mean(pred_margin[idx]))
        am  = float(np.mean(m_test_raw[idx]))
        err = float(np.mean(np.abs(errors[idx])))
        decile_count = count_with_row_pct(len(idx), n_test)
        w(f"  {d+1:>2} (top {(d+1)*10:>3}%)  {pm:>+10.1f}   {am:>+12.1f}   {err:>7.1f}   {decile_count}")
    w("")
    w(f"Overall margin stats:")
    w(f"  MAE:              {metrics['margin_mae']:.1f} pts")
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
        k = cv.get('n_folds') or cv.get('folds') or 'N/A'
        acc_mean = cv.get('test_accuracy_mean') or cv.get('mean_test_accuracy')
        acc_std = cv.get('test_accuracy_std') or cv.get('std_test_accuracy')
        ll_mean = cv.get('test_log_loss_mean') or cv.get('mean_test_log_loss')
        ll_std = cv.get('test_log_loss_std') or cv.get('std_test_log_loss')
        w(f"Saved CV summary detected (folds={k}).")
        if acc_mean is not None:
            std_txt = f" ± {acc_std:.4f}" if isinstance(acc_std, (int, float)) else ""
            w(f"  Test accuracy: {float(acc_mean):.4f}{std_txt}")
        if ll_mean is not None:
            std_txt = f" ± {ll_std:.4f}" if isinstance(ll_std, (int, float)) else ""
            w(f"  Test log loss: {float(ll_mean):.4f}{std_txt}")
    else:
        boot = bootstrap_classification_metrics(y_test, cal_probs, n_boot=200, seed=settings.RANDOM_STATE)
        w("Saved fold-level CV metrics were not found for this checkpoint.")
        w("Using holdout bootstrap (200 resamples) to provide a completeness stability summary:")
        w(table_shape_line(3, 4))
        w(f"{'Metric':<20} {'Mean':>8} {'Std':>8} {'90% interval':>20}")
        w(f"{'-'*60}")
        for label, key in [
            ("Accuracy", 'accuracy'),
            ("Top 30% accuracy", 'top30_accuracy'),
            ("Log loss", 'log_loss'),
        ]:
            stats = boot[key]
            w(
                f"{label:<20} {stats['mean']:>8.4f} {stats['std']:>8.4f} "
                f"[{stats['p05']:.4f}, {stats['p95']:.4f}]"
            )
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

    w(table_shape_line(5 if logistic_test_acc_pct is not None else 4, 3))
    w(f"{'Model':<20} {'Test Acc':>10} {'Top 30% Acc':>14}")
    w(f"{'-'*48}")
    w(f"{'Phase NN':<20} {phase_test_acc_pct:>9.2f}% {phase_top30:>13.2f}%")
    if logistic_test_acc_pct is not None and logistic_top30 is not None:
        w(f"{'Logistic v1':<20} {logistic_test_acc_pct:>9.2f}% {logistic_top30:>13.2f}%")
    w(f"{'Always Home':<20} {baseline_home_pct:>9.2f}% {'-':>14}")
    w(f"{'Random':<20} {baseline_random_pct:>9.2f}% {'-':>14}")
    w(f"{'Always Away':<20} {baseline_away_pct:>9.2f}% {'-':>14}")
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
                w(table_shape_line(sum(1 for value in [False, True] if value in stats.index), 4))
                w(f"  {'Value':<15} | {'Count':>8} | {'Home Wins':>10} | {'Win Rate':>10}")
                w(f"  {'-'*15}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}")
                for value in [False, True]:
                    if value in stats.index:
                        row = stats.loc[value]
                        label = 'No Travel' if value is False else 'Travel'
                        row_count = int(row['count'])
                        row_wins = int(row['sum'])
                        count_label = count_with_row_pct(row_count, len(feature_df))
                        wins_label = count_with_row_pct(row_wins, len(feature_df))
                        w(f"  {label:<15} | {count_label:>24} | {wins_label:>24} | {row['mean']:>9.1%}")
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
            w(table_shape_line(len(stats.index), 4))
            w(f"  {'Bin':<15} | {'Count':>8} | {'Home Wins':>10} | {'Win Rate':>10}")
            w(f"  {'-'*15}-+-{'-'*8}-+-{'-'*10}-+-{'-'*10}")
            for label in labels:
                if label in stats.index:
                    row = stats.loc[label]
                    row_count = int(row['count'])
                    row_wins = int(row['sum'])
                    count_label = count_with_row_pct(row_count, len(feature_df))
                    wins_label = count_with_row_pct(row_wins, len(feature_df))
                    w(f"  {label:<15} | {count_label:>24} | {wins_label:>24} | {row['mean']:>9.1%}")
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
    w(f"  PHASE_NN_HIDDEN_DIM:              {settings.PHASE_NN_HIDDEN_DIM}")
    w(f"  PHASE_NN_N_LAYERS:                {settings.PHASE_NN_N_LAYERS}")
    w(f"  PHASE_NN_FUSION_DIM:              {settings.PHASE_NN_FUSION_DIM}")
    w(f"  PHASE_NN_DROPOUT:                 {settings.PHASE_NN_DROPOUT}")
    w(f"  PHASE_NN_MAX_EPOCHS:              {settings.PHASE_NN_MAX_EPOCHS}")
    w(f"  PHASE_NN_LR:                      {settings.PHASE_NN_LR}")
    w(f"  PHASE_NN_WEIGHT_DECAY:            {settings.PHASE_NN_WEIGHT_DECAY}")
    w(f"  PHASE_NN_BCE_LAMBDA:              {settings.PHASE_NN_BCE_LAMBDA}")
    w(f"  PHASE_NN_EARLY_STOPPING_PATIENCE: {settings.PHASE_NN_EARLY_STOPPING_PATIENCE}")
    w(f"  ROLLING_WINDOW:                   {settings.ROLLING_WINDOW}")
    w(f"  DECAY_FACTOR:                     {settings.DECAY_FACTOR}")
    w(f"  TEST_SIZE:                        {settings.TEST_SIZE}")
    w(f"  RANDOM_STATE:                     {settings.RANDOM_STATE}")
    w("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help='Save report to reports/ directory')
    args = parser.parse_args()

    print("Loading model and data...")
    model, calibrator, feature_cols, phase_indices, margin_mean, margin_std, metrics, settings = load_model_and_data()

    print("Rebuilding train/test split for analysis...")
    (X_train, X_test, y_train, y_test,
     m_test_raw, _, _,
     total_matches, x_raw, y_all) = rebuild_test_split(settings)

    print("Generating report...\n")
    report = generate_report(
        model, calibrator, feature_cols, phase_indices,
        margin_mean, margin_std, metrics, settings,
        X_train, X_test, y_train, y_test,
        m_test_raw, total_matches, x_raw, y_all,
    )

    print(report)

    if args.save:
        month_tag = datetime.now().strftime('%m-%y')
        out = PROJECT_ROOT / 'reports' / f'phase_nn_report_({month_tag}).md'
        out.write_text(report)
        print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()
