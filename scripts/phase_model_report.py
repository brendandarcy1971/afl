"""Generate a detailed training report for the Phase NN model.

Matches the format of detailed_model_report_*.txt from the logistic model.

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
from config.columns import PHASE_FEATURES
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).parent.parent


def bar(val, max_val=1.0, width=30):
    filled = int(round(val / max_val * width)) if max_val > 0 else 0
    return '█' * filled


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

    # ── Dataset overview ─────────────────────────────────────────────────
    w("DATASET OVERVIEW & COVERAGE")
    w("=" * 60)
    rid_map_path = settings.PROCESSED_VERSION_DIR / 'rid_map.json'
    rid_to_year = {v: int(k) // 100 for k, v in json.load(open(rid_map_path)).items()}
    year_min = rid_to_year.get(int(x_raw['rid'].min()), 0)
    year_max = rid_to_year.get(int(x_raw['rid'].max()), 0)
    w(f"Full Dataset:")
    w(f"  Total Matches:          {total_matches:,}")
    w(f"  Year Range:             {year_min}-{year_max}")
    w(f"")
    n_train, n_test = len(X_train), len(X_test)
    test_home_wins = int(y_test.sum())
    w(f"Train/Test Split:")
    w(f"  Training set:           {n_train:,} matches ({100*n_train/(n_train+n_test):.1f}%)")
    w(f"  Test set:               {n_test:,} matches ({100*n_test/(n_train+n_test):.1f}%)")
    w(f"  Test home wins:         {test_home_wins:,} ({100*test_home_wins/n_test:.1f}%)")
    w(f"  Test away wins:         {n_test - test_home_wins:,} ({100*(n_test-test_home_wins)/n_test:.1f}%)")
    w("")

    # ── Architecture ─────────────────────────────────────────────────────
    w("MODEL ARCHITECTURE")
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
    w("PERFORMANCE METRICS")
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
    w("NAIVE BASELINE ESTIMATORS (Test Set)")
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
    w("CUMULATIVE ACCURACY LIFT CHART")
    w("=" * 65)
    w(f"Top %  | Predicted  | Actual   | Volume  | Chart")
    w(f"-------|------------|----------|---------|" + "-" * 35)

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
        label = "Final" if pct == 100 else f"  {pct}%"
        flag  = "🟢" if pred_acc >= home_rate else "🔴"
        w(f" {label:>5}  |  {100*pred_conf:6.1f}%   | {flag} {100*pred_acc:5.1f}%  |  {n:6,} | {bar(pred_acc, 1.0, 30)}")

    w(f"-------|------------|----------|---------|" + "-" * 35)
    w(f"Baseline (home wins): {100*home_rate:.1f}%")
    w(f"Overall model accuracy: {100*metrics['test_accuracy']:.1f}%")
    w("")

    # ── Calibration ───────────────────────────────────────────────────────
    w("CALIBRATION ANALYSIS")
    w("=" * 60)
    calib = metrics.get('calibration', {})
    uncalib = calib.get('uncalibrated', {})
    isotonic = calib.get('isotonic', {})

    w(f"Calibration by Probability Bins (after isotonic calibration):")
    w(f"Bin Range    | Predicted | Actual | Count | Calibration")
    w(f"-------------------------------------------------------")
    if isotonic.get('calibration_curve'):
        prob_pred = isotonic['calibration_curve']['prob_pred']
        prob_true = isotonic['calibration_curve']['prob_true']
        n_per_bin = n_test // len(prob_pred)
        for pp, pt in zip(prob_pred, prob_true):
            lo = max(0.0, pp - 0.05)
            hi = min(1.0, pp + 0.05)
            ratio = pt / pp if pp > 0 else 0
            w(f"{lo:.1f}-{hi:.1f}    |     {pp:.3f} |  {pt:.3f} | ~{n_per_bin:4d} |       {ratio:.3f}")
    w("")
    w(f"Overall Calibration Metrics:")
    w(f"  Mean Predicted Probability: {float(np.mean(cal_probs)):.4f}")
    w(f"  Mean Actual Win Rate:       {float(np.mean(y_test)):.4f}")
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

    # ── Phase feature breakdown ───────────────────────────────────────────
    w("PHASE FEATURE BREAKDOWN")
    w("=" * 60)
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
    w(f"{'Decile':<10} {'Pred margin':>12} {'Actual margin':>14} {'Error':>8} {'N':>6}")
    w(f"{'─'*55}")
    order_conf = np.argsort(-confidence)
    decile_size = n_test // 10
    for d in range(10):
        idx = order_conf[d * decile_size:(d + 1) * decile_size]
        pm  = float(np.mean(pred_margin[idx]))
        am  = float(np.mean(m_test_raw[idx]))
        err = float(np.mean(np.abs(errors[idx])))
        w(f"  {d+1:>2} (top {(d+1)*10:>3}%)  {pm:>+10.1f}   {am:>+12.1f}   {err:>7.1f}   {len(idx):>5}")
    w("")
    w(f"Overall margin stats:")
    w(f"  MAE:              {metrics['margin_mae']:.1f} pts")
    w(f"  RMSE:             {metrics['margin_rmse']:.1f} pts")
    w(f"  Avg sigma:        {metrics['avg_predicted_sigma']:.1f} pts  (model's own uncertainty estimate)")
    w(f"  Actual std:       {float(np.std(m_test_raw)):.1f} pts")
    w(f"  Mean actual:      {float(np.mean(m_test_raw)):+.1f} pts  (home advantage)")
    w("")

    # ── Settings summary ──────────────────────────────────────────────────
    w("HYPERPARAMETER SETTINGS")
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
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out = PROJECT_ROOT / 'reports' / f'phase_model_report_{ts}.txt'
        out.write_text(report)
        print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()
