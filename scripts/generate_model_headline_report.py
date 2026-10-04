#!/usr/bin/env python3
"""Generate a one-page headline summary table across logistic and Phase NN models."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings
from config.columns import FEATURE_BINARY, FEATURE_CONTINUOUS, PHASE_FEATURES
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator

V1_METRICS = PROJECT_ROOT / "data" / "processed" / "v1" / "model_metrics.json"
V2_METRICS = PROJECT_ROOT / "data" / "processed" / "v2" / "phase_model_metrics.json"
V1_TUNING = PROJECT_ROOT / "data" / "processed" / "v1" / "hyperparameter_tuning_results.json"
PHASE_TUNING_GLOB = "phase_nn_tuning_*.json"
PHASE_TUNING_TXT_GLOB = "phase_nn_tuning_*.txt"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def pct(v: Any) -> str:
    if v is None:
        return "-"
    return f"{float(v) * 100.0:.2f}%"


def num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "-"
    return f"{float(v):.{digits}f}"


def get_calibration(metrics: dict[str, Any]) -> tuple[str, str, str]:
    cal = metrics.get("calibration", {}) or {}
    iso = cal.get("isotonic", {}) or {}
    if iso:
        return num(iso.get("ece"), 4), num(iso.get("brier"), 4), num(iso.get("log_loss"), 4)
    return "-", "-", "-"


def month_stamp() -> str:
    return datetime.now().strftime("(%m-%y)")


def find_latest_phase_tuning_json() -> Path | None:
    report_dir = PROJECT_ROOT / "reports"
    if not report_dir.exists():
        return None
    candidates = sorted(report_dir.glob(PHASE_TUNING_GLOB))
    return candidates[-1] if candidates else None


def find_latest_phase_tuning_txt() -> Path | None:
    report_dir = PROJECT_ROOT / "reports"
    if not report_dir.exists():
        return None
    candidates = sorted(report_dir.glob(PHASE_TUNING_TXT_GLOB))
    return candidates[-1] if candidates else None


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return payload if isinstance(payload, list) else []


def phase_checkpoint_config(settings: Settings) -> str:
    return (
        f"hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, "
        f"fusion={settings.PHASE_NN_FUSION_DIM}, drop={settings.PHASE_NN_DROPOUT}, "
        f"lr={settings.PHASE_NN_LR}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA}"
    )


def logistic_used_config(settings: Settings) -> str:
    model_path = settings.PROCESSED_VERSION_DIR / "model.pkl"
    try:
        import joblib

        model = joblib.load(model_path)
        estimator = model.named_steps.get("logisticmodell1") if hasattr(model, "named_steps") else None
        if estimator is not None:
            return (
                f"lr={estimator.eta}, batch={estimator.batch_size}, iter={estimator.tau_max}, "
                f"l1={estimator.l1}, l2i={estimator.l2_intercept}, conf_pct={estimator.confidence_percentile}"
            )
    except Exception:
        pass

    # Fallback to current settings if model artifact cannot be read.
    return (
        f"lr={settings.LEARNING_RATE}, batch={settings.BATCH_SIZE}, iter={settings.MAX_ITERATIONS}, "
        f"l1={settings.L1_REGULARIZATION}, l2i={settings.L2_INTERCEPT}, conf_pct={settings.CONFIDENCE_PERCENTILE}"
    )


def derive_sample_sizes(settings: Settings) -> tuple[str, str, str]:
    ydf_path = settings.PROCESSED_VERSION_DIR / "ydf.parquet"
    if not ydf_path.exists():
        return "-", "-", "-"
    try:
        ydf = pd.read_parquet(ydf_path)
        if "mid" in ydf.columns:
            ydf = ydf[ydf["mid"] > 300]
        total = int(len(ydf))
        test = int(round(total * settings.TEST_SIZE))
        train = max(0, total - test)
        return f"{total:,}", f"{train:,}", f"{test:,}"
    except Exception:
        return "-", "-", "-"


def derive_feature_counts(settings: Settings) -> tuple[str, str]:
    v1_raw = len(FEATURE_CONTINUOUS) + len(FEATURE_BINARY)
    v1_text = f"raw={v1_raw} (cont={len(FEATURE_CONTINUOUS)}, bin={len(FEATURE_BINARY)})"

    phase_cols_path = settings.PHASE_MODEL_DIR / "feature_cols.json"
    if not phase_cols_path.exists():
        return v1_text, "-"
    try:
        feature_cols = json.loads(phase_cols_path.read_text(encoding="utf-8"))
        if not isinstance(feature_cols, list):
            return v1_text, "-"
        phase_feat_total = sum(len(v) for v in PHASE_FEATURES.values())
        return v1_text, f"model={len(feature_cols)} (phase spec={phase_feat_total})"
    except Exception:
        return v1_text, "-"


def list_features(settings: Settings) -> tuple[list[str], list[str]]:
    logistic_features = list(dict.fromkeys(list(FEATURE_CONTINUOUS) + list(FEATURE_BINARY)))

    phase_cols_path = settings.PHASE_MODEL_DIR / "feature_cols.json"
    if not phase_cols_path.exists():
        return logistic_features, []
    try:
        feature_cols = json.loads(phase_cols_path.read_text(encoding="utf-8"))
        if isinstance(feature_cols, list):
            return logistic_features, [str(c) for c in feature_cols]
    except Exception:
        pass
    return logistic_features, []


def cv_summary(metrics: dict[str, Any]) -> tuple[str, str]:
    cv = metrics.get("cross_validation", {}) or {}
    if not isinstance(cv, dict) or not cv:
        return "-", "-"

    acc_mean = cv.get("test_accuracy_mean")
    acc_std = cv.get("test_accuracy_std")
    ll_mean = cv.get("test_log_loss_mean")
    ll_std = cv.get("test_log_loss_std")

    # Compatibility with nested CV structure used by logistic v1 metrics.
    stats = cv.get("cv_statistics", {}) if isinstance(cv.get("cv_statistics"), dict) else {}
    val_acc = stats.get("val_accuracy", {}) if isinstance(stats.get("val_accuracy"), dict) else {}
    val_ll = stats.get("val_log_loss", {}) if isinstance(stats.get("val_log_loss"), dict) else {}
    if acc_mean is None:
        acc_mean = val_acc.get("mean")
    if acc_std is None:
        acc_std = val_acc.get("std")
    if ll_mean is None:
        ll_mean = val_ll.get("mean")
    if ll_std is None:
        ll_std = val_ll.get("std")

    acc_txt = "-"
    ll_txt = "-"
    if acc_mean is not None:
        acc_txt = f"{float(acc_mean)*100:.2f}%"
        if acc_std is not None:
            acc_txt += f" ± {float(acc_std)*100:.2f}%"
    if ll_mean is not None:
        ll_txt = f"{float(ll_mean):.4f}"
        if ll_std is not None:
            ll_txt += f" ± {float(ll_std):.4f}"
    return acc_txt, ll_txt


def phase_bootstrap_summary(metrics: dict[str, Any]) -> tuple[str, str]:
    # Fallback: compute holdout bootstrap directly from saved v2 checkpoint and data.
    try:
        settings = Settings()
        data_loader = DataLoader(settings=settings)
        data = data_loader.load_processed_data(include=["xdf", "ydf"], verbose=False)
        xdf = data["xdf"]
        ydf = data["ydf"]

        xdf = xdf[xdf["mid"] > 300].copy()
        ydf = ydf[ydf["mid"] > 300].copy()
        merged = xdf.merge(ydf[["mid", "home_team_won"]], on="mid", how="inner")
        xdf = merged.drop("home_team_won", axis=1).reset_index(drop=True)
        y = merged["home_team_won"].fillna(False).astype(int).values

        fp = FeaturePreparator(settings=settings)
        X = fp.prepare_features(xdf, fit=True, nn_mode=True)
        X_arr = X.values.astype(np.float32)

        _, X_test, _, y_test = train_test_split(
            X_arr,
            y,
            test_size=settings.TEST_SIZE,
            stratify=y,
            random_state=settings.RANDOM_STATE,
        )

        checkpoint_path = settings.PHASE_MODEL_DIR / "phase_model.pt"
        if not checkpoint_path.exists():
            return "-", "-"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = PhaseNN(
            phase_feature_indices=checkpoint["phase_feature_indices"],
            hidden_dim=checkpoint["hidden_dim"],
            dropout=checkpoint.get("dropout", settings.PHASE_NN_DROPOUT),
            n_layers=checkpoint.get("n_layers", settings.PHASE_NN_N_LAYERS),
            fusion_dim=checkpoint.get("fusion_dim", settings.PHASE_NN_FUSION_DIM),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        with torch.no_grad():
            probs = model.predict_proba(X_test)

        probs = np.asarray(probs, dtype=float)
        y_test = np.asarray(y_test, dtype=int)
        probs = np.clip(probs, 1e-9, 1 - 1e-9)

        rng = np.random.default_rng(settings.RANDOM_STATE)
        n = len(y_test)
        if n == 0:
            return "-", "-"

        acc_samples = []
        ll_samples = []
        for _ in range(200):
            idx = rng.integers(0, n, n)
            y_b = y_test[idx]
            p_b = probs[idx]
            pred_b = (p_b >= 0.5).astype(int)
            acc_samples.append(float(np.mean(pred_b == y_b)))
            ll_samples.append(float(-np.mean(y_b * np.log(p_b) + (1 - y_b) * np.log(1 - p_b))))

        acc_mean = float(np.mean(acc_samples))
        acc_std = float(np.std(acc_samples, ddof=1)) if len(acc_samples) > 1 else 0.0
        ll_mean = float(np.mean(ll_samples))
        ll_std = float(np.std(ll_samples, ddof=1)) if len(ll_samples) > 1 else 0.0
        return f"{acc_mean*100:.2f}% ± {acc_std*100:.2f}%", f"{ll_mean:.4f} ± {ll_std:.4f}"
    except Exception:
        return "-", "-"


def tuning_summary() -> tuple[str, str, str, str]:
    logistic_txt = "not found"
    phase_txt = "not found"
    logistic_detail = "-"
    phase_detail = "-"

    v1_tuning = load_json(V1_TUNING)
    best_v1 = v1_tuning.get("best_combination", {}) if isinstance(v1_tuning, dict) else {}
    if best_v1:
        logistic_txt = "found"
        logistic_detail = (
            f"L1={best_v1.get('l1_regularization', '-')}, "
            f"batch={best_v1.get('batch_size', '-')}, "
            f"top30={float(best_v1.get('top_30_accuracy', 0.0))*100:.2f}%"
            if best_v1.get("top_30_accuracy") is not None
            else f"L1={best_v1.get('l1_regularization', '-')}, batch={best_v1.get('batch_size', '-')}"
        )

    phase_tuning_path = find_latest_phase_tuning_json()
    if phase_tuning_path is not None:
        phase_txt = phase_tuning_path.name
        phase_rows = load_json_list(phase_tuning_path)
        if isinstance(phase_rows, list) and phase_rows:
            best = phase_rows[0]
            phase_detail = (
                f"loss={float(best.get('mean_log_loss', 0.0)):.4f}, "
                f"acc={float(best.get('mean_accuracy', 0.0))*100:.2f}%, "
                f"hidden={best.get('hidden_dim', '-')}, layers={best.get('n_layers', '-')}, "
                f"fusion={best.get('fusion_dim', '-')}, drop={best.get('dropout', '-')}, "
                f"lr={best.get('lr', '-')}, wd={best.get('weight_decay', '-')}, bce={best.get('bce_lambda', '-')}"
            )
        return logistic_txt, logistic_detail, phase_txt, phase_detail

    phase_tuning_txt = find_latest_phase_tuning_txt()
    if phase_tuning_txt is not None:
        phase_txt = phase_tuning_txt.name
        phase_detail = "see tuning txt report"
        return logistic_txt, logistic_detail, phase_txt, phase_detail

    settings = Settings()
    phase_txt = "checkpoint config"
    phase_detail = phase_checkpoint_config(settings)

    return logistic_txt, logistic_detail, phase_txt, phase_detail


def build_summary(v1: dict[str, Any], v2: dict[str, Any]) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    v1_ece, v1_brier, v1_cal_ll = get_calibration(v1)
    v2_ece, v2_brier, v2_cal_ll = get_calibration(v2)
    settings = Settings()
    cv_acc_v1, cv_ll_v1 = cv_summary(v1)
    cv_acc_v2, cv_ll_v2 = cv_summary(v2)
    if cv_acc_v2 == "-":
        cv_acc_v2, cv_ll_v2 = phase_bootstrap_summary(v2)
    tune_v1_state, tune_v1_detail, tune_v2_state, tune_v2_detail = tuning_summary()
    used_v1_config = logistic_used_config(settings)
    used_v2_config = phase_checkpoint_config(settings)
    sample_total, sample_train, sample_test = derive_sample_sizes(settings)
    v1_feat_text, v2_feat_text = derive_feature_counts(settings)
    logistic_feature_list, phase_feature_list = list_features(settings)

    rows = [
        ("Train Accuracy", pct(v1.get("train_accuracy")), pct(v2.get("train_accuracy"))),
        ("Test Accuracy", pct(v1.get("test_accuracy")), pct(v2.get("test_accuracy"))),
        ("Train Log Loss", num(v1.get("train_log_loss"), 4), num(v2.get("train_log_loss"), 4)),
        ("Test Log Loss", num(v1.get("test_log_loss"), 4), num(v2.get("test_log_loss"), 4)),
        ("Top 10% Accuracy", num(v1.get("top_10_percent_accuracy"), 2) + "%" if v1.get("top_10_percent_accuracy") is not None else "-", num(v2.get("top_10_percent_accuracy"), 2) + "%" if v2.get("top_10_percent_accuracy") is not None else "-"),
        ("Top 30% Accuracy", num(v1.get("top_30_percent_accuracy"), 2) + "%" if v1.get("top_30_percent_accuracy") is not None else "-", num(v2.get("top_30_percent_accuracy"), 2) + "%" if v2.get("top_30_percent_accuracy") is not None else "-"),
        ("Calibration ECE (iso)", v1_ece, v2_ece),
        ("Calibration Brier (iso)", v1_brier, v2_brier),
        ("Calibration LogLoss (iso)", v1_cal_ll, v2_cal_ll),
        ("Margin MAE (pts)", "-", num(v2.get("margin_mae"), 2)),
        ("Margin RMSE (pts)", "-", num(v2.get("margin_rmse"), 2)),
        ("Avg Pred Sigma (pts)", "-", num(v2.get("avg_predicted_sigma"), 2)),
    ]

    lines = []
    lines.append("# AFL Model Headline Summary")
    lines.append("")
    lines.append(f"Generated: {generated}")
    lines.append("")
    lines.append("| Metric | Logistic v1 | Phase NN v2 |")
    lines.append("|---|---:|---:|")
    for metric, v1_val, v2_val in rows:
        lines.append(f"| {metric} | {v1_val} | {v2_val} |")
    lines.append("")

    lines.append("## Model Settings")
    lines.append("")
    lines.append("| Parameter | Logistic v1 | Phase NN v2 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Test Size | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} |")
    lines.append(f"| Random State | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} |")
    lines.append(f"| Learning Rate | {settings.LEARNING_RATE} | {settings.PHASE_NN_LR} |")
    lines.append(f"| Main Capacity | batch={settings.BATCH_SIZE}, iter={settings.MAX_ITERATIONS} | hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} |")
    lines.append(f"| Regularization | L1={settings.L1_REGULARIZATION}, L2 intercept={settings.L2_INTERCEPT} | dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} |")
    lines.append("")

    lines.append("## Validation and Optimization")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| CV Accuracy | {cv_acc_v1} | {cv_acc_v2} |")
    lines.append(f"| CV Log Loss | {cv_ll_v1} | {cv_ll_v2} |")
    lines.append(f"| Tuning Artifact | {tune_v1_state} | {tune_v2_state} |")
    lines.append(f"| Best Tuned Config | {tune_v1_detail} | {tune_v2_detail} |")
    lines.append(f"| Used Config | {used_v1_config} | {used_v2_config} |")
    lines.append("")

    lines.append("## Algorithm and Training")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 |")
    lines.append("|---|---:|---:|")
    lines.append("| Core Algorithm | L1-regularized logistic regression | 5-phase neural network + fusion head |")
    lines.append("| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping |")
    lines.append("| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) |")
    lines.append(f"| Calibration | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} |")
    lines.append("")

    lines.append("## Data and Feature Scope")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 |")
    lines.append("|---|---:|---:|")
    lines.append("| Match Filter | mid > 300 | mid > 300 |")
    lines.append(f"| Samples (total/train/test) | {sample_total}/{sample_train}/{sample_test} | {sample_total}/{sample_train}/{sample_test} |")
    lines.append(f"| Feature Counts | {v1_feat_text} | {v2_feat_text} |")
    lines.append(f"| Binning Strategy | {settings.BINNING_METHOD} ({settings.N_QUANTILE_BINS} quantile bins) for continuous features | nn_mode preprocessing: impute + scale, no ordinal binning |")
    lines.append(f"| Rolling Features | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} |")
    lines.append("")

    lines.append("## Feature Lists")
    lines.append("")
    lines.append("Logistic v1 features:")
    if logistic_feature_list:
        lines.append(", ".join(logistic_feature_list))
    else:
        lines.append("-")
    lines.append("")
    lines.append("Phase NN v2 model features:")
    if phase_feature_list:
        lines.append(", ".join(phase_feature_list))
    else:
        lines.append("-")
    lines.append("")

    lines.append("Notes:")
    lines.append("- Accuracy metrics are percentage values.")
    lines.append("- Calibration values are from isotonic-calibrated outputs when available.")
    lines.append("- Phase margin metrics are point-based and not available for logistic v1.")
    lines.append("- When fold-level Phase NN CV metrics are not persisted in v2 metrics JSON, CV rows use a bootstrap estimate from the saved holdout split.")
    lines.append("- When no Phase NN tuning artifact exists, the report shows the current checkpoint hyperparameter settings as best available config.")
    lines.append("")

    glossary_rows = {
        "Train Accuracy": "Share of correctly predicted outcomes on the training split, reported in percent (%).",
        "Test Accuracy": "Share of correctly predicted outcomes on the held-out test split, reported in percent (%).",
        "Train Log Loss": "Average probabilistic cross-entropy error on the training split, unitless on log scale.",
        "Test Log Loss": "Average probabilistic cross-entropy error on the test split, unitless on log scale.",
        "Top 10% Accuracy": "Accuracy on the 10% most confident predictions only, reported in percent (%).",
        "Top 30% Accuracy": "Accuracy on the 30% most confident predictions only, reported in percent (%).",
        "Calibration ECE (iso)": "Expected Calibration Error after isotonic calibration; unitless probability-gap metric on [0,1] (often interpreted as percentage points when multiplied by 100).",
        "Calibration Brier (iso)": "Brier score after isotonic calibration; unitless mean squared probability error on [0,1].",
        "Calibration LogLoss (iso)": "Log loss on isotonic-calibrated probabilities; unitless on log scale.",
        "Margin MAE (pts)": "Mean absolute error for predicted winning margin, in scoreboard points (pts).",
        "Margin RMSE (pts)": "Root mean squared error for predicted winning margin, in scoreboard points (pts).",
        "Avg Pred Sigma (pts)": "Average predicted one-sigma uncertainty (standard deviation) of margin forecasts, in points (pts).",
        "Test Size": "Fraction of rows reserved for held-out testing (unitless ratio; e.g., 0.20 = 20%).",
        "Random State": "Integer seed value (unitless count) used for reproducible pseudo-random operations.",
        "Learning Rate": "Optimizer step size per update (unitless scalar).",
        "Main Capacity": "Core model capacity controls (logistic batch/iterations; phase hidden width/depth/fusion size).",
        "Regularization": "Mechanisms used to reduce overfitting (L1/L2 or dropout/weight decay/loss weighting).",
        "CV Accuracy": "Cross-validation-style or bootstrap holdout accuracy summary, reported in percent (%) with dispersion.",
        "CV Log Loss": "Cross-validation-style or bootstrap holdout log-loss summary, unitless on log scale with dispersion.",
        "Tuning Artifact": "Where optimization results were sourced from (saved sweep file or checkpoint fallback).",
        "Best Tuned Config": "Best hyperparameter combination identified by optimization artifact.",
        "Used Config": "Hyperparameter configuration actually used for the current trained checkpoint.",
        "Core Algorithm": "Primary model family used by each pipeline.",
        "Optimization Method": "Training update algorithm and regime used to fit model parameters.",
        "Training Objective": "Loss function minimized during training.",
        "Calibration": "Post-training probability calibration method.",
        "Match Filter": "Row-level eligibility filter applied before model training/evaluation.",
        "Samples (total/train/test)": "Number of match rows (count units) used overall, then split into training and test subsets.",
        "Feature Counts": "Count of modeled features and their composition.",
        "Binning Strategy": "How continuous variables were discretized or transformed before modeling.",
        "Rolling Features": "Window length in games and decay factor (unitless multiplier) for recency-weighted features.",
        "Logistic v1 features": "Input feature list used by the logistic baseline model.",
        "Phase NN v2 model features": "Input feature list consumed by the Phase NN checkpoint.",
    }

    glossary_terms = {
        "CV": "Cross-validation; repeated re-splitting/resampling to estimate out-of-sample stability (metrics usually shown as % for accuracy, unitless for log loss).",
        "bootstrap": "Resampling with replacement; dispersion is reported in the same unit as the metric (e.g., % for accuracy, unitless for log loss).",
        "L1": "Absolute-value penalty on coefficients; penalty strength is a unitless scalar.",
        "L2": "Squared-weight penalty; penalty strength is a unitless scalar.",
        "L2 intercept (l2i)": "L2 penalty applied to intercept term; unitless regularization strength.",
        "conf_pct": "Confidence fraction (0-1) of samples used for top-confidence gradient updates.",
        "hidden": "Hidden units per phase sub-network (count of units).",
        "layers": "Stacked hidden layers per phase sub-network (count of layers).",
        "fusion": "Fusion layer width (count of units).",
        "drop": "Dropout rate as a unitless fraction on [0,1].",
        "lr": "Learning rate; unitless step-size scalar.",
        "wd": "Weight decay coefficient; unitless regularization scalar.",
        "BCE": "Binary cross-entropy loss, unitless on log scale.",
        "NLL": "Negative log-likelihood, unitless on log scale.",
        "ECE": "Expected Calibration Error, unitless probability-gap on [0,1] (or percentage points when ×100).",
        "Brier": "Mean squared probability error on [0,1], unitless.",
        "LogLoss": "Logarithmic loss (cross-entropy), unitless.",
        "RMSE": "Root Mean Squared Error, in the same unit as the target variable (points for margin metrics).",
        "MAE": "Mean Absolute Error, in the same unit as the target variable (points for margin metrics).",
        "sigma": "Predicted standard deviation (uncertainty), in points for margin outputs.",
        "isotonic": "Monotonic probability calibration mapping; inputs/outputs are probabilities on [0,1].",
        "quantile bins": "Equal-frequency binning; bin edges are feature-value cut points, output bin IDs are categorical/ordinal.",
        "mid > 300": "Match identifier threshold filter; unit is raw match-id count/index.",
        "z_home_* / z_away_*": "Z-score normalized home/away feature variants.",
    }

    lines.append("## Glossary")
    lines.append("")
    merged_glossary = {**glossary_rows, **glossary_terms}
    deduped_glossary: dict[str, str] = {}
    seen_keys: set[str] = set()
    for key in sorted(merged_glossary.keys(), key=lambda s: s.casefold()):
        canonical = key.casefold()
        if canonical in seen_keys:
            continue
        seen_keys.add(canonical)
        deduped_glossary[key] = merged_glossary[key]

    lines.append("| Term | Definition |")
    lines.append("|---|---|")
    for key in deduped_glossary:
        lines.append(f"| {key} | {deduped_glossary[key]} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one-page cross-model headline summary")
    parser.add_argument(
        "--output",
        default="reports/model_headline_summary.md",
        help="Output markdown path relative to project root.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    v1 = load_json(V1_METRICS)
    v2 = load_json(V2_METRICS)

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = output.with_name(f"{output.stem}_{month_stamp()}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_summary(v1, v2), encoding="utf-8")
    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
