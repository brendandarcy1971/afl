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
from config.columns import FEATURE_BINARY, FEATURE_CONTINUOUS
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator

V1_METRICS = PROJECT_ROOT / "data" / "processed" / "v1" / "model_metrics.json"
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


def load_phase_metrics(version: str) -> tuple[dict[str, Any], str]:
    metrics_path = PROJECT_ROOT / "data" / "processed" / version / "phase_model_metrics.json"
    payload = load_json(metrics_path)
    if not payload:
        return {}, "not found"
    return payload, str(metrics_path.relative_to(PROJECT_ROOT))


def phase_model_label(source: str) -> str:
    if source == "not found":
        return "Phase NN"
    for version in ("v2", "v3", "v4", "v5"):
        needle = f"/data/processed/{version}/"
        starts = f"data/processed/{version}/"
        if needle in source or source.startswith(starts):
            return f"Phase NN {version}"
    if "/v4/" in source or source.startswith("data/processed/v4/"):
        return "Phase NN v4"
    return "Phase NN v3"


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
    return v1_text, "-"


def _load_feature_cols(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, list):
        return [str(c) for c in payload]
    return []


def _phase_feature_cols_for_source(metrics_source: str, fallback_dir: Path | None = None) -> list[str]:
    """Resolve feature_cols.json for a metrics source path."""
    rel_source = metrics_source.strip()
    if rel_source and rel_source != "not found":
        candidate = PROJECT_ROOT / rel_source
        sibling = candidate.with_name("feature_cols.json")
        cols = _load_feature_cols(sibling)
        if cols:
            return cols

    if fallback_dir is not None:
        cols = _load_feature_cols(fallback_dir / "feature_cols.json")
        if cols:
            return cols

    return []


def _model_feature_count_text(feature_cols: list[str], phase_groups: dict[str, list[str]] | None = None) -> str:
    if not feature_cols:
        return "-"
    binary_count = sum(1 for c in feature_cols if c in FEATURE_BINARY)
    continuous_count = len(feature_cols) - binary_count
    phase_feat_total = sum(len(v) for v in (phase_groups or {}).values())
    return (
        f"model={len(feature_cols)} (cont={continuous_count}, bin={binary_count}, "
        f"phase spec={phase_feat_total})"
    )


def _interaction_signal_features(feature_cols: list[str]) -> list[str]:
    return [c for c in feature_cols if c.startswith("phase_") and "interaction" in c]


def _phase_groups_for_source(metrics_source: str, fallback_dir: Path | None = None) -> dict[str, list[str]]:
    if not metrics_source or metrics_source == "not found":
        return {}

    metrics_path = PROJECT_ROOT / metrics_source
    phase_dir = metrics_path.parent
    if fallback_dir is not None and not phase_dir.exists():
        phase_dir = fallback_dir

    feature_cols = _load_feature_cols(phase_dir / "feature_cols.json")
    if not feature_cols:
        return {}

    idx_path = phase_dir / "phase_feature_indices.json"
    if not idx_path.exists():
        return {}

    try:
        phase_indices = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    if not isinstance(phase_indices, dict):
        return {}

    phase_groups: dict[str, list[str]] = {}
    for phase, indices in phase_indices.items():
        if not isinstance(indices, list):
            continue
        cols: list[str] = []
        for idx in indices:
            if isinstance(idx, int) and 0 <= idx < len(feature_cols):
                cols.append(feature_cols[idx])
        phase_groups[str(phase)] = cols
    return phase_groups


def _interaction_status_text(feature_cols: list[str], metrics: dict[str, Any]) -> str:
    metric_keys = [k for k in metrics.keys() if k.startswith("phase_") and "interaction" in k]
    feature_keys = _interaction_signal_features(feature_cols)
    if not metric_keys and not feature_keys:
        return "inactive"
    active_bits = ", ".join(list(dict.fromkeys(metric_keys + feature_keys)))
    return f"active ({active_bits})"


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


def phase_bootstrap_summary(metrics_source: str, settings: Settings) -> tuple[str, str]:
    # Fallback: compute holdout bootstrap from a specific phase artifact directory.
    try:
        if not metrics_source or metrics_source == "not found":
            return "-", "-"
        metrics_path = PROJECT_ROOT / metrics_source
        phase_dir = metrics_path.parent
        checkpoint_path = phase_dir / "phase_model.pt"
        feature_cols_path = phase_dir / "feature_cols.json"
        if not checkpoint_path.exists() or not feature_cols_path.exists():
            return "-", "-"

        feature_cols = _load_feature_cols(feature_cols_path)
        if not feature_cols:
            return "-", "-"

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
        missing_required = [c for c in feature_cols if c not in X.columns]
        if missing_required:
            return "-", "-"
        X = X[feature_cols]
        X_arr = X.values.astype(np.float32)

        _, X_test, _, y_test = train_test_split(
            X_arr,
            y,
            test_size=settings.TEST_SIZE,
            stratify=y,
            random_state=settings.RANDOM_STATE,
        )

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


def build_summary(
    v1: dict[str, Any],
    v2: dict[str, Any],
    v3: dict[str, Any] | None = None,
    v2_source: str = "",
    v3_source: str = "",
    baseline_label: str = "Phase NN v2",
    candidate_label: str = "Phase NN v3",
) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    v1_ece, v1_brier, v1_cal_ll = get_calibration(v1)
    v2_ece, v2_brier, v2_cal_ll = get_calibration(v2)
    v3_ece, v3_brier, v3_cal_ll = get_calibration(v3 or {})
    settings = Settings()
    cv_acc_v1, cv_ll_v1 = cv_summary(v1)
    cv_acc_v2, cv_ll_v2 = cv_summary(v2)
    cv_acc_v3, cv_ll_v3 = cv_summary(v3 or {})
    if cv_acc_v2 == "-":
        cv_acc_v2, cv_ll_v2 = phase_bootstrap_summary(v2_source, settings)
    if v3 and cv_acc_v3 == "-":
        cv_acc_v3, cv_ll_v3 = phase_bootstrap_summary(v3_source, settings)
    tune_v1_state, tune_v1_detail, tune_v2_state, tune_v2_detail = tuning_summary()
    used_v1_config = logistic_used_config(settings)
    used_v2_config = phase_checkpoint_config(settings)
    used_v3_config = phase_checkpoint_config(settings)
    sample_total, sample_train, sample_test = derive_sample_sizes(settings)
    v1_feat_text, _ = derive_feature_counts(settings)
    logistic_feature_list, _ = list_features(settings)
    v2_feature_list = _phase_feature_cols_for_source(v2_source)
    v3_feature_list = _phase_feature_cols_for_source(v3_source, fallback_dir=settings.PHASE_MODEL_DIR)
    v2_phase_groups = _phase_groups_for_source(v2_source)
    v3_phase_groups = _phase_groups_for_source(v3_source, fallback_dir=settings.PHASE_MODEL_DIR)
    v2_feat_text = _model_feature_count_text(v2_feature_list, v2_phase_groups)
    v3_feat_text = _model_feature_count_text(v3_feature_list, v3_phase_groups)
    v2_interaction_status = _interaction_status_text(v2_feature_list, v2)
    v3_interaction_status = _interaction_status_text(v3_feature_list, v3 or {})

    has_v3 = bool(v3)
    if has_v3:
        rows = [
            (
                "Train Accuracy",
                pct(v1.get("train_accuracy")),
                pct(v2.get("train_accuracy")),
                pct(v3.get("train_accuracy")),
            ),
            (
                "Test Accuracy",
                pct(v1.get("test_accuracy")),
                pct(v2.get("test_accuracy")),
                pct(v3.get("test_accuracy")),
            ),
            (
                "Train Log Loss",
                num(v1.get("train_log_loss"), 4),
                num(v2.get("train_log_loss"), 4),
                num(v3.get("train_log_loss"), 4),
            ),
            (
                "Test Log Loss",
                num(v1.get("test_log_loss"), 4),
                num(v2.get("test_log_loss"), 4),
                num(v3.get("test_log_loss"), 4),
            ),
            (
                "Top 10% Accuracy",
                num(v1.get("top_10_percent_accuracy"), 2) + "%" if v1.get("top_10_percent_accuracy") is not None else "-",
                num(v2.get("top_10_percent_accuracy"), 2) + "%" if v2.get("top_10_percent_accuracy") is not None else "-",
                num(v3.get("top_10_percent_accuracy"), 2) + "%" if v3.get("top_10_percent_accuracy") is not None else "-",
            ),
            (
                "Top 30% Accuracy",
                num(v1.get("top_30_percent_accuracy"), 2) + "%" if v1.get("top_30_percent_accuracy") is not None else "-",
                num(v2.get("top_30_percent_accuracy"), 2) + "%" if v2.get("top_30_percent_accuracy") is not None else "-",
                num(v3.get("top_30_percent_accuracy"), 2) + "%" if v3.get("top_30_percent_accuracy") is not None else "-",
            ),
            ("Calibration ECE (iso)", v1_ece, v2_ece, v3_ece),
            ("Calibration Brier (iso)", v1_brier, v2_brier, v3_brier),
            ("Calibration LogLoss (iso)", v1_cal_ll, v2_cal_ll, v3_cal_ll),
            ("Margin MAE (pts)", "-", num(v2.get("margin_mae"), 2), num(v3.get("margin_mae"), 2)),
            ("Margin RMSE (pts)", "-", num(v2.get("margin_rmse"), 2), num(v3.get("margin_rmse"), 2)),
            (
                "Avg Pred Sigma (pts)",
                "-",
                num(v2.get("avg_predicted_sigma"), 2),
                num(v3.get("avg_predicted_sigma"), 2),
            ),
        ]
    else:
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
    if has_v3:
        lines.append(f"| Metric | Logistic v1 | {baseline_label} | {candidate_label} |")
        lines.append("|---|---:|---:|---:|")
        for metric, v1_val, v2_val, v3_val in rows:
            lines.append(f"| {metric} | {v1_val} | {v2_val} | {v3_val} |")
    else:
        lines.append("| Metric | Logistic v1 | Phase NN v2 |")
        lines.append("|---|---:|---:|")
        for metric, v1_val, v2_val in rows:
            lines.append(f"| {metric} | {v1_val} | {v2_val} |")
    lines.append("")

    lines.append("## Model Settings")
    lines.append("")
    if has_v3:
        lines.append(f"| Parameter | Logistic v1 | {baseline_label} | {candidate_label} |")
        lines.append("|---|---:|---:|---:|")
        lines.append(f"| Test Size | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} |")
        lines.append(f"| Random State | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} |")
        lines.append(f"| Learning Rate | {settings.LEARNING_RATE} | {settings.PHASE_NN_LR} | {settings.PHASE_NN_LR} |")
        lines.append(f"| Main Capacity | batch={settings.BATCH_SIZE}, iter={settings.MAX_ITERATIONS} | hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} | hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} |")
        lines.append(f"| Regularization | L1={settings.L1_REGULARIZATION}, L2 intercept={settings.L2_INTERCEPT} | dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} | dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} |")
    else:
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
    if has_v3:
        lines.append(f"| Item | Logistic v1 | {baseline_label} | {candidate_label} |")
        lines.append("|---|---:|---:|---:|")
        lines.append(f"| CV Accuracy | {cv_acc_v1} | {cv_acc_v2} | {cv_acc_v3} |")
        lines.append(f"| CV Log Loss | {cv_ll_v1} | {cv_ll_v2} | {cv_ll_v3} |")
        lines.append(f"| Tuning Artifact | {tune_v1_state} | {tune_v2_state} | {tune_v2_state} |")
        lines.append(f"| Best Tuned Config | {tune_v1_detail} | {tune_v2_detail} | {tune_v2_detail} |")
        lines.append(f"| Used Config | {used_v1_config} | {used_v2_config} | {used_v3_config} |")
    else:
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
    if has_v3:
        lines.append(f"| Item | Logistic v1 | {baseline_label} | {candidate_label} |")
        lines.append("|---|---:|---:|---:|")
        lines.append("| Core Algorithm | L1-regularized logistic regression | 5-phase neural network + fusion head | 5-phase neural network + fusion head + routed feature-family inputs |")
        lines.append("| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping |")
        lines.append("| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) |")
        lines.append(f"| Calibration | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} |")
    else:
        lines.append("| Item | Logistic v1 | Phase NN v2 |")
        lines.append("|---|---:|---:|")
        lines.append("| Core Algorithm | L1-regularized logistic regression | 5-phase neural network + fusion head |")
        lines.append("| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping |")
        lines.append("| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) |")
        lines.append(f"| Calibration | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} |")
    lines.append("")

    lines.append("## Data and Feature Scope")
    lines.append("")
    if has_v3:
        lines.append(f"| Item | Logistic v1 | {baseline_label} | {candidate_label} |")
        lines.append("|---|---:|---:|---:|")
        lines.append("| Match Filter | mid > 300 | mid > 300 | mid > 300 |")
        lines.append(f"| Samples (total/train/test) | {sample_total}/{sample_train}/{sample_test} | {sample_total}/{sample_train}/{sample_test} | {sample_total}/{sample_train}/{sample_test} |")
        lines.append(f"| Feature Counts | {v1_feat_text} | {v2_feat_text} | {v3_feat_text} |")
        lines.append(f"| Interaction Signal | - | {v2_interaction_status} | {v3_interaction_status} |")
        lines.append(f"| Binning Strategy | {settings.BINNING_METHOD} ({settings.N_QUANTILE_BINS} quantile bins) for continuous features | nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning |")
        lines.append(f"| Rolling Features | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} |")
    else:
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
    lines.append(f"{baseline_label} model features:")
    if v2_feature_list:
        lines.append(", ".join(v2_feature_list))
    else:
        lines.append("-")
    lines.append("")
    if has_v3:
        lines.append(f"{candidate_label} model features:")
        if v3_feature_list:
            lines.append(", ".join(v3_feature_list))
        else:
            lines.append("-")
    lines.append("")

    if has_v3:
        lines.append("Phase group assignments (saved model artifacts):")
        lines.append("")
        lines.append(f"| Phase | {baseline_label} | {candidate_label} |")
        lines.append("|---|---|---|")
        ordered_phases = ["contest", "territory", "chance", "finish", "context"]
        for phase in ordered_phases:
            v2_cols = v2_phase_groups.get(phase, [])
            v3_cols = v3_phase_groups.get(phase, [])
            v2_txt = ", ".join(v2_cols) if v2_cols else "-"
            v3_txt = ", ".join(v3_cols) if v3_cols else "-"
            lines.append(f"| {phase} | {v2_txt} | {v3_txt} |")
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


def build_v3_section(
    v2: dict[str, Any],
    v3: dict[str, Any],
    v2_source: str,
    v3_source: str,
    v3_feature_list: list[str],
    phase3_label: str = "Phase NN v3",
) -> str:
    if not v3:
        return ""

    lines: list[str] = []
    lines.append(f"## {phase3_label} (Signal Features)")
    lines.append("")
    lines.append(f"Baseline (v2) metrics: {v2_source}")
    lines.append(f"Source metrics: {v3_source}")
    lines.append("")
    lines.append(f"| Metric | Phase NN v2 | {phase3_label} | Delta ({phase3_label}-v2) |")
    lines.append("|---|---:|---:|---:|")

    def _f(x: Any) -> float | None:
        return float(x) if x is not None else None

    metric_specs = [
        ("Train Accuracy", "train_accuracy", "pct"),
        ("Test Accuracy", "test_accuracy", "pct"),
        ("Train Log Loss", "train_log_loss", "num"),
        ("Test Log Loss", "test_log_loss", "num"),
        ("Top 10% Accuracy", "top_10_percent_accuracy", "raw_pct"),
        ("Top 30% Accuracy", "top_30_percent_accuracy", "raw_pct"),
        ("Margin MAE (pts)", "margin_mae", "num"),
        ("Margin RMSE (pts)", "margin_rmse", "num"),
        ("Avg Pred Sigma (pts)", "avg_predicted_sigma", "num"),
    ]

    for label, key, kind in metric_specs:
        v2v = _f(v2.get(key))
        v3v = _f(v3.get(key))
        if kind == "pct":
            v2_txt = pct(v2v)
            v3_txt = pct(v3v)
            delta_txt = f"{(v3v - v2v) * 100.0:+.2f}pp" if v2v is not None and v3v is not None else "-"
        elif kind == "raw_pct":
            v2_txt = num(v2v, 2) + "%" if v2v is not None else "-"
            v3_txt = num(v3v, 2) + "%" if v3v is not None else "-"
            delta_txt = f"{v3v - v2v:+.2f}pp" if v2v is not None and v3v is not None else "-"
        else:
            v2_txt = num(v2v, 4)
            v3_txt = num(v3v, 4)
            delta_txt = f"{v3v - v2v:+.4f}" if v2v is not None and v3v is not None else "-"
        lines.append(f"| {label} | {v2_txt} | {v3_txt} | {delta_txt} |")

    sig = v3.get("phase_signal_features", {}) or {}
    cfg = sig.get("config", {}) if isinstance(sig, dict) else {}
    selected_h = sig.get("selected_h_combos", []) if isinstance(sig, dict) else []
    selected_a = sig.get("selected_a_combos", []) if isinstance(sig, dict) else []

    lines.append("")
    lines.append("### Signal Feature Configuration")
    lines.append("")
    if cfg:
        lines.append("| Parameter | Value |")
        lines.append("|---|---:|")
        for k in [
            "threshold_scale",
            "min_matches",
            "h_min_home_win_rate",
            "a_max_home_win_rate",
            "max_combos_per_side",
        ]:
            lines.append(f"| {k} | {cfg.get(k, '-')} |")
    else:
        lines.append("Signal config not available in v3 metrics payload.")

    lines.append("")
    lines.append("### Selected Combo Counts")
    lines.append("")
    lines.append(f"- H combos selected: {len(selected_h)}")
    lines.append(f"- A combos selected: {len(selected_a)}")
    lines.append("")
    lines.append("### Interaction Signal Status")
    lines.append("")
    interaction_metric_keys = [k for k in v3.keys() if k.startswith("phase_") and "interaction" in k]
    interaction_feature_cols = _interaction_signal_features(v3_feature_list)
    interaction_active = bool(interaction_metric_keys or interaction_feature_cols)
    lines.append(f"- Interaction signals active: {'yes' if interaction_active else 'no'}")
    lines.append(
        "- Interaction metric keys in payload: "
        + (", ".join(interaction_metric_keys) if interaction_metric_keys else "none")
    )
    lines.append(
        "- Interaction feature columns in model inputs: "
        + (", ".join(interaction_feature_cols) if interaction_feature_cols else "none")
    )
    lines.append("")

    return "\n".join(lines) + "\n"


def build_v2_v3_top_body(
    v2: dict[str, Any],
    v3: dict[str, Any],
    v2_source: str,
    v3_source: str,
    baseline_label: str = "Phase NN v2",
    candidate_label: str = "Phase NN v3",
) -> str:
    """Primary top-of-body comparison between baseline v2 and signal-feature v3."""
    lines: list[str] = []
    lines.append(f"## Primary Model Comparison ({baseline_label} vs {candidate_label})")
    lines.append("")
    lines.append(f"Baseline ({baseline_label}) metrics: {v2_source}")
    lines.append(f"Signal ({candidate_label}) metrics: {v3_source}")
    lines.append("")
    lines.append(f"| Metric | {baseline_label} (Baseline) | {candidate_label} (Signals) | Delta ({candidate_label}-{baseline_label}) |")
    lines.append("|---|---:|---:|---:|")

    def _f(x: Any) -> float | None:
        return float(x) if x is not None else None

    metric_specs = [
        ("Train Accuracy", "train_accuracy", "pct"),
        ("Test Accuracy", "test_accuracy", "pct"),
        ("Train Log Loss", "train_log_loss", "num"),
        ("Test Log Loss", "test_log_loss", "num"),
        ("Top 10% Accuracy", "top_10_percent_accuracy", "raw_pct"),
        ("Top 30% Accuracy", "top_30_percent_accuracy", "raw_pct"),
        ("Margin MAE (pts)", "margin_mae", "num"),
        ("Margin RMSE (pts)", "margin_rmse", "num"),
        ("Avg Pred Sigma (pts)", "avg_predicted_sigma", "num"),
    ]

    for label, key, kind in metric_specs:
        v2v = _f(v2.get(key))
        v3v = _f(v3.get(key))
        if kind == "pct":
            v2_txt = pct(v2v)
            v3_txt = pct(v3v)
            delta_txt = f"{(v3v - v2v) * 100.0:+.2f}pp" if v2v is not None and v3v is not None else "-"
        elif kind == "raw_pct":
            v2_txt = num(v2v, 2) + "%" if v2v is not None else "-"
            v3_txt = num(v3v, 2) + "%" if v3v is not None else "-"
            delta_txt = f"{v3v - v2v:+.2f}pp" if v2v is not None and v3v is not None else "-"
        else:
            v2_txt = num(v2v, 4)
            v3_txt = num(v3v, 4)
            delta_txt = f"{v3v - v2v:+.4f}" if v2v is not None and v3v is not None else "-"
        lines.append(f"| {label} | {v2_txt} | {v3_txt} | {delta_txt} |")

    lines.append("")
    return "\n".join(lines) + "\n"


def build_v3_details_report(v3: dict[str, Any], v3_source: str, phase3_label: str = "Phase NN v3") -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    lines.append(f"# {phase3_label} Signal Details")
    lines.append("")
    lines.append(f"Generated: {generated}")
    lines.append(f"Source metrics: {v3_source}")
    lines.append("")

    sig = v3.get("phase_signal_features", {}) or {}
    cfg = sig.get("config", {}) if isinstance(sig, dict) else {}
    diag = sig.get("selection_diagnostics", {}) if isinstance(sig, dict) else {}

    lines.append("## Run Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for key, label, kind in [
        ("train_accuracy", "Train Accuracy", "pct"),
        ("test_accuracy", "Test Accuracy", "pct"),
        ("train_log_loss", "Train Log Loss", "num"),
        ("test_log_loss", "Test Log Loss", "num"),
        ("margin_mae", "Margin MAE (pts)", "num"),
        ("margin_rmse", "Margin RMSE (pts)", "num"),
        ("avg_predicted_sigma", "Avg Pred Sigma (pts)", "num"),
    ]:
        val = v3.get(key)
        if kind == "pct":
            txt = pct(val)
        else:
            txt = num(val, 4)
        lines.append(f"| {label} | {txt} |")

    lines.append("")
    lines.append("## Signal Configuration")
    lines.append("")
    if cfg:
        lines.append("| Parameter | Value |")
        lines.append("|---|---:|")
        for k, v in cfg.items():
            lines.append(f"| {k} | {v} |")
    else:
        lines.append("No signal configuration found in metrics.")

    def _append_side(side_key: str, side_name: str) -> None:
        side = diag.get(side_key, {}) if isinstance(diag, dict) else {}
        baseline = side.get("baseline", {}) if isinstance(side, dict) else {}
        selected = side.get("selected_combo_diagnostics", []) if isinstance(side, dict) else []

        lines.append("")
        lines.append(f"## {side_name} Side Diagnostics")
        lines.append("")
        if baseline:
            lines.append("Baseline combo: 00000")
            lines.append("")
            lines.append("| Matches | Home Wins | Home Win % | CI95 Low % | CI95 High % |")
            lines.append("|---:|---:|---:|---:|---:|")
            lines.append(
                f"| {baseline.get('matches', '-')} | {baseline.get('home_wins', '-')} | {baseline.get('home_win_rate_pct', '-')} | {baseline.get('ci95_low_pct', '-')} | {baseline.get('ci95_high_pct', '-')} |"
            )
        else:
            lines.append("Baseline diagnostics not available.")

        lines.append("")
        lines.append("| Combo Bits | Size | Matches | Home Wins | Home Win % | CI95 Low % | CI95 High % | Lift vs Baseline % | p-value |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        if selected:
            for row in selected:
                lines.append(
                    "| {combo_bits} | {size} | {matches} | {home_wins} | {home_win_rate_pct} | {ci95_low_pct} | {ci95_high_pct} | {lift_vs_baseline_pct} | {p_value_vs_baseline} |".format(
                        combo_bits=row.get("combo_bits", "-"),
                        size=row.get("size", "-"),
                        matches=row.get("matches", "-"),
                        home_wins=row.get("home_wins", "-"),
                        home_win_rate_pct=row.get("home_win_rate_pct", "-"),
                        ci95_low_pct=row.get("ci95_low_pct", "-"),
                        ci95_high_pct=row.get("ci95_high_pct", "-"),
                        lift_vs_baseline_pct=row.get("lift_vs_baseline_pct", "-"),
                        p_value_vs_baseline=row.get("p_value_vs_baseline", "-"),
                    )
                )
        else:
            lines.append("| - | - | - | - | - | - | - | - | - |")

    _append_side("h", "H")
    _append_side("a", "A")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_combined_report(
    v1: dict[str, Any],
    v2: dict[str, Any],
    v3: dict[str, Any],
    v2_source: str,
    v3_source: str,
    baseline_label: str = "Phase NN v2",
    candidate_label: str = "Phase NN v3",
) -> str:
    base = build_summary(
        v1,
        v2,
        v3 if v3 else None,
        v2_source=v2_source,
        v3_source=v3_source,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )
    if not v3:
        return base

    top = build_v2_v3_top_body(
        v2,
        v3,
        v2_source,
        v3_source,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )

    # Insert v2-v3 section near the top, right after the generated timestamp block.
    markers = [
        f"| Metric | Logistic v1 | {baseline_label} | {candidate_label} |",
        "| Metric | Logistic v1 | Phase NN v2 | Phase NN v3 |",
        "| Metric | Logistic v1 | Phase NN v2 |",
    ]
    idx = -1
    for marker in markers:
        idx = base.find(marker)
        if idx != -1:
            break
    if idx == -1:
        return base + "\n" + top

    return base[:idx] + top + "\n" + base[idx:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one-page cross-model headline summary")
    parser.add_argument(
        "--output",
        default="reports/model_headline_summary.md",
        help="Output markdown path relative to project root.",
    )
    parser.add_argument(
        "--baseline-version",
        default="v2",
        help="Baseline phase model version under data/processed/<version>/phase_model_metrics.json (default: v2).",
    )
    parser.add_argument(
        "--candidate-version",
        default="v4",
        help="Candidate phase model version under data/processed/<version>/phase_model_metrics.json (default: v4).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    v1 = load_json(V1_METRICS)
    v2, v2_source = load_phase_metrics(args.baseline_version)
    v3, v3_source = load_phase_metrics(args.candidate_version)
    baseline_label = phase_model_label(v2_source)
    candidate_label = phase_model_label(v3_source)

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = output.with_name(f"{output.stem}_{month_stamp()}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        build_combined_report(
            v1,
            v2,
            v3,
            v2_source,
            v3_source,
            baseline_label=baseline_label,
            candidate_label=candidate_label,
        ),
        encoding="utf-8",
    )
    print(str(output))

    if v3:
        details_tag = args.candidate_version.lower()
        details_output = output.with_name(f"phase_{details_tag}_signal_details_{month_stamp()}.md")
        details_output.write_text(build_v3_details_report(v3, v3_source, phase3_label=candidate_label), encoding="utf-8")
        print(str(details_output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
