#!/usr/bin/env python3
"""Gate 2 Phase Feature Exploration runner.

Implements docs/phase_feature_exploration_plan.md as an executable workflow:
- Stage 1: feature screening (availability, missingness, variance, collinearity)
- Stage 2: single-family add-on tests against modern baseline
- Stage 3: optional composite test from top families
- Stage 4: hard decision gate summary

Notes:
- This script uses currently available engineered columns in xdf.
- "New phase family" candidates are evaluated as add-on context-routed signals
  using existing/proxy columns unless explicit new engineered columns exist.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings
from config.columns import PHASE_FEATURES
from pipelines.train_phase_nn import build_phase_feature_indices, load_margin_targets
from scripts.utils.calibration_pipeline import CalibrationPipeline
from src.models.model_utils import ModelEvaluator
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator


REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class FamilySpec:
    name: str
    priority: int
    desired_features: list[str]
    proxy_features: list[str]


FAMILY_SPECS: list[FamilySpec] = [
    FamilySpec(
        name="pressure",
        priority=1,
        desired_features=[
            "net_pressure_acts",
            "net_tackles_d50",
            "net_forced_turnovers",
            "net_smothers",
            "net_def_pressure_index",
        ],
        proxy_features=["net_cp6", "net_cl6", "net_to6", "net_advantage_count"],
    ),
    FamilySpec(
        name="transition",
        priority=2,
        desired_features=[
            "net_rebound_50s",
            "net_effective_rebound_50s",
            "net_transition_score_involvement",
            "net_kickin_efficiency",
        ],
        proxy_features=["net_r50_6", "net_i50_6", "net_mg6", "net_team_more_shots"],
    ),
    FamilySpec(
        name="progression",
        priority=3,
        desired_features=[
            "net_forward_half_entries",
            "net_chain_possessions",
            "net_progressive_carries",
            "net_score_launch_plays",
        ],
        proxy_features=["net_i50_6", "net_mg6", "net_si6", "net_team_shot_margin"],
    ),
    FamilySpec(
        name="decision_quality",
        priority=4,
        desired_features=[
            "net_disposal_efficiency",
            "net_kicks_to_advantage",
            "net_clangers_effective_disp_ratio",
            "net_safe_handball_rate",
        ],
        proxy_features=["net_ed6", "net_to6", "net_disposal6", "net_team_won"],
    ),
    FamilySpec(
        name="context_role",
        priority=5,
        desired_features=[
            "net_role_usage_rate",
            "net_position_adjusted_output",
            "net_team_pressure_load",
            "net_workload_adjusted_output",
            "net_game_state_context",
        ],
        proxy_features=["net_inexperience", "net_team_won", "away_team_travel", "net_advantage_count"],
    ),
]


def _safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def _top_accuracy(y_true: np.ndarray, probs: np.ndarray, pct: int) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    thr = np.percentile(conf, 100 - pct)
    mask = conf >= thr
    pred = (probs >= 0.5).astype(int)
    return float(np.mean(pred[mask] == y_true[mask]) * 100.0)


def load_model_inputs(settings: Settings):
    data_loader = DataLoader(settings=settings)
    data = data_loader.load_processed_data(include=["xdf", "ydf"], verbose=False)
    x = data["xdf"]
    y = data["ydf"]

    x = x[x["mid"] > 300].copy()
    y = y[y["mid"] > 300].copy()
    merged = x.merge(y[["mid", "home_team_won"]], on="mid", how="inner")
    x = merged.drop("home_team_won", axis=1).reset_index(drop=True)
    y = merged[["mid", "home_team_won"]].reset_index(drop=True)

    fp = FeaturePreparator(settings=settings)
    X = fp.prepare_features(x, fit=True, nn_mode=True)
    feature_cols = list(X.columns)

    y_array = y["home_team_won"].fillna(False).astype(int).values
    y_margin = load_margin_targets(settings, y)
    margin_std = float(np.std(y_margin)) or 1.0
    margin_mean = float(np.mean(y_margin))
    y_margin_norm = ((y_margin - margin_mean) / margin_std).astype(np.float32)

    X_arr = X.values.astype(np.float32)
    split = train_test_split(
        X_arr,
        y_array,
        y_margin_norm,
        y_margin,
        X.index,
        test_size=settings.TEST_SIZE,
        stratify=y_array,
        random_state=settings.RANDOM_STATE,
    )
    (
        X_train,
        X_test,
        y_train,
        y_test,
        m_train_norm,
        _m_test_norm,
        _m_train_raw,
        m_test_raw,
        _idx_train,
        _idx_test,
    ) = split

    return {
        "x_raw": x,
        "y": y_array,
        "X": X,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "m_train_norm": m_train_norm,
        "m_test_raw": m_test_raw,
        "margin_mean": margin_mean,
        "margin_std": margin_std,
    }


def resolve_family_features(feature_cols: list[str], spec: FamilySpec) -> dict[str, Any]:
    desired_available = [c for c in spec.desired_features if c in feature_cols]
    proxy_available = [c for c in spec.proxy_features if c in feature_cols]
    all_available = list(dict.fromkeys(desired_available + proxy_available))

    return {
        "family": spec.name,
        "priority": spec.priority,
        "desired_available": desired_available,
        "proxy_available": proxy_available,
        "selected_features": all_available,
        "n_selected": len(all_available),
        "desired_missing": [c for c in spec.desired_features if c not in feature_cols],
    }


def stage1_screening(settings: Settings, x_raw: pd.DataFrame, X: pd.DataFrame, family_maps: list[dict[str, Any]]) -> pd.DataFrame:
    rid_map_path = settings.PROCESSED_VERSION_DIR / "rid_map.json"
    rid_to_year: dict[int, int] = {}
    if rid_map_path.exists():
        payload = json.loads(rid_map_path.read_text(encoding="utf-8"))
        rid_to_year = {int(v): int(k) // 100 for k, v in payload.items()}

    if "rid" in x_raw.columns and rid_to_year:
        years = x_raw["rid"].map(rid_to_year)
    else:
        years = pd.Series(np.nan, index=x_raw.index)

    modern_mask = years >= settings.MIN_YEAR_FILTER

    base_features = [f for phase_feats in PHASE_FEATURES.values() for f in phase_feats]
    base_features = [f for f in base_features if f in X.columns]

    rows: list[dict[str, Any]] = []
    for fm in family_maps:
        fam = fm["family"]
        for feat in fm["selected_features"]:
            s = pd.to_numeric(X[feat], errors="coerce")
            miss = float(s.isna().mean())
            std = float(s.std()) if s.notna().any() else 0.0
            skew = float(s.skew()) if s.notna().sum() > 2 else 0.0

            modern_non_missing = float((~s[modern_mask].isna()).mean()) if modern_mask.any() else 0.0

            corr_vals = []
            for bf in base_features:
                if bf == feat:
                    continue
                b = pd.to_numeric(X[bf], errors="coerce")
                m = s.notna() & b.notna()
                if int(m.sum()) < 30:
                    continue
                corr = float(np.corrcoef(s[m], b[m])[0, 1])
                if not math.isnan(corr):
                    corr_vals.append(abs(corr))

            max_abs_corr = max(corr_vals) if corr_vals else 0.0
            med_abs_corr = float(np.median(corr_vals)) if corr_vals else 0.0

            rows.append(
                {
                    "family": fam,
                    "feature": feat,
                    "missing_rate": miss,
                    "modern_coverage": modern_non_missing,
                    "std": std,
                    "skew": skew,
                    "max_abs_corr_with_base": max_abs_corr,
                    "median_abs_corr_with_base": med_abs_corr,
                    "recommended_for_stage2": (modern_non_missing >= 0.95 and miss <= 0.05 and std > 1e-6),
                }
            )

    return pd.DataFrame(rows)


def run_phase_variant(
    settings: Settings,
    inputs: dict[str, Any],
    family_name: str,
    addon_features: list[str],
    max_epochs: int,
) -> dict[str, Any]:
    X_train = np.array(inputs["X_train"], copy=True)
    X_test = np.array(inputs["X_test"], copy=True)
    feature_cols = list(inputs["feature_cols"])

    y_train = inputs["y_train"]
    y_test = inputs["y_test"]
    m_train_norm = inputs["m_train_norm"]
    m_test_raw = inputs["m_test_raw"]
    margin_mean = inputs["margin_mean"]
    margin_std = inputs["margin_std"]

    phase_indices = build_phase_feature_indices(feature_cols, PHASE_FEATURES)

    added_names: list[str] = []
    if addon_features:
        col_idx = {c: i for i, c in enumerate(feature_cols)}
        for f in addon_features:
            if f not in col_idx:
                continue
            j = col_idx[f]
            X_train = np.hstack([X_train, X_train[:, j:j + 1]]).astype(np.float32)
            X_test = np.hstack([X_test, X_test[:, j:j + 1]]).astype(np.float32)
            new_name = f"exp_{family_name}_{f}"
            feature_cols.append(new_name)
            added_names.append(new_name)

        if added_names:
            phase_indices = {k: list(v) for k, v in phase_indices.items()}
            start = X_train.shape[1] - len(added_names)
            phase_indices["context"].extend(list(range(start, X_train.shape[1])))

    model = PhaseNN(
        phase_feature_indices=phase_indices,
        hidden_dim=settings.PHASE_NN_HIDDEN_DIM,
        dropout=settings.PHASE_NN_DROPOUT,
        n_layers=settings.PHASE_NN_N_LAYERS,
        fusion_dim=settings.PHASE_NN_FUSION_DIM,
    )

    model.fit(
        X_train=X_train,
        y_train=y_train,
        y_margin_train=m_train_norm,
        X_val=X_test,
        y_val=y_test,
        max_epochs=max_epochs,
        lr=settings.PHASE_NN_LR,
        weight_decay=settings.PHASE_NN_WEIGHT_DECAY,
        bce_lambda=settings.PHASE_NN_BCE_LAMBDA,
        early_stopping_patience=settings.PHASE_NN_EARLY_STOPPING_PATIENCE,
        verbose=False,
    )

    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(model, X_test, y_test, X_train, y_train)

    probs = np.clip(model.predict_proba(X_test), 1e-9, 1 - 1e-9)
    pred_margin_norm, pred_sigma_norm = model.predict_margin_sigma(X_test)
    pred_margin = pred_margin_norm * margin_std + margin_mean
    pred_sigma = pred_sigma_norm * margin_std

    calib_pipeline = CalibrationPipeline(settings)
    calib_results = calib_pipeline.run(model=model, X_train=X_train, y_train=y_train)

    out = {
        "family": family_name,
        "addon_features": addon_features,
        "added_feature_copies": added_names,
        "train_accuracy": _safe_float(metrics.get("train_accuracy")),
        "test_accuracy": _safe_float(metrics.get("test_accuracy")),
        "train_log_loss": _safe_float(metrics.get("train_log_loss")),
        "test_log_loss": _safe_float(metrics.get("test_log_loss")),
        "top_10_percent_accuracy": _safe_float(metrics.get("top_10_percent_accuracy")),
        "top_30_percent_accuracy": _safe_float(metrics.get("top_30_percent_accuracy")),
        "margin_mae": float(np.mean(np.abs(pred_margin - m_test_raw))),
        "margin_rmse": float(np.sqrt(np.mean((pred_margin - m_test_raw) ** 2))),
        "avg_predicted_sigma": float(np.mean(pred_sigma)),
        "ece_raw": _ece(y_test, probs),
        "brier_raw": _brier(y_test, probs),
        "log_loss_raw": float(log_loss(y_test, probs)),
        "calibration": calib_results,
    }
    return out


def build_decision_rows(baseline: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    b_ll = baseline.get("test_log_loss")
    b_acc = baseline.get("test_accuracy")
    b_top30 = baseline.get("top_30_percent_accuracy")
    b_iso = ((baseline.get("calibration") or {}).get("isotonic") or {})
    b_ece = b_iso.get("ece")

    for c in candidates:
        ll = c.get("test_log_loss")
        acc = c.get("test_accuracy")
        top30 = c.get("top_30_percent_accuracy")
        c_iso = ((c.get("calibration") or {}).get("isotonic") or {})
        ece = c_iso.get("ece")

        ll_improve = (ll is not None and b_ll is not None and ll < b_ll)
        no_regression = True
        if top30 is not None and b_top30 is not None and (top30 - b_top30) < -0.5:
            no_regression = False
        if ece is not None and b_ece is not None and (ece - b_ece) > 0.01:
            no_regression = False

        rows.append(
            {
                "family": c["family"],
                "delta_test_log_loss": (ll - b_ll) if (ll is not None and b_ll is not None) else None,
                "delta_test_accuracy_pp": ((acc - b_acc) * 100.0) if (acc is not None and b_acc is not None) else None,
                "delta_top30": (top30 - b_top30) if (top30 is not None and b_top30 is not None) else None,
                "delta_iso_ece": (ece - b_ece) if (ece is not None and b_ece is not None) else None,
                "keep": bool(ll_improve and no_regression),
            }
        )
    return rows


def render_markdown(
    month_tag: str,
    screening: pd.DataFrame,
    baseline: dict[str, Any],
    family_runs: list[dict[str, Any]],
    composite: dict[str, Any] | None,
    decisions: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append("# Phase Feature Exploration Report")
    lines.append("")
    lines.append(f"Generated: {ts}")
    lines.append(f"Plan: docs/phase_feature_exploration_plan.md")
    lines.append("")

    lines.append("## Stage 1: Feature Screening")
    lines.append("")
    if screening.empty:
        lines.append("No candidate features were available for screening.")
    else:
        lines.append("| Family | Feature | Missing | Modern Coverage | Std | Max |corr| vs base | Recommend |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for _, r in screening.sort_values(["family", "feature"]).iterrows():
            lines.append(
                f"| {r['family']} | {r['feature']} | {r['missing_rate']:.3f} | {r['modern_coverage']:.3f} | {r['std']:.4f} | {r['max_abs_corr_with_base']:.3f} | {'yes' if r['recommended_for_stage2'] else 'no'} |"
            )
    lines.append("")

    lines.append("## Stage 2: Single-Family Add-On Tests")
    lines.append("")
    lines.append("| Variant | Test Log Loss | Test Accuracy | Top 30% Acc | Iso ECE |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| baseline | {baseline.get('test_log_loss', float('nan')):.4f} | {baseline.get('test_accuracy', float('nan'))*100.0:.2f}% | {baseline.get('top_30_percent_accuracy', float('nan')):.2f}% | {(((baseline.get('calibration') or {}).get('isotonic') or {}).get('ece', float('nan'))):.4f} |"
    )
    for r in family_runs:
        iso_ece = (((r.get("calibration") or {}).get("isotonic") or {}).get("ece"))
        iso_ece_txt = f"{iso_ece:.4f}" if iso_ece is not None else "-"
        lines.append(
            f"| {r['family']} | {r.get('test_log_loss', float('nan')):.4f} | {r.get('test_accuracy', float('nan'))*100.0:.2f}% | {r.get('top_30_percent_accuracy', float('nan')):.2f}% | {iso_ece_txt} |"
        )
    lines.append("")

    lines.append("## Stage 3: Composite Add-On")
    lines.append("")
    if composite is None:
        lines.append("Composite run was skipped (fewer than 2 retained candidate families).")
    else:
        iso_ece = (((composite.get("calibration") or {}).get("isotonic") or {}).get("ece"))
        iso_ece_txt = f"{iso_ece:.4f}" if iso_ece is not None else "-"
        lines.append("| Variant | Test Log Loss | Test Accuracy | Top 30% Acc | Iso ECE |")
        lines.append("|---|---:|---:|---:|---:|")
        lines.append(
            f"| composite ({'+'.join(composite.get('composite_families', []))}) | {composite.get('test_log_loss', float('nan')):.4f} | {composite.get('test_accuracy', float('nan'))*100.0:.2f}% | {composite.get('top_30_percent_accuracy', float('nan')):.2f}% | {iso_ece_txt} |"
        )
    lines.append("")

    lines.append("## Stage 4: Hard Decision Gate")
    lines.append("")
    lines.append("| Family | Δ Test LogLoss | Δ Test Accuracy (pp) | Δ Top30 | Δ Iso ECE | Keep |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for d in decisions:
        dll = d["delta_test_log_loss"]
        dacc = d["delta_test_accuracy_pp"]
        dtop = d["delta_top30"]
        dece = d["delta_iso_ece"]
        lines.append(
            f"| {d['family']} | {dll:+.4f} | {dacc:+.2f} | {dtop:+.2f} | {dece:+.4f} | {'yes' if d['keep'] else 'no'} |"
        )

    kept = [d["family"] for d in decisions if d["keep"]]
    lines.append("")
    lines.append("Retained families:")
    lines.append(f"- {', '.join(kept) if kept else 'none'}")
    lines.append("")

    lines.append("Artifacts:")
    lines.append(f"- reports/phase_feature_exploration_results_({month_tag}).json")
    lines.append(f"- reports/phase_feature_exploration_report_({month_tag}).md")
    lines.append("")

    return "\n".join(lines) + "\n"


def run_exploration(max_families: int, max_epochs: int) -> tuple[Path, Path]:
    settings = Settings()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    month_tag = datetime.now().strftime("%m-%y")

    inputs = load_model_inputs(settings)
    feature_cols = inputs["feature_cols"]

    family_maps = [resolve_family_features(feature_cols, spec) for spec in FAMILY_SPECS]
    screening = stage1_screening(settings, inputs["x_raw"], inputs["X"], family_maps)

    baseline = run_phase_variant(
        settings=settings,
        inputs=inputs,
        family_name="baseline",
        addon_features=[],
        max_epochs=max_epochs,
    )

    # Priority order and only families with selected features.
    runnable = [fm for fm in sorted(family_maps, key=lambda x: x["priority"]) if fm["n_selected"] > 0]
    if max_families > 0:
        runnable = runnable[:max_families]

    family_runs: list[dict[str, Any]] = []
    for fm in runnable:
        res = run_phase_variant(
            settings=settings,
            inputs=inputs,
            family_name=fm["family"],
            addon_features=fm["selected_features"],
            max_epochs=max_epochs,
        )
        family_runs.append(res)

    decisions = build_decision_rows(baseline, family_runs)
    kept = [d["family"] for d in decisions if d["keep"]]

    composite = None
    if len(kept) >= 2:
        family_to_features = {fm["family"]: fm["selected_features"] for fm in runnable}
        composite_fams = kept[:2]
        composite_features = []
        for fam in composite_fams:
            composite_features.extend(family_to_features.get(fam, []))
        composite = run_phase_variant(
            settings=settings,
            inputs=inputs,
            family_name="composite",
            addon_features=list(dict.fromkeys(composite_features)),
            max_epochs=max_epochs,
        )
        composite["composite_families"] = composite_fams

    payload = {
        "generated": datetime.now().isoformat(),
        "settings": {
            "min_year_filter": settings.MIN_YEAR_FILTER,
            "test_size": settings.TEST_SIZE,
            "random_state": settings.RANDOM_STATE,
            "max_families": max_families,
            "max_epochs": max_epochs,
        },
        "family_mappings": family_maps,
        "screening": screening.to_dict(orient="records") if not screening.empty else [],
        "baseline": baseline,
        "family_runs": family_runs,
        "composite": composite,
        "decisions": decisions,
    }

    json_out = REPORTS_DIR / f"phase_feature_exploration_results_({month_tag}).json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_out = REPORTS_DIR / f"phase_feature_exploration_report_({month_tag}).md"
    md_out.write_text(
        render_markdown(month_tag, screening, baseline, family_runs, composite, decisions),
        encoding="utf-8",
    )

    return json_out, md_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gate 2 phase feature exploration")
    parser.add_argument(
        "--max-families",
        type=int,
        default=3,
        help="Maximum number of priority families to run in Stage 2 (default: 3).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=200,
        help="Max training epochs per variant (default: 200).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    json_out, md_out = run_exploration(max_families=args.max_families, max_epochs=args.max_epochs)
    print(str(json_out))
    print(str(md_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
