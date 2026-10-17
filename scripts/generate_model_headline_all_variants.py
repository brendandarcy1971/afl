#!/usr/bin/env python3
"""Generate a detailed all-variants headline report from model cache artifacts."""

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
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator


V1_METRICS = PROJECT_ROOT / "data" / "processed" / "v1" / "model_metrics.json"
V1_TUNING = PROJECT_ROOT / "data" / "processed" / "v1" / "hyperparameter_tuning_results.json"
PHASE_VERSIONS = ["v2", "v3", "v4", "v5"]


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "-"
    return f"{float(v):.{digits}f}"


def pct(v: Any) -> str:
    if v is None:
        return "-"
    return f"{float(v) * 100.0:.2f}%"


def raw_pct(v: Any) -> str:
    if v is None:
        return "-"
    return f"{float(v):.2f}%"


def month_stamp() -> str:
    return datetime.now().strftime("(%m-%y)")


def load_phase(version: str) -> dict[str, Any]:
    base = PROJECT_ROOT / "data" / "processed" / version
    metrics_path = base / "phase_model_metrics.json"
    feature_cols_path = base / "feature_cols.json"
    phase_indices_path = base / "phase_feature_indices.json"
    run_cfg_path = base / "phase_model_run_config.json"

    metrics = load_json(metrics_path)
    feature_cols = load_json(feature_cols_path)
    phase_indices = load_json(phase_indices_path)
    run_cfg = load_json(run_cfg_path)

    if not isinstance(feature_cols, list):
        feature_cols = []
    if not isinstance(phase_indices, dict):
        phase_indices = {}

    return {
        "version": version,
        "label": f"Phase NN {version}",
        "source": str(metrics_path.relative_to(PROJECT_ROOT)),
        "metrics": metrics,
        "feature_cols": feature_cols,
        "phase_indices": phase_indices,
        "run_cfg": run_cfg,
    }


def interaction_status(phase: dict[str, Any]) -> str:
    cols = phase["feature_cols"]
    metrics = phase["metrics"]
    interaction_cols = [c for c in cols if isinstance(c, str) and c.startswith("phase_") and "interaction" in c]
    interaction_keys = [k for k in metrics.keys() if k.startswith("phase_") and "interaction" in k]
    keys = list(dict.fromkeys(interaction_keys + interaction_cols))
    if not keys:
        return "inactive"
    return f"active ({', '.join(keys)})"


def feature_count_text(phase: dict[str, Any]) -> str:
    cols = phase["feature_cols"]
    pidx = phase["phase_indices"]
    if not cols:
        return "-"
    phase_spec = sum(len(v) for v in pidx.values() if isinstance(v, list))
    unrouted = max(0, len(cols) - phase_spec)
    interaction_cols = [c for c in cols if isinstance(c, str) and "interaction" in c]
    return (
        f"total={len(cols)} (routed={phase_spec}, unrouted={unrouted}, "
        f"interaction_features={len(interaction_cols)})"
    )


def _interaction_feature_names(phase: dict[str, Any]) -> list[str]:
    cols = phase["feature_cols"]
    return [c for c in cols if isinstance(c, str) and c.startswith("phase_") and "interaction" in c]


def _interaction_metrics_payload(phase: dict[str, Any], feature_name: str) -> dict[str, Any]:
    metrics = phase["metrics"]
    payload = metrics.get(feature_name, {})
    return payload if isinstance(payload, dict) else {}


def _interaction_type(feature_name: str) -> str:
    if feature_name.startswith("phase_cc_interaction_"):
        return "chance-context thresholded ternary signal"
    return "phase interaction feature"


def interaction_details(phase: dict[str, Any]) -> dict[str, str]:
    cfg = phase.get("run_cfg", {}) if isinstance(phase.get("run_cfg"), dict) else {}
    metrics = phase.get("metrics", {}) if isinstance(phase.get("metrics"), dict) else {}
    enabled = bool(cfg.get("use_cc_interaction", metrics.get("use_cc_interaction", False)))
    names = _interaction_feature_names(phase)
    count = len(names)
    baseline = metrics.get("interaction_baseline_version") or cfg.get("interaction_baseline_version") or "-"

    types = ", ".join(_interaction_type(name) for name in names) if names else "-"
    thresholds: list[str] = []
    train_counts: list[str] = []
    test_counts: list[str] = []
    for name in names:
        payload = _interaction_metrics_payload(phase, name)
        ts = payload.get("threshold_scale")
        if ts is not None:
            thresholds.append(f"{name}={ts}")

        tc = payload.get("train_counts", {}) if isinstance(payload.get("train_counts"), dict) else {}
        train_nonzero = int(tc.get("plus_one", 0)) + int(tc.get("minus_one", 0))
        train_total = train_nonzero + int(tc.get("zero", 0))
        if train_total > 0:
            train_counts.append(f"{name}: {train_nonzero}/{train_total}")

        qc = payload.get("test_counts", {}) if isinstance(payload.get("test_counts"), dict) else {}
        test_nonzero = int(qc.get("plus_one", 0)) + int(qc.get("minus_one", 0))
        test_total = test_nonzero + int(qc.get("zero", 0))
        if test_total > 0:
            test_counts.append(f"{name}: {test_nonzero}/{test_total}")

    return {
        "enabled": "true" if enabled else "false",
        "passed_count": str(count),
        "passed_names": ", ".join(names) if names else "-",
        "types": types,
        "baseline": str(baseline),
        "threshold_scale": ", ".join(thresholds) if thresholds else "-",
        "train_nonzero": "; ".join(train_counts) if train_counts else "-",
        "test_nonzero": "; ".join(test_counts) if test_counts else "-",
    }


def phase_groups_text(phase: dict[str, Any], phase_name: str) -> str:
    cols = phase["feature_cols"]
    idxs = phase["phase_indices"].get(phase_name, [])
    if not isinstance(idxs, list):
        return "-"
    names: list[str] = []
    for idx in idxs:
        if isinstance(idx, int) and 0 <= idx < len(cols):
            names.append(cols[idx])
    return ", ".join(names) if names else "-"


def feature_family(feature_name: str) -> str:
    if feature_name.startswith("phase_"):
        return "interaction"
    if feature_name.startswith("z_home_") or feature_name.startswith("z_away_"):
        return "team z-score"
    if feature_name.startswith("net_"):
        return "net differential"
    if feature_name in {"away_team_travel", "home_team_dummy"}:
        return "binary/context"
    return "other"


BASE_STAT_INFO: dict[str, tuple[str, str]] = {
    "fantasy6": ("AFL Fantasy score aggregate (AF)", "AFL Tables + FootyWire"),
    "disposal6": ("Disposals (D = kicks + handballs)", "AFL Tables + FootyWire"),
    "inexperience": ("Average lineup inexperience proxy from games played", "model engineered"),
    "team_won": ("Exponentially weighted recent win balance", "model engineered"),
    "team_margin": ("Exponentially weighted recent scoring margin (points for - points against)", "AFL Tables match scoring"),
    "team_more_shots": ("Exponentially weighted recent scoring-shot advantage", "AFL Tables match scoring"),
    "team_shot_margin": ("Exponentially weighted recent scoring-shot margin", "AFL Tables match scoring"),
    "mg6": ("Metres gained (MG)", "FootyWire advanced stats"),
    "si6": ("Score involvements (SI)", "FootyWire advanced stats"),
    "to6": ("Turnovers (TO)", "FootyWire advanced stats"),
    "ed6": ("Effective disposals (ED)", "FootyWire advanced stats"),
    "cp6": ("Contested possessions (CP)", "AFL Tables + FootyWire"),
    "cl6": ("Clearances (CL)", "AFL Tables + FootyWire"),
    "i50_6": ("Inside 50s (I50)", "AFL Tables + FootyWire"),
    "r50_6": ("Rebound 50s (R50)", "AFL Tables + FootyWire"),
}


COMPOSITE_FORMULAS: dict[str, str] = {
    "net_pressure_acts": "0.55*net_cp6 + 0.45*net_cl6",
    "net_tackles_d50": "0.60*net_cp6 + 0.25*net_cl6 + 0.15*net_r50_6",
    "net_forced_turnovers": "-1.0*net_to6",
    "net_smothers": "0.50*net_cp6 + 0.30*net_cl6 + 0.20*net_advantage_count",
    "net_def_pressure_index": "0.30*net_pressure_acts + 0.25*net_tackles_d50 + 0.25*net_forced_turnovers + 0.20*net_smothers",
    "net_rebound_50s": "net_r50_6",
    "net_effective_rebound_50s": "0.65*net_r50_6 + 0.35*net_ed6",
    "net_transition_score_involvement": "0.55*net_si6 + 0.45*net_r50_6",
    "net_kickin_efficiency": "0.45*net_r50_6 + 0.35*net_ed6 - 0.20*net_to6",
    "net_forward_half_entries": "net_i50_6",
    "net_chain_possessions": "0.45*net_mg6 + 0.30*net_disposal6 + 0.25*net_ed6",
    "net_progressive_carries": "0.70*net_mg6 + 0.30*net_i50_6",
    "net_score_launch_plays": "0.60*net_si6 + 0.40*net_team_shot_margin",
    "net_disposal_efficiency": "0.70*net_ed6 - 0.30*net_to6",
    "net_kicks_to_advantage": "0.40*net_ed6 + 0.35*net_mg6 + 0.25*net_si6",
    "net_clangers_effective_disp_ratio": "0.60*net_ed6 - 0.40*net_to6",
    "net_safe_handball_rate": "0.40*net_disposal6 + 0.35*net_ed6 - 0.25*net_to6",
    "net_role_usage_rate": "0.50*net_advantage_count + 0.30*net_team_won - 0.20*net_inexperience",
    "net_position_adjusted_output": "0.45*net_disposal6 + 0.35*net_ed6 + 0.20*net_mg6",
    "net_team_pressure_load": "0.50*net_pressure_acts + 0.30*net_tackles_d50 - 0.20*away_team_travel",
    "net_workload_adjusted_output": "0.40*net_team_won + 0.35*net_advantage_count - 0.25*net_inexperience",
    "net_game_state_context": "0.45*net_team_won + 0.35*net_team_shot_margin - 0.20*away_team_travel",
    "net_pressure_index": "= net_def_pressure_index",
    "net_transition_index": "0.35*net_rebound_50s + 0.25*net_effective_rebound_50s + 0.20*net_transition_score_involvement + 0.20*net_kickin_efficiency",
    "net_progression_index": "0.30*net_forward_half_entries + 0.25*net_chain_possessions + 0.25*net_progressive_carries + 0.20*net_score_launch_plays",
    "net_decision_quality_index": "0.30*net_disposal_efficiency + 0.25*net_kicks_to_advantage + 0.25*net_clangers_effective_disp_ratio + 0.20*net_safe_handball_rate",
    "net_context_role_index": "0.20*net_role_usage_rate + 0.20*net_position_adjusted_output + 0.20*net_team_pressure_load + 0.20*net_workload_adjusted_output + 0.20*net_game_state_context",
}


COMPOSITE_DEFINITIONS: dict[str, str] = {
    "net_pressure_acts": "Pressure proxy blending contested-possession and clearance differential.",
    "net_tackles_d50": "Defensive-half pressure proxy emphasizing contest wins and rebounds.",
    "net_forced_turnovers": (
        "Proxy for pressure-generated forced turnovers; positive means home is forcing more opponent turnovers "
        "than it concedes (implemented by flipping the turnover differential sign)."
    ),
    "net_smothers": "Pressure-event proxy combining contest differential and overall advantage tilt.",
    "net_def_pressure_index": "Aggregate defensive pressure index from pressure acts, d50 tackles, forced turnovers, and smothers.",
    "net_rebound_50s": "Direct rebound-50 differential proxy for defensive exits.",
    "net_effective_rebound_50s": "Rebound quality proxy mixing rebound volume and effective disposal differential.",
    "net_transition_score_involvement": "Transition threat proxy combining score involvements and rebound differential.",
    "net_kickin_efficiency": "Defensive restart efficiency proxy rewarding clean exits and penalizing turnovers.",
    "net_forward_half_entries": "Direct forward-entry pressure proxy via inside-50 differential.",
    "net_chain_possessions": "Ball-movement chain quality proxy from metres gained, disposal volume, and effective use.",
    "net_progressive_carries": "Territory gain proxy emphasizing metres gained plus inside-50 progression.",
    "net_score_launch_plays": "Launch-to-score proxy combining score involvements with shot-margin pressure.",
    "net_disposal_efficiency": "Decision quality proxy rewarding effective disposals and penalizing turnovers.",
    "net_kicks_to_advantage": "Field-position execution proxy combining effective use, metres gained, and score involvements.",
    "net_clangers_effective_disp_ratio": "Clean-vs-risky use proxy: effective disposals against turnover/clanger pressure.",
    "net_safe_handball_rate": "Low-risk possession retention proxy from disposal volume/effectiveness minus turnovers.",
    "net_role_usage_rate": "Role execution proxy balancing advantage/win signals against lineup inexperience.",
    "net_position_adjusted_output": "General output proxy combining disposal volume, effectiveness, and territory gain.",
    "net_team_pressure_load": "Context-adjusted pressure load proxy with travel penalty.",
    "net_workload_adjusted_output": "Context-adjusted performance output balancing wins/advantages vs inexperience.",
    "net_game_state_context": "Game-state context proxy combining win/shot pressure with travel penalty.",
    "net_pressure_index": "Top-level pressure summary index (alias of defensive pressure index).",
    "net_transition_index": "Top-level transition summary index across rebound and restart quality proxies.",
    "net_progression_index": "Top-level ball-progression summary index across entries, chains, carries, and launch plays.",
    "net_decision_quality_index": "Top-level decision-making quality index from disposal-risk composite proxies.",
    "net_context_role_index": "Top-level context/role summary index from role, output, pressure load, workload, and game-state proxies.",
}


SPECIAL_FEATURE_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "net_advantage_count": (
        "Signed edge count across core matchup metrics; positive means home leads on more dimensions (with turnovers inverted so fewer turnovers is better).",
        "sum(sign(net_m)) over selected metrics; for net_to6 use inverted sign",
        "model engineered",
    ),
}


PLAYER_ROLLING_BASES = {
    "fantasy6",
    "disposal6",
    "inexperience",
    "mg6",
    "si6",
    "to6",
    "ed6",
    "cp6",
    "cl6",
    "i50_6",
    "r50_6",
}


OUTCOME_WEIGHTED_BASES = {
    "team_won",
    "team_margin",
    "team_more_shots",
    "team_shot_margin",
}


def _base_signal(feature_name: str) -> str:
    if feature_name.startswith("net_"):
        return feature_name[len("net_"):]
    if feature_name.startswith("z_home_"):
        return feature_name[len("z_home_"):]
    if feature_name.startswith("z_away_"):
        return feature_name[len("z_away_"):]
    return feature_name


def _feature_definition_and_formula(feature_name: str) -> tuple[str, str, str]:
    if feature_name in SPECIAL_FEATURE_DEFINITIONS:
        return SPECIAL_FEATURE_DEFINITIONS[feature_name]

    if feature_name in COMPOSITE_FORMULAS:
        definition = COMPOSITE_DEFINITIONS.get(
            feature_name,
            "Composite team differential feature built from weighted net components.",
        )
        return (
            definition,
            COMPOSITE_FORMULAS[feature_name],
            "model engineered",
        )

    if feature_name == "away_team_travel":
        return (
            "Binary travel context flag for away-side travel load.",
            "1 if away side has travel disadvantage, else 0",
            "AFL fixture context",
        )

    if feature_name == "home_team_dummy":
        return (
            "Binary home-side indicator to allow explicit home-advantage context in routed features.",
            "always 1 for the home-side row representation",
            "model engineered",
        )

    if feature_name == "phase_cc_interaction_0p5sd":
        return (
            "Chance-context interaction signal passed from baseline-model thresholds.",
            "ternary signal in {-1,0,1} using chance/context threshold scale 0.5",
            "model engineered",
        )

    base = _base_signal(feature_name)
    base_desc, source = BASE_STAT_INFO.get(base, ("Team performance signal", "model engineered"))

    if feature_name.startswith("z_home_"):
        return (
            f"Home-team z-score of {base_desc}.",
            "z=(home_stat - rolling league mean)/rolling league std over prior 20 rounds",
            source,
        )
    if feature_name.startswith("z_away_"):
        return (
            f"Away-team z-score of {base_desc}.",
            "z=(away_stat - rolling league mean)/rolling league std over prior 20 rounds",
            source,
        )

    if feature_name.startswith("net_"):
        rolling_note = ""
        if base in PLAYER_ROLLING_BASES:
            rolling_note = "base player stat uses rolling window=20 with historical shift(1)"
        elif base in OUTCOME_WEIGHTED_BASES:
            rolling_note = "base team-outcome stat uses rolling window=20 with exponential decay=0.9"
        else:
            rolling_note = "upstream base uses rolling window=20 (historical features use shift(1))"
        return (
            f"Home-minus-away differential of {base_desc}.",
            f"{feature_name}={base}_home-{base}_away; {rolling_note}",
            source,
        )

    return (
        f"Base signal: {base_desc}.",
        "player rolling feature uses window=20 and lag shift(1) for historical rows",
        source,
    )


def build_feature_glossary(phases: dict[str, dict[str, Any]]) -> list[tuple[str, str, str, str, str]]:
    """Return sorted feature glossary rows: feature, family, definition, calc, presence."""
    feature_to_versions: dict[str, list[str]] = {}
    for ver in PHASE_VERSIONS:
        cols = phases[ver].get("feature_cols", [])
        if not isinstance(cols, list):
            continue
        for feat in cols:
            if not isinstance(feat, str):
                continue
            feature_to_versions.setdefault(feat, []).append(ver)

    rows: list[tuple[str, str, str, str, str]] = []
    for feat in sorted(feature_to_versions.keys(), key=lambda s: s.casefold()):
        versions = sorted(set(feature_to_versions[feat]), key=lambda s: int(s[1:]) if s[1:].isdigit() else s)
        definition, calc, source = _feature_definition_and_formula(feat)
        rows.append((feat, feature_family(feat), f"{definition} Source: {source}.", calc, ", ".join(versions)))
    return rows


def phase_used_config(settings: Settings) -> str:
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
        est = model.named_steps.get("logisticmodell1") if hasattr(model, "named_steps") else None
        if est is not None:
            return (
                f"lr={est.eta}, batch={est.batch_size}, iter={est.tau_max}, "
                f"l1={est.l1}, l2i={est.l2_intercept}, conf_pct={est.confidence_percentile}"
            )
    except Exception:
        pass
    return (
        f"lr={settings.LEARNING_RATE}, batch={settings.BATCH_SIZE}, iter={settings.MAX_ITERATIONS}, "
        f"l1={settings.L1_REGULARIZATION}, l2i={settings.L2_INTERCEPT}, conf_pct={settings.CONFIDENCE_PERCENTILE}"
    )


def tuning_summary(settings: Settings) -> tuple[str, str]:
    v1_tuning = load_json(V1_TUNING)
    best_v1 = v1_tuning.get("best_combination", {}) if isinstance(v1_tuning, dict) else {}
    if best_v1:
        detail = (
            f"L1={best_v1.get('l1_regularization', '-')}, batch={best_v1.get('batch_size', '-')}, "
            f"top30={float(best_v1.get('top_30_accuracy', 0.0))*100:.2f}%"
            if best_v1.get("top_30_accuracy") is not None
            else f"L1={best_v1.get('l1_regularization', '-')}, batch={best_v1.get('batch_size', '-')}"
        )
        return "found", detail
    return "not found", "-"


def cv_summary(metrics: dict[str, Any]) -> tuple[str, str]:
    cv = metrics.get("cross_validation", {}) or {}
    if not isinstance(cv, dict) or not cv:
        return "-", "-"

    acc_mean = cv.get("test_accuracy_mean")
    acc_std = cv.get("test_accuracy_std")
    ll_mean = cv.get("test_log_loss_mean")
    ll_std = cv.get("test_log_loss_std")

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


def phase_bootstrap_summary(version: str, settings: Settings) -> tuple[str, str]:
    """Fallback CV from cached checkpoint + cached preprocess artifacts only."""
    base = PROJECT_ROOT / "data" / "processed" / version
    ckpt_path = base / "phase_model.pt"
    feature_cols_path = base / "feature_cols.json"
    if not ckpt_path.exists() or not feature_cols_path.exists():
        return "-", "-"

    feature_cols = load_json(feature_cols_path)
    if not isinstance(feature_cols, list) or not feature_cols:
        return "-", "-"

    try:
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

        missing = [c for c in feature_cols if c not in X.columns]
        if missing:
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

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = PhaseNN(
            phase_feature_indices=ckpt["phase_feature_indices"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt.get("dropout", settings.PHASE_NN_DROPOUT),
            n_layers=ckpt.get("n_layers", settings.PHASE_NN_N_LAYERS),
            fusion_dim=ckpt.get("fusion_dim", settings.PHASE_NN_FUSION_DIM),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            probs = model.predict_proba(X_test)

        probs = np.asarray(probs, dtype=float)
        y_test = np.asarray(y_test, dtype=int)
        probs = np.clip(probs, 1e-9, 1 - 1e-9)
        n = len(y_test)
        if n == 0:
            return "-", "-"

        rng = np.random.default_rng(settings.RANDOM_STATE)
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


def samples_text(settings: Settings) -> str:
    ydf_path = settings.PROCESSED_VERSION_DIR / "ydf.parquet"
    if not ydf_path.exists():
        return "-/-/-"
    try:
        ydf = pd.read_parquet(ydf_path)
        if "mid" in ydf.columns:
            ydf = ydf[ydf["mid"] > 300]
        total = int(len(ydf))
        test = int(round(total * settings.TEST_SIZE))
        train = max(0, total - test)
        return f"{total:,}/{train:,}/{test:,}"
    except Exception:
        return "-/-/-"


def logistic_feature_counts_from_cache() -> str:
    model_path = PROJECT_ROOT / "data" / "processed" / "v1" / "model.pkl"
    if not model_path.exists():
        return "-"
    try:
        import joblib

        model = joblib.load(model_path)
        in_count = getattr(model, "n_features_in_", None)
        poly = model.named_steps.get("polynomialfeatures") if hasattr(model, "named_steps") else None
        out_count = None
        if poly is not None and hasattr(poly, "get_feature_names_out"):
            out_count = len(poly.get_feature_names_out())
        parts: list[str] = []
        if in_count is not None:
            parts.append(f"input={int(in_count)}")
        if out_count is not None:
            parts.append(f"expanded={int(out_count)}")
        return ", ".join(parts) if parts else "-"
    except Exception:
        return "-"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all-variants detailed headline report")
    p.add_argument(
        "--output",
        default="reports/model_headline_summary_all_phase_variants.md",
        help="Output markdown path relative to project root.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    settings = Settings()
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    v1 = load_json(V1_METRICS)
    phases = {ver: load_phase(ver) for ver in PHASE_VERSIONS}
    v1_cal = (v1.get("calibration", {}) or {}).get("isotonic", {}) or {}

    cv_map: dict[str, tuple[str, str]] = {}
    for ver in PHASE_VERSIONS:
        cv_acc, cv_ll = cv_summary(phases[ver]["metrics"])
        if cv_acc == "-":
            cv_acc, cv_ll = phase_bootstrap_summary(ver, settings)
        cv_map[ver] = (cv_acc, cv_ll)

    tune_v1_state, tune_v1_detail = tuning_summary(settings)
    phase_used = phase_used_config(settings)
    sample_txt = samples_text(settings)
    raw_feat_txt = logistic_feature_counts_from_cache()
    interaction_map = {ver: interaction_details(phases[ver]) for ver in PHASE_VERSIONS}

    lines: list[str] = []
    lines.append("# AFL Model Headline Summary (All Variants)")
    lines.append("")
    lines.append(f"Generated: {generated}")
    lines.append("")
    lines.append("Model cache sources:")
    lines.append(f"- Logistic v1: {V1_METRICS.relative_to(PROJECT_ROOT)}")
    for ver in PHASE_VERSIONS:
        lines.append(f"- Phase NN {ver}: {phases[ver]['source']}")
    lines.append("")

    lines.append("| Metric | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    rows = [
        ("Train Accuracy", pct(v1.get("train_accuracy")), pct(phases["v2"]["metrics"].get("train_accuracy")), pct(phases["v3"]["metrics"].get("train_accuracy")), pct(phases["v4"]["metrics"].get("train_accuracy")), pct(phases["v5"]["metrics"].get("train_accuracy"))),
        ("Test Accuracy", pct(v1.get("test_accuracy")), pct(phases["v2"]["metrics"].get("test_accuracy")), pct(phases["v3"]["metrics"].get("test_accuracy")), pct(phases["v4"]["metrics"].get("test_accuracy")), pct(phases["v5"]["metrics"].get("test_accuracy"))),
        ("Train Log Loss", num(v1.get("train_log_loss"), 4), num(phases["v2"]["metrics"].get("train_log_loss"), 4), num(phases["v3"]["metrics"].get("train_log_loss"), 4), num(phases["v4"]["metrics"].get("train_log_loss"), 4), num(phases["v5"]["metrics"].get("train_log_loss"), 4)),
        ("Test Log Loss", num(v1.get("test_log_loss"), 4), num(phases["v2"]["metrics"].get("test_log_loss"), 4), num(phases["v3"]["metrics"].get("test_log_loss"), 4), num(phases["v4"]["metrics"].get("test_log_loss"), 4), num(phases["v5"]["metrics"].get("test_log_loss"), 4)),
        ("Top 10% Accuracy", raw_pct(v1.get("top_10_percent_accuracy")), raw_pct(phases["v2"]["metrics"].get("top_10_percent_accuracy")), raw_pct(phases["v3"]["metrics"].get("top_10_percent_accuracy")), raw_pct(phases["v4"]["metrics"].get("top_10_percent_accuracy")), raw_pct(phases["v5"]["metrics"].get("top_10_percent_accuracy"))),
        ("Top 30% Accuracy", raw_pct(v1.get("top_30_percent_accuracy")), raw_pct(phases["v2"]["metrics"].get("top_30_percent_accuracy")), raw_pct(phases["v3"]["metrics"].get("top_30_percent_accuracy")), raw_pct(phases["v4"]["metrics"].get("top_30_percent_accuracy")), raw_pct(phases["v5"]["metrics"].get("top_30_percent_accuracy"))),
        ("Calibration ECE (iso)", num(v1_cal.get("ece"), 4), num(((phases["v2"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("ece"), 4), num(((phases["v3"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("ece"), 4), num(((phases["v4"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("ece"), 4), num(((phases["v5"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("ece"), 4)),
        ("Calibration Brier (iso)", num(v1_cal.get("brier"), 4), num(((phases["v2"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("brier"), 4), num(((phases["v3"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("brier"), 4), num(((phases["v4"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("brier"), 4), num(((phases["v5"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("brier"), 4)),
        ("Calibration LogLoss (iso)", num(v1_cal.get("log_loss"), 4), num(((phases["v2"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("log_loss"), 4), num(((phases["v3"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("log_loss"), 4), num(((phases["v4"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("log_loss"), 4), num(((phases["v5"]["metrics"].get("calibration", {}) or {}).get("isotonic", {}) or {}).get("log_loss"), 4)),
        ("Margin MAE (pts)", "-", num(phases["v2"]["metrics"].get("margin_mae"), 2), num(phases["v3"]["metrics"].get("margin_mae"), 2), num(phases["v4"]["metrics"].get("margin_mae"), 2), num(phases["v5"]["metrics"].get("margin_mae"), 2)),
        ("Margin RMSE (pts)", "-", num(phases["v2"]["metrics"].get("margin_rmse"), 2), num(phases["v3"]["metrics"].get("margin_rmse"), 2), num(phases["v4"]["metrics"].get("margin_rmse"), 2), num(phases["v5"]["metrics"].get("margin_rmse"), 2)),
        ("Avg Pred Sigma (pts)", "-", num(phases["v2"]["metrics"].get("avg_predicted_sigma"), 2), num(phases["v3"]["metrics"].get("avg_predicted_sigma"), 2), num(phases["v4"]["metrics"].get("avg_predicted_sigma"), 2), num(phases["v5"]["metrics"].get("avg_predicted_sigma"), 2)),
    ]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
    lines.append("")

    lines.append("## Model Settings")
    lines.append("")
    lines.append("| Parameter | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| Test Size | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} | {settings.TEST_SIZE:.2f} |")
    lines.append(f"| Random State | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} | {settings.RANDOM_STATE} |")
    lines.append(f"| Learning Rate | {settings.LEARNING_RATE} | {settings.PHASE_NN_LR} | {settings.PHASE_NN_LR} | {settings.PHASE_NN_LR} | {settings.PHASE_NN_LR} |")
    lines.append(
        f"| Main Capacity | batch={settings.BATCH_SIZE}, iter={settings.MAX_ITERATIONS} | "
        f"hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} | "
        f"hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} | "
        f"hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} | "
        f"hidden={settings.PHASE_NN_HIDDEN_DIM}, layers={settings.PHASE_NN_N_LAYERS}, fusion={settings.PHASE_NN_FUSION_DIM} |"
    )
    lines.append(
        f"| Regularization | L1={settings.L1_REGULARIZATION}, L2 intercept={settings.L2_INTERCEPT} | "
        f"dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} | "
        f"dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} | "
        f"dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} | "
        f"dropout={settings.PHASE_NN_DROPOUT}, wd={settings.PHASE_NN_WEIGHT_DECAY}, bce={settings.PHASE_NN_BCE_LAMBDA} |"
    )
    lines.append("")

    tune_v1_state, tune_v1_detail = tuning_summary(settings)
    phase_tuning_state = "checkpoint config"
    lines.append("## Validation and Optimization")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| CV Accuracy | "
        f"{cv_summary(v1)[0]} | {cv_map['v2'][0]} | {cv_map['v3'][0]} | {cv_map['v4'][0]} | {cv_map['v5'][0]} |"
    )
    lines.append(
        f"| CV Log Loss | "
        f"{cv_summary(v1)[1]} | {cv_map['v2'][1]} | {cv_map['v3'][1]} | {cv_map['v4'][1]} | {cv_map['v5'][1]} |"
    )
    lines.append(f"| Tuning Artifact | {tune_v1_state} | {phase_tuning_state} | {phase_tuning_state} | {phase_tuning_state} | {phase_tuning_state} |")
    lines.append(f"| Best Tuned Config | {tune_v1_detail} | {phase_used} | {phase_used} | {phase_used} | {phase_used} |")
    lines.append(
        f"| Used Config | {logistic_used_config(settings)} | {phase_used} | {phase_used} | {phase_used} | {phase_used} |"
    )
    lines.append("")

    def algo_text(version: str) -> str:
        cfg = phases[version]["run_cfg"]
        profile = str(cfg.get("phase_feature_profile", "new"))
        use_interaction = bool(cfg.get("use_cc_interaction", False))
        base = "5-phase neural network + fusion head"
        if profile == "new":
            base += " + routed feature-family inputs"
        if use_interaction:
            base += " + chance/context interaction"
        return base

    lines.append("## Algorithm and Training")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| Core Algorithm | L1-regularized logistic regression | {algo_text('v2')} | {algo_text('v3')} | {algo_text('v4')} | {algo_text('v5')} |")
    lines.append("| Optimization Method | mini-batch gradient descent (top-confidence gradient focus) | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping | Adam-style torch optimizer with early stopping |")
    lines.append("| Training Objective | binary log-loss (+L1, L2 intercept) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) | BCE + margin Gaussian NLL (weighted by bce_lambda) |")
    lines.append(f"| Calibration | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} | {settings.CALIBRATION_METHOD} |")
    lines.append("")

    lines.append("## Data and Feature Scope")
    lines.append("")
    lines.append("| Item | Logistic v1 | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| Match Filter | mid > 300 | mid > 300 | mid > 300 | mid > 300 | mid > 300 |")
    lines.append(f"| Samples (total/train/test) | {sample_txt} | {sample_txt} | {sample_txt} | {sample_txt} | {sample_txt} |")
    lines.append(
        f"| Feature Counts | {raw_feat_txt} | {feature_count_text(phases['v2'])} | {feature_count_text(phases['v3'])} | {feature_count_text(phases['v4'])} | {feature_count_text(phases['v5'])} |"
    )
    lines.append(
        f"| Interaction Signal | - | {interaction_status(phases['v2'])} | {interaction_status(phases['v3'])} | {interaction_status(phases['v4'])} | {interaction_status(phases['v5'])} |"
    )
    lines.append(
        f"| Binning Strategy | {settings.BINNING_METHOD} ({settings.N_QUANTILE_BINS} quantile bins) for continuous features | "
        "nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning | "
        "nn_mode preprocessing: impute + scale, no ordinal binning | nn_mode preprocessing: impute + scale, no ordinal binning |"
    )
    lines.append(
        f"| Rolling Features | window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | "
        f"window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | "
        f"window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | "
        f"window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} | "
        f"window={settings.ROLLING_WINDOW}, decay={settings.DECAY_FACTOR} |"
    )
    lines.append("")

    lines.append("## Interaction Details (Cache-Derived)")
    lines.append("")
    lines.append("| Item | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| Enabled (run config) | {interaction_map['v2']['enabled']} | {interaction_map['v3']['enabled']} | {interaction_map['v4']['enabled']} | {interaction_map['v5']['enabled']} |"
    )
    lines.append(
        f"| Passed Interaction Count | {interaction_map['v2']['passed_count']} | {interaction_map['v3']['passed_count']} | {interaction_map['v4']['passed_count']} | {interaction_map['v5']['passed_count']} |"
    )
    lines.append(
        f"| Passed Interaction Features | {interaction_map['v2']['passed_names']} | {interaction_map['v3']['passed_names']} | {interaction_map['v4']['passed_names']} | {interaction_map['v5']['passed_names']} |"
    )
    lines.append(
        f"| Interaction Type | {interaction_map['v2']['types']} | {interaction_map['v3']['types']} | {interaction_map['v4']['types']} | {interaction_map['v5']['types']} |"
    )
    lines.append(
        f"| Baseline Version | {interaction_map['v2']['baseline']} | {interaction_map['v3']['baseline']} | {interaction_map['v4']['baseline']} | {interaction_map['v5']['baseline']} |"
    )
    lines.append(
        f"| Threshold Scale | {interaction_map['v2']['threshold_scale']} | {interaction_map['v3']['threshold_scale']} | {interaction_map['v4']['threshold_scale']} | {interaction_map['v5']['threshold_scale']} |"
    )
    lines.append(
        f"| Train Non-zero Activation | {interaction_map['v2']['train_nonzero']} | {interaction_map['v3']['train_nonzero']} | {interaction_map['v4']['train_nonzero']} | {interaction_map['v5']['train_nonzero']} |"
    )
    lines.append(
        f"| Test Non-zero Activation | {interaction_map['v2']['test_nonzero']} | {interaction_map['v3']['test_nonzero']} | {interaction_map['v4']['test_nonzero']} | {interaction_map['v5']['test_nonzero']} |"
    )
    lines.append("")

    lines.append("## Feature Lists")
    lines.append("")
    lines.append("Logistic v1 features:")
    lines.append("not available as named list in v1 cache artifacts (count only from cached model.pkl)")
    lines.append("")
    for ver in PHASE_VERSIONS:
        lines.append(f"Phase NN {ver} model features:")
        lines.append(", ".join(phases[ver]["feature_cols"]) if phases[ver]["feature_cols"] else "-")
        lines.append("")

    lines.append("Phase group assignments (saved model artifacts):")
    lines.append("")
    lines.append("| Phase | Phase NN v2 | Phase NN v3 | Phase NN v4 | Phase NN v5 |")
    lines.append("|---|---|---|---|---|")
    for phase_name in ["contest", "territory", "chance", "finish", "context"]:
        lines.append(
            f"| {phase_name} | {phase_groups_text(phases['v2'], phase_name)} | {phase_groups_text(phases['v3'], phase_name)} | {phase_groups_text(phases['v4'], phase_name)} | {phase_groups_text(phases['v5'], phase_name)} |"
        )
    lines.append("")

    lines.append("## Feature Glossary (Deduped, Alphabetical)")
    lines.append("")
    lines.append("| Feature | Family | Definition | Calc (one-liner) | Present In Phase Variants |")
    lines.append("|---|---|---|---|---|")
    for feat, fam, definition, calc, present_in in build_feature_glossary(phases):
        lines.append(f"| {feat} | {fam} | {definition} | {calc} | {present_in} |")
    lines.append("")

    lines.append("Notes:")
    lines.append("- All Phase NN metrics/metadata are loaded from model cache under data/processed/<version>/ only.")
    lines.append("- No Phase NN values are derived from prior markdown report files.")
    lines.append("- Accuracy metrics are percentage values.")
    lines.append("- Calibration values are from isotonic-calibrated outputs when available.")
    lines.append("- Phase margin metrics are point-based and not available for logistic v1.")
    lines.append("- When fold-level Phase NN CV metrics are absent in cached metrics JSON, CV rows use source-aware bootstrap from cached checkpoints.")
    lines.append("")

    lines.append("## Glossary")
    lines.append("")
    lines.append("| Term | Definition |")
    lines.append("|---|---|")
    glossary = {
        "Train Accuracy": "Share of correctly predicted outcomes on the training split, reported in percent (%).",
        "Test Accuracy": "Share of correctly predicted outcomes on the held-out test split, reported in percent (%).",
        "Train Log Loss": "Average probabilistic cross-entropy error on the training split, unitless on log scale.",
        "Test Log Loss": "Average probabilistic cross-entropy error on the test split, unitless on log scale.",
        "Top 10% Accuracy": "Accuracy on the 10% most confident predictions only, reported in percent (%).",
        "Top 30% Accuracy": "Accuracy on the 30% most confident predictions only, reported in percent (%).",
        "Feature Counts": "Count of modeled features and their composition.",
        "Interaction Signal": "Whether the explicit phase interaction feature is active for that model version.",
        "CV": "Cross-validation; reported directly from cached metrics or bootstrap fallback when missing.",
    }
    for k in sorted(glossary.keys(), key=lambda s: s.casefold()):
        lines.append(f"| {k} | {glossary[k]} |")
    lines.append("")

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = output.with_name(f"{output.stem}_{month_stamp()}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
