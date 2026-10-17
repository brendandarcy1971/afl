"""Build high-signal phase-combo features from PhaseNN phase scores.

This module discovers train-only combo patterns using phase-score thresholds,
then materializes those patterns as binary features for train/test matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import math


PHASE_NAMES = ["contest", "territory", "chance", "finish", "context"]


@dataclass
class SignalFeatureConfig:
    threshold_scale: float = 0.5
    min_matches: int = 30
    h_min_home_win_rate: float = 80.0
    a_max_home_win_rate: float = 30.0
    max_combos_per_side: int | None = None


@dataclass
class SignalFeatureResult:
    train_features: np.ndarray
    test_features: np.ndarray
    feature_names: List[str]
    metadata: Dict


def _phase_thresholds(scores_train: Dict[str, np.ndarray], threshold_scale: float) -> Dict[str, Dict[str, float]]:
    thresholds: Dict[str, Dict[str, float]] = {}
    for phase in PHASE_NAMES:
        s = scores_train[phase]
        mean = float(np.mean(s))
        std = float(np.std(s))
        thresholds[phase] = {
            "mean": mean,
            "std": std,
            "low": mean - threshold_scale * std,
            "high": mean + threshold_scale * std,
        }
    return thresholds


def _combo_bits(scores: Dict[str, np.ndarray], thresholds: Dict[str, Dict[str, float]], side: str) -> np.ndarray:
    if side not in {"H", "A"}:
        raise ValueError("side must be 'H' or 'A'")

    bits: List[np.ndarray] = []
    for phase in PHASE_NAMES:
        if side == "H":
            b = (scores[phase] > thresholds[phase]["high"]).astype(int).astype(str)
        else:
            b = (scores[phase] < thresholds[phase]["low"]).astype(int).astype(str)
        bits.append(b)

    out = bits[0]
    for b in bits[1:]:
        out = np.char.add(out, b)
    return out


def _combo_stats(bits: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"combo_bits": bits, "home_team_won": y})
    agg = (
        df.groupby("combo_bits", as_index=False)
        .agg(matches=("home_team_won", "size"), home_wins=("home_team_won", "sum"))
    )
    agg["home_win_rate_pct"] = 100.0 * agg["home_wins"] / agg["matches"]
    agg["size"] = agg["combo_bits"].str.count("1")
    return agg


def _wilson_ci(home_wins: int, matches: int, z: float = 1.96) -> Tuple[float, float]:
    p = home_wins / matches
    den = 1.0 + (z * z) / matches
    center = (p + (z * z) / (2.0 * matches)) / den
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * matches)) / matches) / den
    return center - half, center + half


def _two_prop_pvalue(k1: int, n1: int, k0: int, n0: int) -> float:
    p1 = k1 / n1
    p0 = k0 / n0
    pooled = (k1 + k0) / (n1 + n0)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n0))
    if se == 0.0:
        return 1.0
    z = (p1 - p0) / se
    return math.erfc(abs(z) / math.sqrt(2.0))


def _selection_diagnostics(
    stats: pd.DataFrame,
    selected: pd.DataFrame,
    side: str,
) -> Dict:
    baseline_row = stats.loc[stats["combo_bits"] == "00000"]
    if baseline_row.empty:
        baseline_matches = int(stats["matches"].sum())
        baseline_home_wins = int(stats["home_wins"].sum())
        baseline_home_rate_pct = 100.0 * baseline_home_wins / baseline_matches
    else:
        b = baseline_row.iloc[0]
        baseline_matches = int(b["matches"])
        baseline_home_wins = int(b["home_wins"])
        baseline_home_rate_pct = float(b["home_win_rate_pct"])

    b_lo, b_hi = _wilson_ci(baseline_home_wins, baseline_matches)

    combo_rows: List[Dict] = []
    for _, row in selected.iterrows():
        n = int(row["matches"])
        k = int(row["home_wins"])
        win_rate = k / n
        ci_low, ci_high = _wilson_ci(k, n)
        lift = (win_rate * 100.0) - baseline_home_rate_pct
        pval = _two_prop_pvalue(k, n, baseline_home_wins, baseline_matches)
        combo_rows.append(
            {
                "combo_bits": str(row["combo_bits"]),
                "size": int(row["size"]),
                "matches": n,
                "home_wins": k,
                "home_win_rate_pct": round(win_rate * 100.0, 4),
                "ci95_low_pct": round(ci_low * 100.0, 4),
                "ci95_high_pct": round(ci_high * 100.0, 4),
                "lift_vs_baseline_pct": round(lift, 4),
                "p_value_vs_baseline": round(float(pval), 8),
            }
        )

    return {
        "side": side,
        "baseline": {
            "combo_bits": "00000",
            "matches": baseline_matches,
            "home_wins": baseline_home_wins,
            "home_win_rate_pct": round(float(baseline_home_rate_pct), 4),
            "ci95_low_pct": round(b_lo * 100.0, 4),
            "ci95_high_pct": round(b_hi * 100.0, 4),
        },
        "selected_combo_diagnostics": combo_rows,
    }


def _pick_h_combos(stats: pd.DataFrame, cfg: SignalFeatureConfig) -> pd.DataFrame:
    sel = stats[
        (stats["matches"] >= cfg.min_matches)
        & (stats["home_win_rate_pct"] >= cfg.h_min_home_win_rate)
    ].copy()
    sel = sel.sort_values(["matches", "home_win_rate_pct"], ascending=[False, False])
    if cfg.max_combos_per_side is not None:
        sel = sel.head(cfg.max_combos_per_side)
    return sel


def _pick_a_combos(stats: pd.DataFrame, cfg: SignalFeatureConfig) -> pd.DataFrame:
    sel = stats[
        (stats["matches"] >= cfg.min_matches)
        & (stats["home_win_rate_pct"] <= cfg.a_max_home_win_rate)
    ].copy()
    sel = sel.sort_values(["matches", "home_win_rate_pct"], ascending=[False, True])
    if cfg.max_combos_per_side is not None:
        sel = sel.head(cfg.max_combos_per_side)
    return sel


def _materialize_features(bits_train: np.ndarray, bits_test: np.ndarray, combos: List[str], prefix: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not combos:
        return (
            np.zeros((len(bits_train), 0), dtype=np.float32),
            np.zeros((len(bits_test), 0), dtype=np.float32),
            [],
        )

    train_cols: List[np.ndarray] = []
    test_cols: List[np.ndarray] = []
    names: List[str] = []
    for combo in combos:
        train_cols.append((bits_train == combo).astype(np.float32))
        test_cols.append((bits_test == combo).astype(np.float32))
        names.append(f"{prefix}_{combo}")

    return np.column_stack(train_cols), np.column_stack(test_cols), names


def build_phase_signal_features(
    scores_train: Dict[str, np.ndarray],
    y_train: np.ndarray,
    scores_test: Dict[str, np.ndarray],
    cfg: SignalFeatureConfig,
) -> SignalFeatureResult:
    """Discover train-only high-signal combo patterns and build indicator features.

    H-side combos are high-tail triggers (score > mean + k*sd).
    A-side combos are low-tail triggers (score < mean - k*sd).
    """
    thresholds = _phase_thresholds(scores_train, cfg.threshold_scale)

    bits_h_train = _combo_bits(scores_train, thresholds, side="H")
    bits_h_test = _combo_bits(scores_test, thresholds, side="H")
    bits_a_train = _combo_bits(scores_train, thresholds, side="A")
    bits_a_test = _combo_bits(scores_test, thresholds, side="A")

    h_stats = _combo_stats(bits_h_train, y_train)
    a_stats = _combo_stats(bits_a_train, y_train)

    h_sel = _pick_h_combos(h_stats, cfg)
    a_sel = _pick_a_combos(a_stats, cfg)

    h_train, h_test, h_names = _materialize_features(
        bits_h_train,
        bits_h_test,
        h_sel["combo_bits"].tolist(),
        prefix=f"phase_sig_h_s{str(cfg.threshold_scale).replace('.', 'p')}",
    )
    a_train, a_test, a_names = _materialize_features(
        bits_a_train,
        bits_a_test,
        a_sel["combo_bits"].tolist(),
        prefix=f"phase_sig_a_s{str(cfg.threshold_scale).replace('.', 'p')}",
    )

    train_features = np.hstack([h_train, a_train]).astype(np.float32)
    test_features = np.hstack([h_test, a_test]).astype(np.float32)
    feature_names = h_names + a_names

    metadata = {
        "config": {
            "threshold_scale": cfg.threshold_scale,
            "min_matches": cfg.min_matches,
            "h_min_home_win_rate": cfg.h_min_home_win_rate,
            "a_max_home_win_rate": cfg.a_max_home_win_rate,
            "max_combos_per_side": cfg.max_combos_per_side,
        },
        "thresholds": thresholds,
        "selected_h_combos": h_sel.to_dict(orient="records"),
        "selected_a_combos": a_sel.to_dict(orient="records"),
        "selection_diagnostics": {
            "h": _selection_diagnostics(h_stats, h_sel, side="H"),
            "a": _selection_diagnostics(a_stats, a_sel, side="A"),
        },
        "n_features": len(feature_names),
        "feature_names": feature_names,
    }

    return SignalFeatureResult(
        train_features=train_features,
        test_features=test_features,
        feature_names=feature_names,
        metadata=metadata,
    )
