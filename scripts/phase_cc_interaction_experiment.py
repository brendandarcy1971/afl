#!/usr/bin/env python3
"""Run baseline vs chance/context interaction Phase NN experiment.

Implements the plan in docs/phase_cc_interaction_plan.md end-to-end:
- baseline Phase NN run
- interaction-enabled Phase NN run
- metric comparison and promotion decision
- saved JSON snapshots and markdown report
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.train_phase_nn import run as run_phase_train

REPORTS_DIR = PROJECT_ROOT / "reports"
V2_METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "v2" / "phase_model_metrics.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    v = metrics.get(key)
    return float(v) if v is not None else None


def _pp(v: float | None, pct: bool = False, digits: int = 4) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v * 100.0:.2f}%"
    return f"{v:.{digits}f}"


def _delta(new: float | None, old: float | None, pct_points: bool = False) -> str:
    if new is None or old is None:
        return "-"
    d = new - old
    if pct_points:
        return f"{d * 100.0:+.2f}pp"
    return f"{d:+.4f}"


def _build_report(
    baseline: dict[str, Any],
    cc: dict[str, Any],
    month_tag: str,
    run_cv: bool,
) -> str:
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    b_logloss = _metric(baseline, "test_log_loss")
    c_logloss = _metric(cc, "test_log_loss")
    b_acc = _metric(baseline, "test_accuracy")
    c_acc = _metric(cc, "test_accuracy")
    b_top10 = _metric(baseline, "top_10_percent_accuracy")
    c_top10 = _metric(cc, "top_10_percent_accuracy")
    b_top30 = _metric(baseline, "top_30_percent_accuracy")
    c_top30 = _metric(cc, "top_30_percent_accuracy")

    b_cal = (baseline.get("calibration") or {}).get("isotonic") or {}
    c_cal = (cc.get("calibration") or {}).get("isotonic") or {}
    b_ece = _metric(b_cal, "ece")
    c_ece = _metric(c_cal, "ece")
    b_brier = _metric(b_cal, "brier")
    c_brier = _metric(c_cal, "brier")

    interaction_meta = cc.get("phase_cc_interaction_0p5sd", {})

    # Promotion criteria from plan.
    crit_logloss = (c_logloss is not None and b_logloss is not None and c_logloss < b_logloss)

    # "No meaningful regression" heuristic for confidence/calibration.
    top30_regress = (c_top30 is not None and b_top30 is not None and (c_top30 - b_top30) < -0.5)
    ece_regress = (c_ece is not None and b_ece is not None and (c_ece - b_ece) > 0.01)
    crit_no_regression = (not top30_regress) and (not ece_regress)
    promoted = crit_logloss and crit_no_regression

    lines: list[str] = []
    lines.append("# Phase CC Interaction Experiment Report")
    lines.append("")
    lines.append(f"Generated: {gen_ts}")
    lines.append(f"Run mode: {'with CV' if run_cv else 'no CV'}")
    lines.append(f"Plan reference: docs/phase_cc_interaction_plan.md")
    lines.append("")

    lines.append("## Results")
    lines.append("")
    lines.append("| Metric | Baseline v2 | CC Interaction | Delta (CC - Baseline) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Test Log Loss | {_pp(b_logloss)} | {_pp(c_logloss)} | {_delta(c_logloss, b_logloss)} |")
    lines.append(f"| Test Accuracy | {_pp(b_acc, pct=True)} | {_pp(c_acc, pct=True)} | {_delta(c_acc, b_acc, pct_points=True)} |")
    lines.append(f"| Top 10% Accuracy | {_pp(b_top10, digits=2)}% | {_pp(c_top10, digits=2)}% | {_delta(c_top10, b_top10)} |")
    lines.append(f"| Top 30% Accuracy | {_pp(b_top30, digits=2)}% | {_pp(c_top30, digits=2)}% | {_delta(c_top30, b_top30)} |")
    lines.append(f"| Iso ECE | {_pp(b_ece)} | {_pp(c_ece)} | {_delta(c_ece, b_ece)} |")
    lines.append(f"| Iso Brier | {_pp(b_brier)} | {_pp(c_brier)} | {_delta(c_brier, b_brier)} |")
    lines.append("")

    lines.append("## Interaction Metadata")
    lines.append("")
    if interaction_meta:
        chance = interaction_meta.get("chance", {})
        context = interaction_meta.get("context", {})
        train_counts = interaction_meta.get("train_counts", {})
        test_counts = interaction_meta.get("test_counts", {})

        lines.append("### Thresholds")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("|---|---:|")
        lines.append(f"| threshold_scale | {interaction_meta.get('threshold_scale', '-')} |")
        lines.append(f"| chance mean | {chance.get('mean', '-')} |")
        lines.append(f"| chance std | {chance.get('std', '-')} |")
        lines.append(f"| chance low | {chance.get('low_threshold', '-')} |")
        lines.append(f"| chance high | {chance.get('high_threshold', '-')} |")
        lines.append(f"| context mean | {context.get('mean', '-')} |")
        lines.append(f"| context std | {context.get('std', '-')} |")
        lines.append(f"| context low | {context.get('low_threshold', '-')} |")
        lines.append(f"| context high | {context.get('high_threshold', '-')} |")
        lines.append("")

        lines.append("### Interaction Counts")
        lines.append("")
        lines.append("| Split | +1 | -1 | 0 |")
        lines.append("|---|---:|---:|---:|")
        lines.append(
            f"| Train | {train_counts.get('plus_one', '-')} | {train_counts.get('minus_one', '-')} | {train_counts.get('zero', '-')} |"
        )
        lines.append(
            f"| Test | {test_counts.get('plus_one', '-')} | {test_counts.get('minus_one', '-')} | {test_counts.get('zero', '-')} |"
        )
        lines.append("")
    else:
        lines.append("No interaction metadata found in CC run metrics.")
        lines.append("")

    lines.append("## Promotion Decision")
    lines.append("")
    lines.append(f"- Log loss improved: {'yes' if crit_logloss else 'no'}")
    lines.append(f"- No meaningful confidence/calibration regression: {'yes' if crit_no_regression else 'no'}")
    lines.append(f"- Promote feature: {'yes' if promoted else 'no'}")
    lines.append("")

    lines.append("Artifacts:")
    lines.append(f"- reports/phase_cc_baseline_metrics_({month_tag}).json")
    lines.append(f"- reports/phase_cc_interaction_metrics_({month_tag}).json")
    lines.append(f"- reports/phase_cc_interaction_report_({month_tag}).md")
    lines.append("")

    return "\n".join(lines) + "\n"


def run_experiment(run_cv: bool) -> tuple[Path, Path, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    month_tag = datetime.now().strftime("%m-%y")

    # 1) Baseline
    run_phase_train(
        run_cv=run_cv,
        use_cc_interaction=False,
        use_phase_signal_features=False,
    )
    baseline_metrics = _load_json(V2_METRICS_PATH)
    baseline_out = REPORTS_DIR / f"phase_cc_baseline_metrics_({month_tag}).json"
    _save_json(baseline_out, baseline_metrics)

    # 2) CC interaction candidate
    run_phase_train(
        run_cv=run_cv,
        use_cc_interaction=True,
        use_phase_signal_features=False,
    )
    cc_metrics = _load_json(V2_METRICS_PATH)
    cc_out = REPORTS_DIR / f"phase_cc_interaction_metrics_({month_tag}).json"
    _save_json(cc_out, cc_metrics)

    # 3) Comparison report
    report_text = _build_report(baseline_metrics, cc_metrics, month_tag, run_cv)
    report_out = REPORTS_DIR / f"phase_cc_interaction_report_({month_tag}).md"
    report_out.write_text(report_text, encoding="utf-8")

    return baseline_out, cc_out, report_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline vs cc-interaction Phase NN experiment")
    parser.add_argument(
        "--with-cv",
        action="store_true",
        help="Run with CV mode in training pipeline (default runs with --no-cv for speed).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_out, cc_out, report_out = run_experiment(run_cv=args.with_cv)
    print(str(baseline_out))
    print(str(cc_out))
    print(str(report_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
