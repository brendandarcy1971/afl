# Phase CC Interaction Experiment Report

Generated: 2026-10-05 00:32:17
Run mode: no CV
Plan reference: docs/phase_cc_interaction_plan.md

## Results

| Metric | Baseline v2 | CC Interaction | Delta (CC - Baseline) |
|---|---:|---:|---:|
| Test Log Loss | 0.6221 | 0.6292 | +0.0071 |
| Test Accuracy | 64.21% | 62.44% | -1.78pp |
| Top 10% Accuracy | 94.87% | 94.87% | +0.0000 |
| Top 30% Accuracy | 76.92% | 76.92% | +0.0000 |
| Iso ECE | 0.0000 | 0.0000 | -0.0000 |
| Iso Brier | 0.1868 | 0.1916 | +0.0048 |

## Interaction Metadata

### Thresholds

| Field | Value |
|---|---:|
| threshold_scale | 0.5 |
| chance mean | 0.6297622323036194 |
| chance std | 1.1002757549285889 |
| chance low | 0.07962435483932495 |
| chance high | 1.1799001097679138 |
| context mean | -0.38263440132141113 |
| context std | 0.4158288240432739 |
| context low | -0.5905488133430481 |
| context high | -0.17471998929977417 |

### Interaction Counts

| Split | +1 | -1 | 0 |
|---|---:|---:|---:|
| Train | 52 | 33 | 1491 |
| Test | 10 | 7 | 377 |

## Promotion Decision

- Log loss improved: no
- No meaningful confidence/calibration regression: yes
- Promote feature: no

Artifacts:
- reports/phase_cc_baseline_metrics_(10-26).json
- reports/phase_cc_interaction_metrics_(10-26).json
- reports/phase_cc_interaction_report_(10-26).md

