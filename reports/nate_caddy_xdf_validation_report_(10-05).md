# XDF vs PLDF Validation Report: Nate Caddy

## Outcome

- Matches checked: 49
- Comparison rows: 539
- Max |home diff|: 0.000000000000
- Max |away diff|: 0.000000000000
- Max |net diff|: 0.000000000000

All checked cumulative xdf team metrics are reconstructed from team-level means of `pldf_processed.parquet` for the same `rid` and match sides.

## Column Sources

| Column | Source | Meaning |
|---|---|---|
| Expected Home | `pldf_processed.parquet` | Mean of the selected metric across all processed player rows for the home team at that `rid`. |
| Actual Home | `xdf.parquet` | Stored home-side match feature column `<metric>_home` for that `mid`. |
| Expected Away | `pldf_processed.parquet` | Mean of the selected metric across all processed player rows for the away team at that `rid`. |
| Actual Away | `xdf.parquet` | Stored away-side match feature column `<metric>_away` for that `mid`. |
| Expected Net | Derived | `Expected Home - Expected Away`. This is the value the feature builder should write to `net_<metric>`. |
| Actual Net | `xdf.parquet` | Stored match feature column `net_<metric>` for that `mid`. |

For this report, the checked metrics are the player-derived cumulative team measures: `fantasy6`, `disposal6`, `inexperience`, `mg6`, `si6`, `to6`, `ed6`, `cp6`, `cl6`, `i50_6`, and `r50_6`.

## Per-Metric Max Absolute Differences

| Metric | Max |home diff| | Max |away diff| | Max |net diff| |
|---|---:|---:|---:|
| cl6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| cp6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| disposal6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| ed6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| fantasy6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| i50_6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| inexperience | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| mg6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| r50_6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| si6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| to6 | 0.000000000000 | 0.000000000000 | 0.000000000000 |

## Examples

| Year | Round | Match | Metric | Expected Home | Actual Home | Expected Away | Actual Away | Expected Net | Actual Net |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2024 | 12 | Richmond vs Essendon | disposal6 | 251.217391 | 251.217391 | 322.045455 | 322.045455 | -70.828063 | -70.828063 |
| 2024 | 12 | Richmond vs Essendon | ed6 | 10.489761 | 10.489761 | 12.757940 | 12.757940 | -2.268179 | -2.268179 |
| 2024 | 12 | Richmond vs Essendon | fantasy6 | 1665.621739 | 1665.621739 | 2120.786364 | 2120.786364 | -455.164625 | -455.164625 |
| 2024 | 12 | Richmond vs Essendon | i50_6 | 2.504997 | 2.504997 | 2.498424 | 2.498424 | 0.006573 | 0.006573 |
| 2024 | 12 | Richmond vs Essendon | mg6 | 256.486628 | 256.486628 | 265.336991 | 265.336991 | -8.850364 | -8.850364 |
| 2024 | 16 | Essendon vs West Coast | disposal6 | 312.782609 | 312.782609 | 272.173913 | 272.173913 | 40.608696 | 40.608696 |
| 2024 | 16 | Essendon vs West Coast | ed6 | 12.171729 | 12.171729 | 10.405887 | 10.405887 | 1.765842 | 1.765842 |
| 2024 | 16 | Essendon vs West Coast | fantasy6 | 2079.373913 | 2079.373913 | 1876.304348 | 1876.304348 | 203.069565 | 203.069565 |
| 2024 | 16 | Essendon vs West Coast | i50_6 | 2.494956 | 2.494956 | 2.360699 | 2.360699 | 0.134257 | 0.134257 |
| 2024 | 16 | Essendon vs West Coast | mg6 | 265.934959 | 265.934959 | 240.718773 | 240.718773 | 25.216186 | 25.216186 |
| 2024 | 18 | Collingwood vs Essendon | disposal6 | 272.956522 | 272.956522 | 321.434783 | 321.434783 | -48.478261 | -48.478261 |
| 2024 | 18 | Collingwood vs Essendon | ed6 | 10.793517 | 10.793517 | 12.487691 | 12.487691 | -1.694173 | -1.694173 |
| 2024 | 18 | Collingwood vs Essendon | fantasy6 | 1836.434783 | 1836.434783 | 2125.556522 | 2125.556522 | -289.121739 | -289.121739 |
| 2024 | 18 | Collingwood vs Essendon | i50_6 | 2.678361 | 2.678361 | 2.692882 | 2.692882 | -0.014521 | -0.014521 |
| 2024 | 18 | Collingwood vs Essendon | mg6 | 258.291570 | 258.291570 | 275.142872 | 275.142872 | -16.851302 | -16.851302 |

## Appendix: Worked Example

Worked row: 2024 Round 16, Essendon vs West Coast, metric `disposal6` (`rid=2974`, `mid=1745`).

1. Home expectation from `pldf_processed.parquet`:
   `Essendon` has 23 player rows with non-null `disposal6` at `rid=2974`.
   Sum = 7194.000000, so mean = 7194.000000 / 23 = 312.782609.
   This becomes `Expected Home = 312.782609`.

2. Away expectation from `pldf_processed.parquet`:
   `West Coast` has 23 player rows with non-null `disposal6` at `rid=2974`.
   Sum = 6260.000000, so mean = 6260.000000 / 23 = 272.173913.
   This becomes `Expected Away = 272.173913`.

3. Net expectation:
   `Expected Net = Expected Home - Expected Away = 312.782609 - 272.173913 = 40.608696`.

4. Stored xdf values for the same match:
   `Actual Home = 312.782609` from `disposal6_home`.
   `Actual Away = 272.173913` from `disposal6_away`.
   `Actual Net = 40.608696` from `net_disposal6`.

5. Comparison outcome:
   Home diff = 0.000000000000, Away diff = 0.000000000000, Net diff = 0.000000000000.
   All three are zero, so the xdf row matches the pldf-derived expectation exactly.

## Notes

- This check validates the cumulative player-derived team metrics only.
- Outcome-based fields such as `team_won`, `team_margin`, `team_more_shots`, and `team_shot_margin` come from `mdf_processed.parquet`, not `pldf_processed.parquet`, and are out of scope for this report.
