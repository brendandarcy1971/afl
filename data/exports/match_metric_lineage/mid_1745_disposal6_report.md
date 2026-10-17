# Match Metric Lineage Report

## Match

- Mid: 1745
- Rid: 2974
- Match: Essendon vs West Coast
- Year/Round: 2024 Round 16
- Venue: Docklands
- Metric: disposal6

## Source Definition

- Player-level source rows come from `pldf_processed.parquet`.
- The interim rollup CSV exported by this script is one row per player for this match/rid.
- The home-side xdf value is the mean of `disposal6` across home-team player rows for this rid.
- The away-side xdf value is the mean of `disposal6` across away-team player rows for this rid.
- The net xdf value is `home_mean - away_mean`.

## Rebuild Summary

| Side | Team | Non-null Count | Sum | Mean | Stored xdf |
|---|---|---:|---:|---:|---:|
| Home | Essendon | 23 | 7194.000000 | 312.782609 | 312.782609 |
| Away | West Coast | 23 | 6260.000000 | 272.173913 | 272.173913 |

Expected net = 312.782609 - 272.173913 = 40.608696

Stored `xdf` values:

- `disposal6_home = 312.782609`
- `disposal6_away = 272.173913`
- `net_disposal6 = 40.608696`

Diffs:

- Home diff: 0.000000000000
- Away diff: 0.000000000000
- Net diff: 0.000000000000

## Files

- Player rollups CSV: contains one processed player row per contributing player for this match and metric.
- Summary CSV: contains the reconstructed home/away means and xdf comparison.

