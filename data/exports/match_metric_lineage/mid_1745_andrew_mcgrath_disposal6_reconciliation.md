# Player Bottom-Up Reconciliation

- Match mid: 1745
- Rid: 2974
- Team: Essendon
- Player: Andrew Mcgrath
- Metric: disposal6

## Formula

`disposal6` is computed in player processing as:

`groupby(player_id)[disposals].shift(1).rolling(window=20, min_periods=1).sum()`

So this match's rollup equals the sum of disposals from prior matches only.

## Current Row

- Current game disposals: 24
- Stored `disposal6` in pldf row: 458.0

## Bottom-Up Rebuild

- Prior matches available: 147
- Matches used (last 20): 20
- Sum of prior-match disposals used: 458.0
- Difference (`stored - rebuilt`): 0.000000000000

## Files

- Contributors CSV: data/exports/match_metric_lineage/mid_1745_andrew_mcgrath_disposal6_contributors.csv
- Reconciliation CSV: data/exports/match_metric_lineage/mid_1745_andrew_mcgrath_disposal6_reconciliation.csv
