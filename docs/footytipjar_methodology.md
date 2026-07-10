# FootyTipJar — Methodology (sourced from their "How it works" page)

*Captured 2026-04-16*

---

## How the model works

Match predictions use a **domain decomposition framework**. Each game is broken into six contest domains — Contest, Territory, Retention, Chance, Finish, and Pressure — each capturing a different dimension of how teams compete.

Domain advantages are updated via **online learning** after every match (walk-forward safe — no future data leaks) and combined through **adaptive Ridge regression with recency weighting** to produce a composite match proxy. Non-linear adjustments layer on rest, travel, lineup strength, venue familiarity, weather, and injury impact.

The proxy feeds a **heteroscedastic margin model** — one regression estimates the predicted margin, a second estimates match-specific uncertainty. Win probability is derived from the normal CDF, giving calibrated confidence levels: when the model says 70%, the team really does win about 70% of the time.

**Continuous improvement:** Domain ratings carry prior-season state into the new year and recalibrate with each round's results. Mid-to-late season predictions benefit from updated form signals and refined player projection baselines.

---

## Methodology and integrity

All results are from genuine out-of-sample walk-forward backtests. For each round, the model only uses data available before that round's games begin. No future information leaks into predictions.

Tips are generated before the first game of each round and locked in — they are not revised after any games have been played. The process matches exactly what would happen in a real tipping competition.

Evaluation metrics include tip accuracy, log loss, Brier score, margin MAE/RMSE, and calibration curves comparing predicted probability to actual win rate.

---

## Finals projections

Finals matchups are derived from the projected ladder and simulated round-by-round through the full McIntyre finals system — Wild Card, Qualifying & Elimination Finals, Semi Finals, Preliminary Finals, and the Grand Final.

Team strength ratings are computed from the H&A season predictions using log-odds aggregation. Head-to-head probabilities for each finals matchup are derived from the difference in team ratings, with margins calibrated to AFL scoring variance.

Each round's predicted outcomes determine the next round's matchups — winners advance, losers are eliminated or drop to the appropriate semi-final — all the way through to a projected premier. Player projections, projected scores, and market odds are generated for every finals game just like the regular season (excluding Brownlow votes and fantasy scores).

Finals projections update dynamically as the home-and-away season progresses, ladder positions shift, and team ratings evolve.
