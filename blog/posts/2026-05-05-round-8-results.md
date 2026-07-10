---
title: "Round 8: 6 from 9, Season at 52/72 (72%)"
date: 2026-05-05
tags: [Tips, Results, Model]
excerpt: "Six from nine in Round 8. The three misses: West Coast (64% favourites) lost to Richmond by 11, GWS (56% on the road) lost to Gold Coast by 20, and the draw between Collingwood and Hawthorn — which nobody predicted."
---

Six from nine. Season sits at 72.2%.

## Results

The headline is the draw. Collingwood and Hawthorn finished 15.3 (93) to 13.15 (93) at the MCG — the model had Hawthorn at 71% and marked it wrong. You can't really argue with that scoring, it's a genuine miss but not one the model could have seen coming.

West Coast at 64% was the more frustrating result — Richmond won by 11 at Optus Stadium, a ground that should have added to the home side's advantage. GWS at 56% on the road to Gold Coast was a coin-flip the model lost, with Gold Coast winning by 20.

The high-confidence calls held: Brisbane Lions (96%) demolished Essendon by 64, Sydney (80%) beat Melbourne by 17, Geelong (80%) beat North Melbourne by 49.

### Technical

| Match | Predicted | Prob | Result | Margin |
|-------|-----------|------|--------|--------|
| Collingwood vs Hawthorn | Hawthorn | 71% | ✗ | Draw |
| Western Bulldogs vs Fremantle | Fremantle | 56% | ✓ | +12 |
| Adelaide vs Port Adelaide | Adelaide | 64% | ✓ | +1 |
| Essendon vs Brisbane Lions | Brisbane Lions | 96% | ✓ | +64 |
| West Coast vs Richmond | West Coast | 64% | ✗ | −11 |
| Geelong vs North Melbourne | Geelong | 80% | ✓ | +49 |
| Carlton vs St Kilda | St Kilda | 56% | ✓ | +39 |
| Sydney vs Melbourne | Sydney | 80% | ✓ | +17 |
| Gold Coast vs GWS | GWS | 56% | ✗ | −20 |

---

## Season: 52/72 (72%)

| Round | Correct | Total | Accuracy | Model |
|-------|---------|-------|----------|-------|
| Opening Round | 3 | 5 | 60% | Logistic |
| Round 1 | 7 | 9 | 78% | Logistic |
| Round 2 | 6 | 7 | 86% | Logistic |
| Round 3 | 4 | 7 | 57% | Logistic |
| Round 4 | 5 | 8 | 63% | Logistic |
| Round 5 | 6 | 9 | 67% | Logistic |
| Round 6 | 8 | 9 | 89% | Phase NN |
| Round 7 | 7 | 9 | 78% | Phase NN |
| Round 8 | 6 | 9 | 67% | Phase NN |
| **Season** | **52** | **72** | **72%** | |

---

## Model Notes

**The draw is an unavoidable blind spot.** No binary classifier picks draws — Collingwood vs Hawthorn finishing level on 93 is the kind of result that lands in the wrong column regardless of the probability assigned. The model had Hawthorn at 61%, which is honest given their form. The draw doesn't reflect a bad read of the game.

**Adelaide winning by 1 at Adelaide Oval is worth noting.** The model had them at 61% against Port Adelaide — a derby at their home ground. They won, but by a single point. Last round Port Adelaide (as the away team at Adelaide Oval) beat a high-confidence Geelong by 30. The model keeps getting the Adelaide Oval direction right but the margins are erratic. Something about that ground produces volatile scorelines.

**Gold Coast over GWS at 56% was a low-confidence flip.** GWS were rated 56% on the road and Gold Coast won by 20. At that probability the model had no conviction and the result was decisive in the other direction — a kind of miss that's tolerable on its own but adds up when paired with bigger misses in the same round.

**West Coast (64%) losing to Richmond is a concern.** Richmond are one of the weaker sides in the competition on rolling stats, and the model still had them as clear underdogs at Optus Stadium. That Richmond won by 11 suggests either the Richmond numbers are improving faster than the rolling window captures, or West Coast's home-ground advantage is weaker than the venue factor implies.
