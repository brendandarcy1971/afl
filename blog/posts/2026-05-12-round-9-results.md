---
title: "Round 9: 8 from 9, Season at 60/81 (74%)"
date: 2026-05-12
tags: [Tips, Results, Model]
excerpt: "Eight from nine in Round 9. The one miss: Hawthorn (56%) lost at Fremantle by 15. Best round of the season alongside Round 6."
---

Eight from nine. Season up to 74.1% — the best round of the season alongside Round 6.

## Results

The high-confidence calls mostly held up — Brisbane Lions, Sydney, GWS, Geelong and Melbourne all won as expected, several by big margins. Geelong put 122 on Collingwood at the MCG, GWS beat Essendon by 14, Melbourne handled West Coast by 32.

One miss. Fremantle vs Hawthorn was always a 50/50 — Hawthorn were rated 56% but Fremantle won at Optus by 15. Fine, that's what low confidence looks like.

The Port Adelaide vs Western Bulldogs game was the most interesting result — the model rated the Bulldogs as away favourites at 68% and they won by 2 points at Adelaide Oval. Right tip, brutally tight game. Worth noting because the Logistic model would have had Port at home favourites here, and Phase NN reading it the other way (and getting it right) is the kind of signal that's been building since the model switch.

### Technical

| Match | Predicted | Prob | Result | Margin |
|-------|-----------|------|--------|--------|
| Fremantle vs Hawthorn | Hawthorn | 56% | ✗ | −15 |
| Brisbane Lions vs Carlton | Brisbane Lions | 87% | ✓ | +11 |
| Port Adelaide vs Western Bulldogs | Western Bulldogs | 68% | ✓ | +2 |
| North Melbourne vs Sydney | Sydney | 79% | ✓ | +8 |
| GWS vs Essendon | GWS | 81% | ✓ | +14 |
| Gold Coast vs St Kilda | Gold Coast | 54% | ✓ | +29 |
| Geelong vs Collingwood | Geelong | 80% | ✓ | +54 |
| Melbourne vs West Coast | Melbourne | 94% | ✓ | +32 |
| Richmond vs Adelaide | Adelaide | 86% | ✓ | +37 |

---

## Season: 60/81 (74%)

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
| Round 9 | 8 | 9 | 89% | Phase NN |
| **Season** | **60** | **81** | **74%** | |

---

## Model Notes

**The Phase NN model picked the Western Bulldogs at Adelaide Oval as 68% away favourites — and they won by 2.** This is the model reading Port Adelaide differently than the logistic model did. Across Rounds 3, 4, 7 and 8, the previous model kept rating Port confidently at Adelaide Oval and getting flipped. Phase NN reading the Bulldogs as the better side here, and the 2-point margin landing in their favour, is the cleanest piece of evidence so far that the new model handles this venue better.

**Brisbane Lions and GWS were both heavy favourites in tight games.** Brisbane at 87% beat Carlton by 11; GWS at 81% beat Essendon by 14. The model is right about who wins these games but the margins are narrower than the probabilities imply. Two close wins in the same week from supposedly dominant sides is worth watching — if either side eventually drops one, the high-confidence accuracy will take a hit.

**Geelong at the MCG against Collingwood (80%, +54) was the cleanest result.** Big favourite, big margin, no drama. After last round's misadventures these are the games the model is built for.

**The low-confidence call at Gold Coast vs St Kilda went the right way.** Gold Coast at 54% on the road, won by 29. The probability didn't reflect what turned out to be a one-sided game, but at this level of confidence the model isn't claiming to know — and getting it right is a bonus rather than an expectation.
