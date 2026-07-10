---
title: "Round 10: 5 from 9, Season at 65/90 (72%)"
date: 2026-05-21
tags: [Results, Analysis]
excerpt: "Five from nine. The worst round since Round 3. Two low-confidence calls flipped, one medium, and a high-confidence GWS pick collapsed at Optus."
---

Five from nine. Worst round since Round 3. Season drops to 72.2%.

## Results

The high-confidence card was four-from-five — Sydney, Gold Coast, St Kilda and Fremantle all delivered. Fremantle at 96% over Essendon won by 43, Sydney by 6, Gold Coast by 25, St Kilda by 36. So far so normal.

The fifth high-confidence call was GWS at 86% over West Coast at Optus. Lost by 17. That's a bad one — a big-confidence away pick that finished comfortably the wrong way. West Coast came in 3-7 and the model still rated GWS as effectively a lock. The Eagles' home record at Optus has been a recurring blind spot all season.

Two low-confidence calls also flipped. Brisbane Lions were picked at 54% against Geelong at the Gabba; Geelong won by 41. Carlton vs Western Bulldogs went 56% to the Bulldogs; Carlton won by 12. Low-confidence calls being wrong is fine — the model isn't claiming much — but two of them in the same round drags the count quickly.

And the medium-confidence one: Hawthorn 63% over Melbourne at the MCG, Melbourne won by 39. Same pattern as Round 9's Fremantle vs Hawthorn miss — the model is over-rating away-side travel-adjusted form against home favourites.

### Technical

| Match | Predicted | Prob | Result | Margin |
|-------|-----------|------|--------|--------|
| Brisbane Lions vs Geelong | Brisbane Lions | 54% | ✗ | −41 |
| Sydney vs Collingwood | Sydney | 80% | ✓ | +6 |
| Gold Coast vs Port Adelaide | Gold Coast | 80% | ✓ | +25 |
| Adelaide vs North Melbourne | Adelaide | 64% | ✓ | +68 |
| Melbourne vs Hawthorn | Hawthorn | 63% | ✗ | −39 |
| Carlton vs Western Bulldogs | Western Bulldogs | 56% | ✗ | −12 |
| Essendon vs Fremantle | Fremantle | 96% | ✓ | +43 |
| St Kilda vs Richmond | St Kilda | 80% | ✓ | +36 |
| West Coast vs GWS | GWS | 86% | ✗ | −17 |

---

## Season: 65/90 (72%)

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
| Round 10 | 5 | 9 | 56% | Phase NN |
| **Season** | **65** | **90** | **72%** | |

---

## Model Notes

**The high-confidence bucket cracked.** GWS at 86% losing to a 3-7 West Coast side is the kind of result that drags the high-confidence accuracy down sharply. Four of the previous five high-confidence calls landed cleanly, but this one was decisive in the wrong direction — West Coast didn't sneak it, they won by 17. The model has been consistently overrating travelling sides against the Eagles at Optus, and Round 10 is the most expensive example yet.

**Two low-confidence misses in the same round is unlucky but not anomalous.** Brisbane at 54% and the Bulldogs at 56% were both calls where the model wasn't really picking — those are coin-flip games and they happened to both land tails. The Brisbane vs Geelong margin (Geelong by 41) is the more interesting one. The model rated the Lions slightly ahead based on average margin and shot-margin signals; Geelong's actual structure has been the best in the competition for five rounds and that's not being fully captured.

**Melbourne over Hawthorn keeps a pattern alive.** Round 9 had Hawthorn at 56% losing to Fremantle at Optus. Round 10 had Hawthorn at 63% beating Melbourne… no, the model picked Hawthorn and Melbourne won. Either way, two rounds in a row the model has picked Hawthorn on travel-adjusted form features and the home side has won comfortably. There's a venue-form interaction the feature set is missing.

**Adelaide put 68 on North Melbourne and the model only rated them 64%.** Cleanest win of the round in margin terms, but the probability was conservative. North Melbourne's recent ball-use numbers dragged the rating down — those signals have been over-weighted against bottom-six opposition this season.

**Season at 72% with eleven rounds in.** The Phase NN model has been live since Round 6 and has gone 8, 7, 6, 8, 5 (34/45 = 76%) — running noticeably hotter than the logistic stretch from Opening Round through Round 5 (31/45 = 69%). Round 10 is the first genuinely poor week from the new model. Variance is part of the deal at this level of granularity; the underlying trend since the switch is still positive.
