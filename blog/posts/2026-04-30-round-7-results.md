---
title: "Round 7: 7 from 9, Season at 46/63 (73%)"
date: 2026-04-30
tags: [Tips, Results, Model]
excerpt: "Seven from nine in Round 7. The two misses: Gold Coast (56% on the road) lost to Hawthorn by 49, and Geelong (79%) lost to Port Adelaide by 30 at Adelaide Oval."
---

Seven from nine. Season up to 73.0%.

## Results

7/9 correct. The two misses were a low-confidence call going the other way (Gold Coast at 56% on the road at UTAS — Hawthorn won by 49) and a high-confidence call that blew up (Geelong at 79% at Adelaide Oval — Port Adelaide won by 30). Western Bulldogs at 54% home favourites lost to Sydney by 66, but the model had Sydney as the tip there. Melbourne were rated 79% favourites and won comfortably, which is the model working as intended.

### Technical

| Match | Predicted | Prob | Result | Margin |
|-------|-----------|------|--------|--------|
| Western Bulldogs vs Sydney | Sydney | 56% | ✓ | +66 |
| Richmond vs Melbourne | Melbourne | 79% | ✓ | −54 |
| Hawthorn vs Gold Coast | Gold Coast | 56% | ✗ | +49 |
| Essendon vs Collingwood | Collingwood | 71% | ✓ | −77 |
| Port Adelaide vs Geelong | Geelong | 79% | ✗ | +30 |
| Fremantle vs Carlton | Fremantle | 81% | ✓ | +14 |
| St Kilda vs West Coast | St Kilda | 80% | ✓ | +101 |
| Brisbane Lions vs Adelaide | Brisbane Lions | 80% | ✓ | +52 |
| GWS vs North Melbourne | GWS | 64% | ✓ | +7 |

---

## Season: 46/63 (73%)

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
| **Season** | **46** | **63** | **73%** | |

---

## Model Notes

**Hawthorn vs Gold Coast was the most embarrassing miss.** Gold Coast rated 56% on the road at UTAS — basically a coin flip — and Hawthorn won by 49. The model saw this as a genuine contest; the result was anything but. Hawthorn's rolling numbers still look moderate but they keep winning by large margins when they win.

**Geelong (79%) losing to Port by 30 is a pattern.** Port Adelaide at Adelaide Oval have now beaten two high-confidence opponents this season. The model weights travel and rolling averages heavily but Adelaide Oval's home-ground effect may be stronger than the features capture.

**The Gold Coast (56%) miss is expected variance.** In that range the model is essentially flipping a coin. Hawthorn winning by 49 is a lopsided result, but at low confidence the model never claimed conviction.

**GWS won by 7 as a 64% favourite.** Right call, uncomfortable margin. They've now won three straight games by 1, 7, and 7 points in situations where the model had them as clear favourites. The model is right about the direction but consistently overstates their dominance.
