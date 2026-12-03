# Figure palette

`tools/make_figures.py` draws every figure from three categorical colours plus
chart chrome. The assignment follows the entity, never the rank, so a model
family keeps its colour in every panel it appears in.

| Role | Hex | Used for |
|---|---|---|
| series 1 | `#257de0` blue | XGBoost / tabular models, and the single-series bars |
| series 2 | `#f47230` orange | graph neural networks, and the second fold in a two-fold panel |
| series 3 | `#00b894` aqua | third series where one is needed |
| control | `#9c9c9c` gray | baselines and negative controls (recessive by intent) |
| threshold | `#dc3c3d` red | a pre-registered pass line or a flagged quantity |
| ink | `#191919` / `#666666` | primary and secondary text |
| grid | `#e7e7e7` | hairline, solid, below the marks |

## Why these three

Checked as a set under the all-pairs rule (the strict one, for scatter and
small multiples) against a white surface:

| Check | Result |
|---|---|
| lightness band | all three inside L 0.43–0.78 |
| chroma floor | all three ≥ 0.1 |
| colour-vision-deficient separation | worst pair ΔE 12.6 (deutan), target ≥ 8 |
| normal-vision separation | worst pair ΔE 23.0, floor ≥ 15 |
| contrast against white | orange 2.88 and aqua 2.54 are below 3:1 |

The last row is the reason every figure either labels its marks directly or
ships a CSV twin in `results/tables/` — colour is never the only way to read a
value.

## Rules the figures follow

* no second y-axis anywhere: two quantities means two panels;
* a bar starts at zero. Where the interesting range does not contain zero (MAE
  near 1.1), the mark is a dot with its confidence interval instead of a bar
  drawn from a truncated axis;
* dashes mean a reference line (zero, a pass threshold), never a gridline;
* a legend whenever there are two or more series, plus selective direct labels;
* each figure names its source table in the footnote.
