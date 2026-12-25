![misspec-doe-bench](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/misspec-doe-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/misspec-doe-bench/actions/workflows/tests.yml)

A layout is optimal for a model. What is it worth when the field follows another one? This benchmark scores any layout against seven kinds of fields, three ways to analyse the trial, three ways to lose plots, and heavy-tailed errors. The scores for the fields are exact formulas, not simulations.

**[Try it in the browser](https://lunganlungpg.github.io/misspec-doe-bench/)** · [Maths](docs/methods.md)

![Analysis models and layouts compared](assets/bench.svg)

## What came out

Twelve treatments in four replicates on a field of 6 × 8 plots. Efficiency of the layouts when all are analysed with an AR(1)×AR(1) model (best layout in the table = 1):

| Layout | AR(1) is right | Average over seven fields | Worst field |
| --- | ---: | ---: | ---: |
| completely random | 0.83 | 0.82 | 0.75 |
| random blocks | 0.91 | 0.90 | 0.82 |
| optimal for AR(1) | **1.00** | 0.97 | 0.95 |
| optimal for a smooth surface | 0.95 | 0.95 | 0.84 |
| compromise over all seven, average | 0.99 | **1.00** | **0.99** |
| compromise over all seven, worst case | 0.98 | 0.99 | 0.97 |

- **A compromise layout costs almost nothing:** 1 % if AR(1) is right, and at most 1 % in any other field.
- **The layout for AR(1) is robust too.** The layout made for a smooth surface is not: it loses 16 % with machine strips.
- **The analysis matters more than the layout.** For AR(1) fields, moving from a block analysis to the AR(1) analysis cuts the variance by 27 %. Moving from random blocks to the best layout cuts it by 9 %.
- **Spatial models can flatter themselves.** With independent errors they report only 80 % of the true variance, because the assumed correlation is wrong.
- **Losing the poorest plots hurts most.** With 20 % of the plots lost this way, a treatment disappeared completely in one trial of four, and the 95 % intervals of the rest covered 93 %. The choice of layout changed little here.

## Quick start

```bash
git clone https://github.com/lunganlungpg/misspec-doe-bench
cd misspec-doe-bench
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

Score your own layout. Save it as a CSV file that looks like the field:

```bash
misspec-bench my_layout.csv --blocks my_replicates.csv
```

```
6 x 8 plots, 12 treatments, analysis: AR(1) x AR(1)
truth                         variance  efficiency  honesty
independent                      0.623       0.999     0.71
AR(1) x AR(1)                    0.238       1.106     1.00
Matern, oblique                  0.093       1.101     1.06
...
```

Efficiency compares with random shuffles inside the replicates (above 1 is better). Honesty is the variance the analysis reports, divided by the true one (below 1 is too optimistic).

```python
import numpy as np
import misspecbench as B

replicate = np.kron([[0, 1], [2, 3]], np.ones((3, 4), int)).ravel()
grid = B.Grid(6, 8, replicate)
layout = B.optimised(grid, 12, [f(grid) for f in B.TRUTHS.values()], np.random.default_rng(1))
for row in B.score(layout, grid, 12):
    print(row)
```

Add your own field: any function that takes a `Grid` and returns a covariance matrix can join `B.TRUTHS`.

## The seven fields

| Field | Covariance of the plots |
| --- | --- |
| independent | no pattern |
| AR(1)×AR(1) | correlation 0.6 between neighbours in both directions, nugget 0.2 |
| Matérn, oblique | smoothness 3/2, twice as long along a direction 30° off the rows |
| linear slope | a fertility gradient in a random direction |
| smooth surface | a random two-dimensional spline surface |
| season mean | mean of six visits under Gneiting's non-separable space-time covariance |
| machine strips | every column of plots has its own level |

```mermaid
flowchart LR
  T[Truth: covariance, losses, tails] --> P[Performance]
  L[Layout] --> P
  A[Analysis model] --> P
  P --> V[True variance]
  P --> H[Honesty]
  V --> F[Efficiency and Pareto front]
```

## Limits

- The working models use fixed parameters. An analysis that estimates the correlation from the data would adapt better, at the price of extra noise.
- The compromise layouts were optimised for the same seven fields on which they are scored.
- One field size is studied in the table. Use the command line tool for yours.

## References

- Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science* 11, 89–121.
- Gilmour, A. R., Cullis, B. R. and Verbyla, A. P. (1997). Accounting for natural and extraneous variation in the analysis of field experiments. *JABES* 2, 269–293.
- Gneiting, T. (2002). Nonseparable, stationary covariance functions for space-time data. *JASA* 97, 590–600.
- Martin, R. J. (1986). On the design of experiments under spatial correlation. *Biometrika* 73, 247–277.
- Rodríguez-Álvarez, M. X. et al. (2018). Correcting for spatial heterogeneity in plant breeding experiments with P-splines. *Spatial Statistics* 23, 52–71.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
