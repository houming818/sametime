# Semantic Context Rank A03

## Question

Before changing TreeHeap capacity, estimate the intrinsic linear dimension of
the fixed 500K-per-source context field. In particular, determine whether the
current normalized 16-leaf route (15 affine degrees of freedom) is sufficient,
and how much optimal residual is removed by an unnormalized sixteenth degree
of freedom.

## Contract

Experiment: `P-S1-SEM-CONTEXT-RANK-A03`.

- Reuse the 500K frequency cache and deterministic target-selection rule from
  task `524`: budget 512 plus recursive parent closure, seed-independent.
- Scan the same 500K records from each NIO source into deterministic A/B/C
  context views, with window 3 and smoothing alpha 0.05.
- Freeze the resulting target IDs and write them as evidence.
- No TreeHeap fitting, decoder training, lexical labels, or capacity sweep.
- Compute spectra for both the centered probability matrix `P` and centered
  square-root probability matrix `sqrt(P)`.
- A/B defines the train field. C remains a held-out field for projecting onto
  A/B principal subspaces.

## Metrics

For A/B and C report:

- numerical affine rank;
- Shannon effective rank;
- participation-ratio rank and stable rank;
- explained and residual energy at dimensions
  `8, 15, 16, 31, 32, 63, 64, 127, 128, 256, 512`;
- the incremental energy captured by dimension 16 after dimension 15;
- held-out C residual when projected onto A/B principal subspaces.

For exact convex representation by `L` decoder prototypes, centered ordinary
rank greater than `L-1` is a lower-bound proof that exact representation is
impossible. It does not determine approximate nonnegative rank. Tail-energy
curves are optimistic linear lower bounds: a nonnegative stochastic decoder
cannot be assumed to outperform the unconstrained optimum.

## Interpretation

- If dimension 16 removes substantial residual beyond 15, an explicit energy
  coordinate may be useful.
- If both 15 and 16 retain large residual but 32 or 64 sharply closes it,
  route capacity has a spectral basis for expansion.
- If 15/16 already retain nearly all energy while TreeHeap remains behind
  PCA-16, the main defect is route learning or convex geometry rather than
  nominal dimension.

## Result (2026-09-17)

Io task `526` completed the registered 500K-per-source audit with the same 945
active units as task `524`. It performed no TreeHeap or decoder training. A/B
and sealed C produced nearly identical spectra, so the measured dimensional
tail is stable across corpus views.

Both centered probability and square-root probability matrices had numerical
affine rank `944`. Exact representation by a 15-dimensional simplex or a
16-dimensional unconstrained linear coordinate is therefore impossible.

| Space | Effective rank | Participation rank | 15D explained | 16D explained | Dimension-16 increment |
|---|---:|---:|---:|---:|---:|
| Probability | 73.622 | 16.166 | 54.625% | 55.418% | 0.792 pp |
| Square-root probability | 25.840 | 5.667 | 74.969% | 75.309% | 0.340 pp |

Removing normalization and exposing one additional linear degree of freedom
would reduce the remaining optimal linear residual by only `1.75%` in
probability space and `1.36%` in square-root probability space. Full float
range does not change this dimensional result.

| Dimensions | Probability explained | Hellinger/sqrt explained | Held-out C sqrt explained by A/B basis |
|---:|---:|---:|---:|
| 16 | 55.42% | 75.31% | 74.86% |
| 32 | 64.68% | 79.46% | 78.97% |
| 64 | 74.92% | 84.44% | 83.89% |
| 128 | 86.53% | 90.00% | 89.38% |
| 256 | 96.23% | 95.68% | 95.04% |

The theoretical conclusion is not that 128 leaves are automatically optimal
for the downstream task. It is that `15 -> 16` cannot repair the observed
compression, while 32/64/128 correspond to materially different retained
geometry. Because these are unconstrained SVD optima, they are optimistic
lower bounds for a nonnegative stochastic TreeHeap decoder.
