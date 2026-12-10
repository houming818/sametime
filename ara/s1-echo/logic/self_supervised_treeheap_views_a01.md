# Self-Supervised TreeHeap Views A01

## Claim

`S1-SELF-VIEW-C01`

Without a lexical ontology or human similarity labels, independent corpus
views can provide a self-supervised signal for TreeHeap placement. A route
learned by predicting one view's context distribution from another should
generalize to a sealed third view, while an explicit tree-distance penalty
should improve route stability without collapsing leaf use.

## Data Contract

Use the same non-overlapping NIO releases and 32K SentencePiece snapshot as
`P-S1-NIO-BPE-FALL-B02`. The smoke reads the first 20,000 records from each
source. Assign each complete record, before reading its text fields, to one of
three views by

```text
view = (line_index * 17 + source_index * 37) mod 3
```

All text fields from one record remain in the same view. No SimLex, WordNet,
HowNet, POS, synonym, or other human label may enter selection, training, or
model choice. View C is never used in an optimizer objective.

Use the B02 five-resolution expansion and frequency selection: requested
budget 512 plus recursive parent closure, 16 leaves, context window 3, seed
`20001`.

## Arms

All arms share exact initialization, observations, decoder capacity, optimizer,
240 steps, and balance weight.

1. `own_view`: A predicts A and B predicts B.
2. `cross_predict`: A predicts B and B predicts A.
3. `cross_stable`: cross prediction plus normalized Tree-Wasserstein distance
   between A and B routes.

The normalized tree distance sums the absolute probability-mass difference in
corresponding subtrees at every non-root depth and divides by twice the tree
depth. It lies in `[0, 1]` and distinguishes local from cross-root movement.

## Held-Out Readout

For rows with non-zero context mass in all three views, report:

- A/B routes predicting sealed C context NLL;
- A-B and mean A/B-to-C JS and Tree-Wasserstein distances;
- shuffled-row cross-prediction NLL;
- leaf use, largest-leaf fraction, occupancy entropy, and conservation;
- objective and component traces;
- matched initialization hashes and count hashes.

Training support is selected only from rows with non-zero mass in A and B.
Whether a row exists in C must not affect optimizer support. The three-view
intersection is computed only after training support is fixed and is used
only for held-out reporting.

## Gates

Mechanical:

- exactly 20,000 records from every source;
- all three views and all five stages contain context pairs;
- at least 300 active units have non-zero rows in A, B, and C;
- finite objectives and gradients;
- route-mass conservation below `1e-6`;
- each arm lowers its registered training objective.

Claim observations:

- `cross_predict` sealed-C NLL is lower than `own_view`;
- `cross_stable` sealed-C NLL is no more than `0.05` above `cross_predict`;
- `cross_stable` A-B Tree-Wasserstein is at least `0.02` below
  `cross_predict`;
- unshuffled cross prediction beats frequency-matched row permutation;
- `cross_stable` uses at least 75% of leaves and no leaf holds more than 20%
  of common active units.

Failure is retained. Passing this smoke would support an unlabeled
self-optimization signal, not human lexical semantics, generation, or
translation. A full-corpus successor requires a new preregistration.

## Smoke Result (2026-09-17)

Io task `518` is the authoritative corrected smoke. Task `517` first passed
numerically, but its optimizer support was selected from the A/B/C
intersection; code review identified that C therefore influenced row
selection. Task `518` fixed optimizer support to A/B only. All 950 selected
units happened to be active in every view, so the corrected run reproduced
the same values exactly, but only task `518` satisfies the sealing contract.

The run consumed exactly 20,000 records per source and formed 20,000 records
in each view. A/B/C contained 19,050,359 / 18,918,386 / 18,623,203 context
pairs. All five stages were non-empty, all 950 selected units were active in
all views, initialization hashes matched, objectives and gradients were
finite, and every mechanical gate passed.

Sealed-C NLL was own-view/cross-predict/cross-stable
`4.612935/4.612799/4.599779`. Plain cross prediction improved over own-view by
only `0.000136`, a positive but negligible point estimate. Adding the
registered stability term produced the material `0.013020` improvement over
plain cross prediction. It reduced A-B Tree-Wasserstein from `0.036422` to
`0.010580`; unshuffled/shuffled cross NLL was `4.604628/6.187698`. All 16
leaves were used and the largest held `13.79%` of common units. Every
registered smoke gate passed.

One important limitation remains: mean A/B-to-C Tree-Wasserstein was
`0.038880` for cross-stable versus `0.035434` for plain cross prediction.
Thus the stability term aligned the two optimized views and improved C
prediction, but did not improve route agreement with the unseen C
observation. This is a supported one-seed mechanism smoke, not evidence of a
fully view-invariant semantic geometry. Replication and a separately
preregistered scale test are required before self-optimization is adopted as
the default placement objective.
