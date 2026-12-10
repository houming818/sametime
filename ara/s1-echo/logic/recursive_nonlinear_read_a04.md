# Recursive Nonlinear READ A04

## Question

Does a normalized 16-coordinate TreeHeap route lose functional context because
it is read as a flat linear array, or can nonlinear and recursive
multiplicative READ recover information that a linear decoder cannot?

## Experiment

`P-S1-RECURSIVE-NONLINEAR-READ-A04`

- Freeze the exact 945 token IDs written by A03.
- Recompute A/B/C context views with the registered seed, window and smoothing.
- Train the existing 16-leaf TreeHeap background from A/B only, then freeze it.
- Use the same frozen A/B route centroid as input to every READ arm.
- Split token rows deterministically into 80% READ-train and 20% unseen-token
  READ-test rows. No C-view value or test-row target enters optimization.
- Train three READ arms against the A/B context distribution:
  1. `linear16`: one affine map from the 16 route coordinates to context logits;
  2. `matched_mlp16`: a one-hidden-layer GELU MLP with parameter count matched
     as closely as possible to the recursive arm;
  3. `recursive_multiply16`: lift the 16 route coordinates to ordered leaf
     states, recursively merge adjacent children with sum, difference and
     elementwise-product terms, then decode the root to context logits.
- Evaluate A/B reconstruction and sealed-C prediction on train and unseen-token
  rows. Report NLL, KL above target entropy and Jensen-Shannon divergence.

## Claims

- `S1-READ-NONLINEAR-C01`: nonlinear READ is useful if either nonlinear arm
  improves unseen-token sealed-C NLL over `linear16` by at least `0.02`.
- `S1-READ-RECURSIVE-C02`: recursive composition has TreeHeap-specific value if
  `recursive_multiply16` improves unseen-token sealed-C NLL over the
  parameter-matched MLP by at least `0.01`.
- A train-only gain with no unseen-token gain is recorded as memorization, not
  protocol recovery.

The experiment tests READ expressivity for one frozen route. It does not prove
that the 16-coordinate route contains all language information, and it does
not estimate the capacity of a full independently stored multiresolution
TreeHeap state.

## Smoke Result (2026-09-18)

Io task `528` completed the registered 20K smoke with the exact 945-token A03
list, 733 READ-train rows and 212 unseen-token rows. All mechanical gates
passed. The recursive and matched-MLP arms had nearly equal parameter counts
(`113,393` and `113,499`).

| READ | Train A/B NLL | Unseen C NLL | Unseen C JS |
|---|---:|---:|---:|
| Linear-16 | 4.873450 | **5.023645** | **0.108477** |
| Matched MLP-16 | 4.738427 | 5.084101 | 0.118292 |
| Recursive multiply-16 | **4.607819** | 5.152620 | 0.129309 |

Both registered claims are unsupported. Recursive multiplication clearly
expanded fitting capacity, but its unseen-token C NLL was `0.128975` worse than
linear and `0.068520` worse than the matched MLP. The current recursion
therefore behaves as added nonlinear capacity without evidence of transferable
TreeHeap geometry. A diagnostic successor may preregister learning curves and
regularization; this result must not be relabeled using a post-hoc early stop.
