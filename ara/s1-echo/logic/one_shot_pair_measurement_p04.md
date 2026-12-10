# P04: One-shot two-token measurement

## Question

After many ordered token-pair occurrences shape a frozen TreeHeap background,
can one shared measurement of the resulting hidden state emit the complete
ordered pair `(a,b)`?

This is not autoregressive decoding. The measurement produces one categorical
distribution over a registered pair codebook. One argmax chooses one codebook
row, and that row contains both output tokens.

## Fixed construction

1. Rebuild the P03 fixed-rule background from unlabeled NIO text.
2. Freeze all TreeHeap statistics.
3. For each pair occurrence, form the hidden measurement state from its soft
   route plus its residual relative to the route-weighted leaf prototype.
4. Select the most frequent pair classes using build records only.
5. Train a shared linear joint READ on build occurrences.
6. Evaluate exact pair recovery on disjoint held-out records.

The primary comparison is paired: a seed-initialized background and the same
background after all registered pair falls each receive an identically
initialized READ, the same optimizer schedule, and the same sealed records.

## Controls

- most-frequent pair;
- hard-leaf majority codebook;
- route-only linear READ;
- full hidden states shuffled against training targets.

## Registered smoke

- seed `20260926`;
- P03 smoke material: 500 build records, 100 held-out records, 20,000 pair
  falls, 512 target words, 128 context coordinates, 32 leaves;
- up to 256 pair classes, selected without held-out inspection;
- 400 fixed optimizer steps;
- no quality-based early stopping.

## Claim

`S1-PAIR-ONE-SHOT-P04-C01` is supported only if the held-out set contains at
least 100 registered pair occurrences and the full one-shot joint READ has
higher exact top-1 accuracy after background growth than before growth and than
every registered control. Top-k and separate left/right accuracy are
descriptive; they cannot replace exact ordered-pair accuracy.

## Paired result (2026-09-27)

The one-shot measurement is operational but the registered background-effect
claim is rejected. On 2,401 held-out occurrences from a 256-class ordered-pair
codebook, the seed background reached exact top-1/top-5
`0.519783/0.902541`; after 20,000 pair falls, the same READ contract reached
`0.514786/0.891295`. Exact top-1 changed by `-0.004998`, and top-5 by
`-0.011245`.

The final full hidden-state READ remained far above most-frequent-pair
`0.077468`, hard-leaf codebook `0.170346`, route-only linear READ `0.120783`,
and shuffled-hidden READ `0.077468`. Therefore one categorical measurement can
recover both tokens of many registered pairs without autoregression. However,
the capacity resides mainly in the within-leaf residual: the path alone is
weak, and growing the tested background slightly harms rather than improves
pair recovery.

Do not describe the 51.48% exact result as a benefit of pair falls. It is an
existence result for one-shot two-token readout from the complete state, and a
negative result for the tested background update's effect on that readout.
