# P02: Large pair-bound fall scale observation

## Motivation

P01 showed that 2,033 observed ordered token pairs can be separated by their
joint outside-context fields better than random, hash, frequency, left-only,
and right-only controls. P02 tests whether that signal survives when many more
real pair objects share the same TreeHeap.

This experiment does not enumerate the full vocabulary Cartesian product.
Pairs with no corpus observations do not define an empirical joint field.
Instead, P02 selects up to 16,384 frequent ordered adjacent pairs observed in
the fixed corpus sample.

## Fixed contract

- seed: `20260926`;
- maximum rows per NIO source: `50,000`;
- pair budget: `16,384`;
- context vocabulary: `1,024`;
- minimum train occurrences: `10`;
- TreeHeap depth: `7` (`128` leaves);
- search proposals: `256`;
- record-level sealed test split: identical deterministic rule to P01;
- device: one RTX 3090 under the existing 270 W limit.

## Questions

1. Does searched joint routing still beat random, pair-hash, frequency,
   left-only, and right-only controls on sealed context NLL?
2. Do 128 leaves remain occupied without severe mass collapse?
3. Does a simple mean of the two unigram fields recover the joint route, or
   does a binding gap remain?
4. Which visible corpus regularities dominate after the pair inventory grows?

## Interpretation

Passing the existing P01 gates at this larger scale supports scalable
pair-field separability. Failure does not refute the existence of pair
structure by itself: evidence must distinguish insufficient context counts,
TreeHeap capacity, and search failure. No result from P02 is a claim that a
closed recursive binder `B(h_a, h_b)` has been learned.
