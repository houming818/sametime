# Semantic Context Rank A03 Evidence

Io task `526` computed the spectrum of the fixed 500K-per-source context field
without training a TreeHeap model. The authoritative run is
`formal_500k_seed20001/` and contains the frozen 945-token list.

Main result:

- numerical affine rank: `944`;
- probability effective rank: `73.622`;
- square-root probability effective rank: `25.840`;
- 15D to 16D explained-energy gain: `0.792` percentage points in probability
  space and `0.340` percentage points in square-root probability space;
- 16D retained energy: `55.42%` probability and `75.31%` square-root;
- 64D retained energy: `74.92%` probability and `84.44%` square-root;
- 128D retained energy: `86.53%` probability and `90.00%` square-root;
- 256D retained energy: `96.23%` probability and `95.68%` square-root.

A/B bases explained sealed-C energy at almost the same rates, indicating that
the long dimensional tail is stable rather than a single-view artifact.
These SVD curves are optimistic unconstrained bounds, not proof that a
nonnegative TreeHeap decoder reaches them.
