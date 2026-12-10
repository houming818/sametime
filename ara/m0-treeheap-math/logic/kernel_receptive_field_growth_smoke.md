# M0-KERNEL-GROWTH-SMOKE-C01: TreeHeap Kernel receptive-field growth

Status: preregistered mechanism smoke; no language or emergence claim.

## Question

Treat the existing token readout as a one-node kernel. Can the same readout
family be enlarged over addressed TreeHeap paths without changing its
one-node starting point, and does each larger window expose strictly more
recoverable information?

## Construction

Each sample contains eight binary leaf tokens. A complete depth-three
TreeHeap is built deterministically by averaging each left/right pair:

```text
15 nodes: root; 2 half means; 4 pair means; 8 leaves
```

The readout parameter container always has all 15 addressed slots, but a
window mask opens only the first `1`, `3`, `7`, or `15` breadth-first slots.
All non-root path parameters are zero initialized, so every arm must produce
identical logits before training.

The target is the original eight-token leaf sequence. No SVO, POS, grammar,
semantic role, or hand-written structure class is supplied.

## Predictions

1. Initial logits for windows 1/3/7/15 are equal within `1e-7`.
2. The exact Bayes conditional NLL decreases strictly as the window opens.
3. A learned readout approaches the corresponding oracle ordering.
4. Mirroring the input tree while retaining the original target damages the
   learned addressed readout for windows larger than one.
5. Window 15 can approach exact leaf reconstruction; window 1 cannot.

## Interpretation boundary

Passing proves only that a larger addressed TreeHeap kernel is a functioning
conservative extension of the one-node token kernel. It does not prove that
language supplies this hierarchy, that an encoder can induce it, or that a
larger kernel improves a real checkpoint.

