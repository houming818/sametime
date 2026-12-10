# Dynamic vocabulary and background field hypothesis

Date: 2026-09-28

Status: `hypothesis / unverified`

## Hypothesis

Freezing vocabulary size `V` is an experimental control, not a desirable permanent
TreeHeap constraint. Vocabulary growth and TreeHeap capacity growth should be treated
as separate operations.

For route dimension `L`, the current two-token background field is:

```text
W in R^(L^2 x V)
```

The hypothesis distinguishes two events:

1. A new trigram composed only of existing tokens updates values in `W` and does not
   change its shape.
2. A previously unknown token extends the vocabulary from `V` to `V+1`, receives a
   route distribution from the current TreeHeap parameter tree, and extends the
   background field by one output column:

```text
W in R^(L^2 x V) -> W' in R^(L^2 x (V+1))
```

Increasing TreeHeap depth or leaf count is a separate capacity decision. A new token
does not by itself require TreeHeap expansion; it may initially share the existing
route space.

## Predicted growth order

```text
new token
-> allocate token ID
-> construct token features from observed training context
-> compute its route distribution with the current TreeHeap parameter tree
-> append a background-field output column
-> update the background field
-> expand TreeHeap only if a registered capacity test fails
```

## Required validation

A future experiment must begin from a frozen checkpoint, add a sealed batch of new
tokens, and test all of the following:

- old-token predictions remain within a preregistered tolerance;
- each new token obtains a finite, noncollapsed route distribution;
- new tokens can be written to and read from the expanded background field;
- checkpoint save/reload preserves the expanded vocabulary and field exactly;
- memory growth is measured against the expected `O(L^2 * delta_V)` cost;
- TreeHeap expansion is not triggered unless a separate capacity gate fails.

This document records an architectural hypothesis only. P07 and P08 used fixed
vocabularies and provide no direct evidence for dynamic vocabulary growth.
