# P01: Pair-bound fall observation

## Question

When two adjacent tokens are treated as one ordered object, does a TreeHeap fall
separate real corpus pairs by their joint outside-context distribution, or does
the apparent structure reduce to token frequency, hashing, or one side of the
pair?

This is an observation experiment. It does not claim recursive closure,
sentence hashing, READ, translation, or generation.

## Construction

For an ordered adjacent pair `(a, b)`, collect context counts outside the pair:

```text
C_ab[k] = number of context token k near occurrences of (a, b)
p_ab    = normalize(C_ab + alpha)
x_ab    = sqrt(p_ab)
```

The pair is therefore bound before routing. It falls once as `x_ab`; `a` and
`b` do not choose independent paths that are combined afterwards.

The TreeHeap route is a sequence of node-local projections and binary choices.
Its axes and thresholds are initialized deterministically and then searched on
a train-only development split. A sealed record split is used once for final
evaluation.

## Controls

The same pair rows are assigned to leaves by:

1. random balanced-independent assignment;
2. stable pair hash;
3. frequency quantiles;
4. stable hash of the left token only;
5. stable hash of the right token only.

An additional composition audit constructs a pair state from the separately
measured unigram fields of `a` and `b`. Its route agreement with the directly
observed pair field measures how much joint information is absent from a simple
unigram average.

## Registered outputs

- held-out context NLL for the searched route and all controls;
- leaf utilization and occupancy entropy;
- path dependence on left token, right token, and frequency bucket;
- separation of reversed pairs `(a,b)` and `(b,a)` when both exist;
- representative pair and context examples for every occupied leaf;
- exact configuration, source receipts, trace, and SHA-256 manifest.

## Claim P01-C01

The real-corpus pair field supports a non-trivial TreeHeap partition if all are
true:

- all measured values are finite;
- at least 256 pair objects have non-zero fit evidence;
- at least half of leaves are used;
- sealed NLL is lower than random, pair-hash, frequency, left-only, and
  right-only controls;
- the searched development NLL improves over deterministic initialization.

Passing P01-C01 would justify a second experiment that replaces the directly
observed `p_ab` with a learned closed binding operator `B(h_a, h_b)`. It would
not by itself show semantics or recursive sentence composition.

## Falsification and interpretation

- If frequency or one-sided controls match the searched tree, the observed
  split is not evidence for a joint pair field.
- If direct pair states work but unigram composition does not reproduce their
  paths, the missing object is the binding operator, not more decoder training.
- If the direct pair field itself does not beat controls, recursive expansion
  should stop before spending GPU time on longer phrases.

## Result (2026-09-26)

The fixed-seed 20K-rows-per-source run passed the registered P01-C01 gates.
It retained 2,033 ordered pair objects over 512 context dimensions and observed
4,207,367 train-side plus 640,003 sealed-test context events.

```text
searched sealed NLL   5.442301
left-only control     5.573045
right-only control    5.587114
pair-hash control     5.629149
random control        5.631356
frequency control     5.632272
development gain      0.015380
leaf utilization      1.000000
occupancy entropy     0.916095
```

The partition was only weakly tied to frequency bucket (`NMI=0.0673`), while
both token positions contributed (`left NMI=0.4949`, `right NMI=0.4989`). Of
114 observed reverse-pair matches, 80.70% landed in different leaves. A simple
mean of the independently measured unigram fields reproduced only 24.99% of
the direct pair routes.

The leaf examples were dominated by corpus-visible structural regularities:
dates and units, punctuation boundaries, connectives, question endings, and a
smaller number of lexical compounds. Therefore the supported conclusion is
only that an ordered pair field contains reproducible joint routing structure
beyond the registered controls. The experiment does not yet provide a closed
operator `B(h_a, h_b)` capable of constructing that field from two child
states.
