# Hierarchical Phrase Embedding H01

> **Status: superseded before execution.** No GPU task or formal evidence was
> produced. The design incorrectly placed a learned phrase composer after a
> fixed token embedding. The intended mechanism is BPE-style progressive
> installation: establish the base-token background first, then let repeated
> units, compounds, short phrases, and longer phrases fall through the same
> inherited TreeHeap. See `progressive_bpe_treeheap_fall_b01.md`.

## Definition

In this project, HPE means **Hierarchical Phrase Embedding**. It is a dynamic
TreeHeap phrase node, not the Hewlett Packard Enterprise name and not a new
tokenizer merge rule. A frequent stable phrase may later be cached as a token,
but this experiment tests composition before caching.

## Claim

`S1-HPE-C01`

Shared left/right phrase operators can recursively combine train-only
root-unfold token coordinates into an order-sensitive phrase state. When whole
sentence prefixes provide the training pressure, this state should generalize
to held-out root-modifier compounds better than additive or commutative Bayes
composition.

## Operator

For background field `rho`, left state `a`, and right token state `b`:

```text
r_a = log(a / rho)
r_b = log(b / rho)
h(a,b) = softmax(log(rho) + r_a A_left + r_b A_right + bias).
```

`A_left`, `A_right`, and the predicate decoder are shared by every compound.
Token coordinates are fixed root-unfold outputs built from train-only sentence
contexts. There is no trainable token lookup or compound lookup.

The prefix of `葡萄干是甜的` is composed recursively:

```text
h_1 = h(rho, 葡萄)
h_2 = h(h_1, 干)
h_3 = h(h_2, 是)
P(predicate | prefix) = decoder(h_3).
```

The exact held-out root-modifier pair is absent from gradients. Components and
shared sentence templates remain visible through other pairs.

## Data Contract

Controlled Chinese compositional grammar:

- formal roots: 24;
- modifiers: `干 汁 酒 酱 粉 片 糕 汤`;
- predicate vocabulary: 16;
- eight sentence/function tokens;
- each compound has modifier-derived attributes plus one root-derived
  attribute;
- multiple sentence-prefix templates apply shared pressure;
- pair split is deterministic and fixed: one quarter of root-modifier pairs
  are held out; model seeds do not change the split.

This controlled grammar proves or rejects the mechanism only. It is not
evidence of open-domain Chinese understanding.

## Arms

1. additive accumulation of fixed token coordinates plus trained decoder;
2. commutative static Bayesian product plus trained decoder;
3. ordered HPE with shared `A_left/A_right` plus trained decoder;
4. GRU over the same fixed token coordinates as a task-learnability control;
5. HPE trained after a fixed permutation of token coordinates.

All arms use the same train/held-out pairs, target sets, optimizer budget, and
model seed. Evaluation uses gold-set NLL, probability mass assigned to the
three valid predicates, and whether top-1 belongs to that set. HPE also reports
JS divergence between `(root, modifier)` and `(modifier, root)` states.

## Execution

Smoke:

- 12 roots, 4 modifiers, 4 leaves;
- 200 optimization steps;
- model seed `19701`;
- no formal queue unless finite/normalization and task-learnability checks pass.

Formal, if smoke is operational:

- 24 roots, 8 modifiers, 8 leaves;
- 1,000 optimization steps;
- fixed split seed/policy;
- model seeds `19701..19705`;
- RTX 3090 with existing 270 W cap.

## Gates

The formal mechanism is supported only if:

- every arm is finite and all states normalize within `1e-6`;
- GRU held-out top-1-in-set is at least `0.90`, proving task learnability;
- mean HPE held-out gold-set NLL is at least `0.05` below additive and static
  Bayes;
- mean HPE held-out top-1-in-set is at least `0.90` and no seed is below `0.80`;
- every HPE seed has reversed-compound state JS above `1e-4`;
- shuffled-coordinate HPE is at least `0.02` worse in mean gold-set NLL;
- the explicit held-out `葡萄 + 干` example assigns top-1 to one of its valid
  attributes in at least four of five seeds.

Failure preserves the result. Passing supports dynamic phrase composition in
the controlled grammar, not lexicalized Chinese semantics, BPE replacement,
generation, or translation.
