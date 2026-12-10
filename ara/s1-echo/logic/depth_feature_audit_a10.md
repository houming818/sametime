# A10: Depth Feature Audit

## Question

Does the best A09 falling-tree arm form interpretable discriminative features
at internal nodes, or does it mainly split tokens by frequency, source, or
other nuisance variation?

## Frozen reconstruction contract

- source experiment: A09 task 541;
- arm: `l32_reverse-c16f2_random_s21003`;
- rows per source: `500000`;
- leaves: `32`;
- order: `random`;
- seed: `21003`;
- seed tokens: `64`;
- split iterations: `4`;
- alpha: `0.05`;
- schedule: `beta 16 -> 2`, `balance 0 -> 1`;
- expected sealed-C NLL: `4.992762973593261`;
- expected leaf utilization: `0.90625`;
- expected active-token count: `945`;
- expected target-id SHA-256:
  `f01e8fd8e9f531cff7496994bb399fe1610772b8106115fcb2253010c5702007`.

The reconstruction is valid only if the frozen metrics and target-id hash
match within the registered tolerance. A mismatch invalidates interpretation
but must be retained as evidence.

## Audit outputs

For every internal node export:

1. left/right accumulated mass;
2. JS divergence between child prototypes;
3. context dimensions with the largest signed prototype difference;
4. context dimensions with the largest finite log-odds magnitude;
5. representative tokens preferring each branch, weighted by probability of
   reaching the node;
6. per-node hashes and a whole-tree hash.

## Interpretation boundary

Every non-identical pair of child prototypes defines a numerical
discriminant. That alone is not semantic evidence. A semantic interpretation
requires coherent token examples and coherent context dimensions at the same
node. This audit does not validate sentence FOLD, READ, generation, or a
human-named ontology.

## Execution ladder

1. compile and deterministic toy/unit checks;
2. `20K/source` smoke to validate file shape and finite metrics;
3. frozen `500K/source` reconstruction on `io`;
4. compare reconstructed metrics and hashes with A09;
5. inspect node reports before changing the embedding algorithm.

## Formal result (2026-09-20)

Io tasks `542--543` completed. The 20K smoke exported all 31 internal nodes.
The frozen 500K/source reconstruction reproduced A09 exactly:

- active tokens: `945`;
- target-id hash: exact match;
- sealed-C NLL: `4.992762973593261`;
- leaf utilization: `0.90625` (`29/32` leaves);
- A/B route JS: `0.00006120840564962915`;
- seed route drift: `0.05003973828851563`;
- tree hash: `7965a3671224c63b4f3c2fdca8a8979b32ed14c1e104fc0e720e41cecc38f2e6`.

The tree has real, inspectable numerical discriminants, but the strongest
ones are dominated by language/script and surface form. The root separates
Chinese tokens and contexts from Latin/English fragments (`child JS 0.5714`).
The next levels prominently separate numerals/time-like material,
punctuation, character fragments, English subword morphology, and
source/register-like clusters. Some lower nodes contain plausible topical or
functional groupings, but this single-seed audit does not establish a stable
semantic ontology.

Mean child-prototype JS by depth was approximately
`0.57, 0.30, 0.21, 0.05, 0.04`. The schedule makes fine-level occupancy more
balanced, while most separability is consumed at coarse language/form axes.

Decision: the numerical-feature-existence claim is supported. The stronger
claim that falling installation discovers progressively semantic features is
open. The next semantic test must control language/script, frequency and
surface-form axes before interpreting residual splits.
