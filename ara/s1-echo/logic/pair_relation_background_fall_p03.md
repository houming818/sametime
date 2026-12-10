# P03: Pair-relation background-field fall

## Objective

Test whether many ordered token pairs can sequentially fall through one fixed
TreeHeap rule and shape a shared background field whose frozen path embeddings
carry syntactic-relation information.

P03 does not search a global routing function. It fixes the local probability
comparison rule and updates only sufficient statistics on the selected path.

## Relation observation

For context coordinate `c`, define the pair interaction residual

```text
R_ab(c) = log P(c|a,b) + log P(c) - log P(c|a) - log P(c|b)
```

Positive and negative residuals are stored in separate non-negative channels
and normalized. This removes much of the two unigram marginals while preserving
the direction of pair-specific probability change.

## Background update

Each observed pair occurrence falls from root to leaf. At each internal node,
the fixed rule compares Jensen-Shannon distance to the two child prototypes.
The more probable child is selected for the update. Only root and the selected
path receive the pair's relation evidence. No Monte Carlo proposal, syntax
label, gradient, or leaf target participates in this process.

## Sealed ruler

The background is built from unlabeled NIO text using tokenizer output only.
Separate held-out records are parsed after installation by the locally
available `zh_core_web_sm` dependency parser. Labels such as `nsubj`, `obj`,
`amod`, `advmod`, and `conj` are used only to audit frozen embeddings.

## Registered smoke

- fixed seed `20260926`;
- 500 unlabeled build records and 100 held-out parser records;
- at most 20,000 build pair occurrences;
- 128 context coordinates and 512 target words;
- pair distance at most 3;
- 32 leaves;
- no quality-based early stopping.

## Outputs and gates

Record initial-seed versus final-background reconstruction CE, route drift,
leaf utilization, occupancy entropy, relation-label NMI/purity, unseen-pair
metrics, random/pair-hash/left-hash/right-hash controls, label counts, and leaf
examples.

The smoke mechanism passes if values are finite, all requested pair updates
complete, at least half of leaves are used, and the frozen field can be re-read
without state mutation. The stronger relation claim additionally requires
final relation NMI to exceed initial, random, pair-hash, left-hash, and
right-hash controls on the sealed labeled subset. A failed relation gate is
preserved; it is not repaired by post-hoc threshold changes.

## Smoke result (2026-09-26)

The fixed-rule mechanism completed all 20,000 pair-occurrence updates and
passed every mechanical gate. Held-out relation-state reconstruction CE moved
from `5.393925` after seed initialization to `5.342785` after background
growth. Frozen reread was exact. The final tree used 17/32 leaves, with
occupancy entropy `0.497201`; this is operational but already warns of mass
concentration.

The stronger relation claim failed. On 1,223 sealed dependency-labeled pair
occurrences, syntax NMI changed only from `0.133912` to `0.137231`. Controls
were random `0.103778`, pair hash `0.147298`, frequency `0.174437`, left-token
hash `0.269335`, and right-token hash `0.303863`. Exact-unseen-pair NMI was
`0.157975`, but this does not exceed the identity controls.

Therefore sequential pair falls do update a readable shared background, but
the tested local interaction residual does not isolate grammatical relation
from lexical identity. Do not scale this exact construction. Preserve it as a
mechanism-positive, relation-negative result. A successor must explicitly
control lexical identity while retaining the same fixed-rule background
contract.
