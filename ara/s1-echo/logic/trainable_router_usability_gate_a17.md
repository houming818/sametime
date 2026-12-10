# A17: Trainable Router Usability Gate

## Status

Preregistered before smoke execution.

## Objective

A17 does not search for an optimal TreeHeap partition. It asks a narrower
engineering question: can the probability-residual TreeHeap router be made
trainable, frozen, reloaded, and handed to A16 without losing the already
measured Bayesian READ behavior?

The optimization loss supplies a local direction. It is not the acceptance
criterion and no extremum claim is made.

## Trainable object

Start from the sealed A14 1M/D5 checkpoint. For token probability row `q_t`
and router coordinate `x_t`, every internal node has a trainable axis `w_v`
and threshold `b_v`:

```text
r_v(t) = sigmoid((x_t dot w_v - b_v) / temperature)
```

Probability mass is propagated to both children. Leaf prototypes are weighted
barycentres of the frozen token probability rows, and every token is
reconstructed from its soft leaf mixture. The fixed-budget training loss is:

```text
weighted KL(q_t || qhat_t) + balance_weight * KL(leaf_mass || uniform)
```

Only router axes and thresholds are trainable. Token rows, corpus counts,
vocabulary, depth, A16 READ equation, and evaluation examples remain frozen.

After the fixed training budget, the soft router is hardened at `0.5`, exported
as an ordinary probability-residual TreeHeap checkpoint, reloaded, and passed
to the zero-training A16 Bayesian READ.

## Smoke contract

```text
source checkpoint: A14 1M/D5
depth: 5
steps: 200
seed: 20261004
optimizer: AdamW
learning rate: 0.02
temperature: 0.08
balance weight: 0.01
A16 held-out examples: 10,000
A16 shuffle seeds: 20261001,20261002,20261003
```

No quality observation may terminate training early. The final step is used;
the best intermediate step is recorded only as a diagnostic.

The source checkpoint is the canonical vocabulary-metadata carrier. No
separate vocabulary JSON is required for export.

## Usability gates

The trainable framework is usable in smoke only if all are true:

1. all losses, parameters, gradients, probabilities, and metrics are finite;
2. the first-step router gradient norm is positive;
3. final soft reconstruction loss is below step zero;
4. at least one token hard path changes;
5. hard leaf utilization is at least `0.50` and occupancy entropy at least
   `0.50`;
6. the frozen checkpoint reroutes every token identically after reload and its
   held-out count NLL changes by at most `1e-12`;
7. A16 mechanical gates pass and the trained native leaf beats its matched
   path-shuffle median in both NLL and top-1;
8. relative to the matched original A14 1M/D5 arm, trained leaf top-1 is no
   more than `0.005` lower and NLL no more than `0.02` higher.

Passing establishes a trainable and handoff-safe router framework. It does not
establish an optimal F, improved translation, generation, semantic taxonomy,
or a globally minimal compression loss.

## Claim

`S1-TRAINABLE-ROUTER-A17-C01`: under the fixed smoke contract, a differentiable
TreeHeap router can receive nonzero gradients, change its discrete topology,
remain noncollapsed, freeze/reload exactly, and preserve the existing A16
Bayesian READ usability gate.

## Smoke result

Task `606` completed all 200 optimization steps but failed during export because
the runner referenced a nonexistent standalone vocabulary JSON. The source
checkpoint already carried the required metadata. Task `607` repeated the
identical numeric contract with that interface error repaired and completed.

The mechanical trainability subgates passed:

```text
trainable parameters                 31,775
initial/final soft loss              0.400697 / 0.308388
first gradient norm                  0.111995
changed hard token paths             470 / 512
hard leaf utilization                0.9375
hard occupancy entropy               0.797871
initial/final heldout-count NLL      5.331092 / 5.317751
checkpoint reload                    exact
```

The frozen A16 handoff gate failed on the matched 10,000-example tensor:

```text
                                A14 initializer   A17 trained
native D5 NLL                   4.711246          4.781607
native D5 top-1                0.1464            0.1289
retained full-field NLL gain                      0.3059
retained full-field top-1 gain                    0.3778
```

The allowed regression was `+0.02` NLL and `-0.005` top-1; observed regression
was `+0.070362` and `-0.0175`. Native trained paths still beat matched shuffled
paths, so the field remained causal, but it no longer preserved the initializer
quality.

Status of `S1-TRAINABLE-ROUTER-A17-C01`: **unsupported as a complete usability
gate**. The narrower mechanical claim is supported: the router is
differentiable, changes topology, remains noncollapsed, and reloads exactly.
The failure localizes the missing contract: probability-row reconstruction is
not an adequate surrogate for downstream Bayesian READ. The next gate must
backpropagate a READ objective through the soft field into the router; adding
more reconstruction search is not authorized by this result.

Evidence:
`../evidence/s1_trainable_router_gate_a17/smoke_seed20261004/`.
