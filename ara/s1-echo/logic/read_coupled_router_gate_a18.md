# A18: READ-Coupled Router Gate

## Status

Preregistered after the A17 failure and before A18 smoke execution.

## Motivation

A17 proved that the probability-residual router is mechanically trainable, but
its probability-row reconstruction objective changed `470/512` hard paths and
degraded frozen Bayesian READ. More optimization of the same surrogate is not
authorized.

A18 changes the gradient source. Bayesian masked-token READ NLL is computed
from the soft TreeHeap field and backpropagated through the field into router
axes and thresholds:

```text
masked context -> Bayesian READ NLL -> soft leaf field -> router
```

There is no trainable Decoder. This isolates the first serial-gradient bridge.

## Fixed smoke contract

```text
initializer: sealed A14 1M/D5 checkpoint
router: soft binary TreeHeap, depth 5
train region: WMT valid English from line 1,200,000
train examples: 20,000
sealed gate region: WMT valid English from line 1,250,000
sealed examples: 10,000
steps: 200
batch: 256
seed: 20261005
learning rate: 0.005
temperature: 0.08
balance weight: 0.001
```

All steps run. No best-step checkpoint or quality early stop is allowed.

## Gates

1. finite parameters, probabilities, losses, and gradients;
2. positive first-step router gradient;
3. final training-region Bayesian READ NLL below step zero;
4. at least one hard token path changes;
5. hard leaf utilization and occupancy entropy each at least `0.50`;
6. checkpoint reload reproduces assignments and heldout-count NLL exactly;
7. on the untouched 10,000-example gate region, the final hard checkpoint
   passes A16 mechanical and path-causality gates;
8. versus the matched A14 initializer, final D5 top-1 is no more than `0.005`
   lower and D5 NLL no more than `0.02` higher.

## Claim

`S1-READ-COUPLED-ROUTER-A18-C01`: a Bayesian READ objective can send useful
gradients through the soft probability field into the TreeHeap router and
produce a noncollapsed, reload-stable hard checkpoint that preserves the
matched unseen-region READ usability gate.

Passing does not establish an optimal F, a learned Decoder, translation, or
generation.

## Smoke result

Task `608` completed the fixed contract. Every mechanical subgate passed:

```text
trainable parameters                 31,775
initial/final train READ NLL         4.906687 / 4.672743
first gradient norm                  0.260095
changed hard token paths             417 / 512
hard leaf utilization                0.96875
hard occupancy entropy               0.757120
checkpoint reload                    exact
```

The untouched hard-checkpoint A16 gate failed:

```text
                                A14 initializer   A18 trained
D5 NLL                          4.775107          4.899335
D5 top-1                       0.1398            0.1213
```

Observed regression was `+0.124228` NLL and `-0.0185` top-1, beyond both
registered allowances. Native trained paths still beat shuffled paths, but
READ-coupled soft optimization did not produce a usable hard handoff.

Status of `S1-READ-COUPLED-ROUTER-A18-C01`: **unsupported**. This does not
reject serial gradients. It rejects the current combination of soft routing,
fixed-temperature training, and post-training hard thresholding as a sufficient
handoff mechanism. A no-training soft-versus-hard audit is required before any
successor changes the optimizer or adds a Decoder.

Evidence: `../evidence/s1_read_coupled_router_a18/smoke_seed20261005/`.

### No-training soft/hard localization audit

Task `609` evaluated the original and trained routers on the already opened
10,000-example gate tensor without updating any parameter:

```text
                              soft NLL       hard NLL
A14 initializer              4.955857       4.775107
A18 READ-coupled router      4.758578       4.899335
```

The A18 soft field improves unseen NLL by `0.197279` over the matched A14 soft
field and is `0.016529` better than the original A14 hard checkpoint. The same
A18 parameters lose `0.140757` NLL when thresholded to one hard path. Therefore
the observed A18 gate failure is localized to the soft-to-hard handoff rather
than unseen READ generalization.

This supports a narrower serial-gradient mechanism claim: Bayesian READ loss
can improve the continuous TreeHeap probability field on unseen examples. It
does not rescue `S1-READ-COUPLED-ROUTER-A18-C01` as written because that claim
required a usable hard checkpoint. The next usability gate should retain soft
routing as the valid first implementation and treat sparsification/hardening as
a later optimization problem, or train an explicit soft/hard consistency
contract. It should not resume unconstrained F search.
