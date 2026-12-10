# C08: From one-node token readout to an addressed TreeHeap Kernel

Date: 2026-08-10

Status: completed; primary language claim not supported, addressed-path
causality supported.

## Question

The frozen bilingual model ends each decoder step with a one-state token
projection. M0 showed that opening more addressed states can reveal more
recoverable information in a constructed hierarchy. C08 asks the narrower
real-language question: can an equal-capacity residual Kernel use descendants
of the TreeHeap node already selected by recursive READ?

This is not an SVO or grammar experiment. No syntactic labels, roles, tree
targets, or semantic classes are introduced.

## Frozen base

The experiment starts from the immutable C03 best checkpoint:

```text
ara/s3-generation/evidence/s3_treeheap_butterfly_bilingual_full/checkpoint_best.pt
SHA-256 821ce8123d78817b37ff8f0a68458fd59427a7af555f93c7c87c297f28861c1d
```

The encoder, Butterfly communication, FOLD, recursive route, GRU, and token
output matrix are frozen. Only a new zero-initialized read adapter is trained.
Turning the adapter off must recover the original checkpoint exactly.

## Equal-capacity arms

Every arm owns seven low-rank parameter slots. Only the relative TreeHeap path
assigned to each slot changes:

| arm | seven slot inputs |
|---|---|
| `k1` | root, root, root, root, root, root, root |
| `k3` | root, L, R, root, L, R, root |
| `k7` | root, L, R, LL, LR, RL, RR |

For each node at which the frozen recursive decoder stops with mass `m_i`, the
adapter adds:

```text
delta_i = sum_s Up_s(tanh(Down_s(H[path_s]))) / sqrt(7)
context' = context + sum_i m_i * delta_i
```

All `Up` matrices start at zero. Therefore every arm starts from the exact
frozen model even though `Down` differs by seed.

## Data and optimization

- WMT massive local file, no NAS reads.
- Frozen evaluation split inherited from C03.
- Training source interval starts at raw line 8,000,000 and contains 100,000
  lines per arm.
- Seeds: 9401, 9402, 9403.
- Same batch order within each seed for all three arms.
- Adapter rank 16, AdamW, learning rate 0.001, at most 2,000 updates.
- FP32 on io; existing GPU power and frequency limits remain enabled.

## Registered observations

1. Native held-out NLL.
2. Adapter-off NLL and exact logit equality with the frozen checkpoint.
3. Mirror damage: only the adapter's relative paths are mirrored.
4. Wrong-sample damage: adapter inputs are rolled across the batch while the
   frozen base context remains unchanged.
5. Adapter gradient and parameter norms.

## Primary prediction

K7 must beat the equal-capacity K1 root-only control by at least `0.005` mean
NLL and improve in every seed. K7 mirror and wrong-sample damage must be
positive. K3 is an ordered intermediate observation, not a required monotonic
gate.

## Boundary

Passing would show that the current checkpoint contains useful information in
relative descendant addresses that a larger token Kernel can read. It would
not show human-readable grammar, an optimal TreeHeap topology, autonomous
logic, dialogue ability, or superiority over another architecture.

## Results

All nine formal arms completed on io. Each arm trained exactly 57,344 adapter
parameters for 2,000 updates over the same 100,000-line interval. The frozen
checkpoint held-out NLL was `3.560127` in every arm. Zero initialization and
adapter-off both reproduced frozen logits exactly (`max_abs_diff = 0`).

| seed | K1 NLL | K3 NLL | K7 NLL | K7 gain over K1 |
|---:|---:|---:|---:|---:|
| 9401 | 3.545352 | 3.547228 | 3.546515 | -0.001163 |
| 9402 | 3.548429 | 3.545839 | 3.548700 | -0.000271 |
| 9403 | 3.547794 | 3.550294 | 3.550102 | -0.002308 |
| mean | 3.547192 | 3.547787 | 3.548439 | -0.001247 |

The registered quality prediction failed. K7 did not beat K1 by `0.005`; it
was slightly worse in every seed. K3 was also slightly worse on average and
beat K1 in only one seed. At this frozen checkpoint, assigning equal adapter
capacity to a larger relative-path receptive field did not improve held-out
language NLL over repeatedly transforming the stopped node itself.

The causal observations did pass:

- K1 mirror damage was exactly zero, as expected for a root-only window.
- K7 mirror damage was positive in every seed: mean `+0.003852` NLL.
- K7 wrong-sample damage was positive in every seed: mean `+0.014450` NLL.
- Every adapter had non-zero gradients and trained path parameters.

Therefore the experiment supports only a narrower statement: the adapter can
learn sample-specific, left/right-addressed corrections from descendant
states. It does not support the stronger claim that opening those descendants
is a better token readout than the equal-capacity one-node control.

## Interpretation and next gate

The result rules out a simple scale-up rule:

```text
larger addressed token window -> automatically lower language NLL
```

Three explanations remain compatible with the evidence: the frozen recursive
READ may already compress the useful context into each stopped node; the
descendant coordinates may not be aligned for this shallow residual adapter;
or training only the read adapter may be too late for encoder and decoder to
form a larger private protocol together. These are hypotheses, not results.

Do not immediately increase K again. A follow-up must first distinguish
"information is absent" from "information exists but the adapter cannot use
it", for example by measuring a frozen linear/nonlinear oracle on each
relative path and then preregistering a joint-write/read experiment only if
the oracle shows recoverable information beyond K1.
