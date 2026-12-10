# C13: Bounded Reversible Annealing FOLD

Date: 2026-08-16

Claim: `S3-BOUNDED-ANNEALING-FOLD-C13`

Status: proposed / untested. The preceding operator smoke is diagnostic only.

## Motivation

The runtime TreeHeap already has exact address coverage and an algebraically
reversible `root + detail bands` representation. The current learned lifting
FOLD is nevertheless free to change activation scale at every recursive step:

\[
d=r-P_\theta(l), \qquad p=l+U_\theta(d).
\]

On 32 real WMT rows from the frozen C10 checkpoint, the operator smoke found:

| FOLD | coordinate energy ratio | root RMS | leaf-to-root gain CV |
|---|---:|---:|---:|
| checkpoint learned lifting | 457.75 | 16.62 | 0.887 |
| fixed `0.5` lifting | 366.82 | 14.08 | 0.887 |
| orthogonal Haar | 1.00 | 0.169 | 0.000 |
| deterministic depth alpha | 248.26 | 11.78 | 1.110 |

All four transforms closed numerically. These values prove neither semantic
failure nor translation degradation. They show that exact closure alone does
not specify a stable latent scale.

## Separation of responsibilities

### Numerical contract

The annealing operator must provide a bounded, reversible and trainable state
space independently of language semantics:

\[
F(\mathcal K,\mathcal K)\subseteq\mathcal K,
\qquad (l,r) \longleftrightarrow (p,d).
\]

### Semantic contract

Language data and task loss determine which child relations are retained in
the parent and which remain in addressed detail bands. Numerical stability
must not be left for final token cross-entropy to discover accidentally.

## Candidate operator

Let the runtime node domain be a centrally symmetric convex set `K`. Define:

\[
m=\frac{l+r}{2}, \qquad d=\frac{r-l}{2}.
\]

Use a bounded data-dependent gate:

\[
g_\theta(d)=\frac12+\rho\tanh f_\theta(d),
\qquad 0\leq\rho<\frac12,
\]

and form:

\[
p=g_\theta(d)\odot l+
\left(1-g_\theta(d)\right)\odot r.
\]

Since `d` is retained and the gate depends only on `d`, recover:

\[
m=p-\left(1-2g_\theta(d)\right)d,
\qquad l=m-d, \qquad r=m+d.
\]

This is a candidate, not an accepted TreeHeap law.

## Claim

Under matched data, Decoder, parameter budget and update stream, a bounded
reversible annealing FOLD should:

1. keep root and detail activation scales finite across lengths and depths;
2. retain exact `FOLD -> UNFOLD` closure;
3. preserve useful gradient flow into shared FOLD parameters;
4. avoid the severe repetition and redundant reads seen in C12;
5. match or improve held-out task quality over current learned lifting.

The claim is implementation-bounded. It does not claim that a bounded latent
domain is sufficient for semantic abstraction or consciousness.

## Registered arms

| Arm | Parent/detail rule | Purpose |
|---|---|---|
| `L` | current learned lifting | historical baseline |
| `M` | mean/difference | bounded fixed baseline |
| `H` | orthogonal Haar | energy-preserving baseline |
| `G` | bounded reversible learned gate | proposed operator |
| `G-flat` | matched non-recursive control | test recursive value |

All arms receive identical Butterfly-communicated leaves. Trainable arms use
identical embeddings, Decoder, optimizer, clipping, rows, update stream and
checkpoint selection. Parameter counts must differ by less than 2% or be
matched with inert parameters.

## Predict and proof gates

### P0: algebra and identity

- closure maximum absolute error below a preregistered float32 tolerance;
- exact row, stream and initialization hashes;
- no NaN/Inf in states, logits, gradients or optimizer state.

### P1: scale stability

Across length buckets and every depth, report root/detail RMS, coordinate
energy ratio, maximum activation and slope against `log2(valid_leaf_count)`.
`G` must reduce growth relative to `L` without clipping most coordinates.

### P2: gradient health

- measure the Jacobian of the full pair transform `(l,r) -> (p,d)`, not only
  the root projection;
- report gate/kernel parameter-gradient norms;
- report gate-boundary occupancy and tanh saturation;
- reject a stable arm whose semantic branch receives negligible gradients.

### P3: task and structural causality

Report full held-out NLL, BLEU, repetition and length buckets, plus source
shuffle, pre-FOLD pair break, detail ablation and wrong-sample detail tests.
The candidate passes only if task quality is non-inferior and recursive/detail
state remains causally used.

### P4: scale generalization

Train on registered short/medium widths, then evaluate longer legal widths
without changing shared FOLD parameters.

## Architect objections

1. **Convex mixing may be too weak.** A parent restricted to the coordinatewise
   convex hull of its children may not create a new semantic direction.
2. **The gate sees only the difference.** Pairs with the same `r-l` receive the
   same gate even when midpoint and context differ.
3. **Coordinatewise closure is basis dependent.** A learned rotation changes
   box membership without changing semantics.
4. **Gate values do not bound the full Jacobian.** Since `g` depends on `d`,
   derivative cross-terms remain; `f_theta` also needs a measured Lipschitz
   contract.
5. **Recursive contraction attenuates individual leaves.** Average root weight
   is naturally `1/N`; detail paths and shared local updates must carry learning.
6. **Exact closure is not compression.** Full `root + details` has the same
   continuous dimension as the leaves.
7. **Bounded norm is not semantic concentration.** Retrieval geometry and
   margins require independent evidence.
8. **Normalization may erase count/confidence.** Coverage must be represented
   separately without contaminating semantic amplitude.
9. **Final token loss may keep the old shortcut.** Decoder can ignore parent
   states and read leaf/detail carriers.
10. **Parameters remain flat matrices.** This proposal changes a shared kernel
    on a runtime TreeHeap, not the parameter-memory topology.

## Falsification

Reject the candidate as default FOLD if closure fails; stability comes mainly
from saturation/clipping; semantic parameters receive negligible gradient;
matched quality degrades without structural benefit; detail/address causality
disappears; `G-flat` matches recursion; or longer legal widths leave the state
domain or lose source conditioning.

## Evidence plan

```text
evidence/s3_bounded_annealing_fold_c13/
  smoke/{L,M,H,G,G-flat}/
  formal_seed_*/{L,M,H,G,G-flat}/
  comparison.json
```

The existing `s3_fold_resolution_operator_smoke/seed12101` is motivation only.

## Matched training smoke (2026-08-16)

Three fresh models were trained for 300 steps on the same 4,096 WMT rows, with
the same seed, minibatch stream, decoder, optimizer, and allocated parameter
count (34,448,396). Their initialization and stream hashes match exactly.

| FOLD arm | best valid NLL | test NLL | source-shuffle delta | depth-0 pair-break delta | diagnostic token BLEU-4 | adjacent repetition |
|---|---:|---:|---:|---:|---:|---:|
| learned lifting | 8.0565 | 8.0511 | +0.6657 | +0.0351 | 0.7613 | 5.54% |
| reference, zero origin | 8.0159 | **7.9446** | +0.6042 | **+0.1073** | 0.6600 | **1.95%** |
| reference, embedding-mean origin | **8.0164** | **7.9410** | +0.6223 | +0.0895 | 0.5876 | 5.41% |

Both reference-normalized arms remained differentiable and invertible to
numerical precision. The zero-origin arm had reconstruction MSE `7.95e-15`,
maximum absolute error `5.07e-6`, and root RMS `0.0468`.

This smoke supports only a narrow statement: bounded reference-normalized FOLD
is a trainable replacement candidate, and numerical stability can coexist with
a small likelihood improvement and stronger sensitivity to broken child
pairing. It does **not** show useful generation. The reported BLEU routine is a
home-grown, add-one-smoothed BPE-token metric on only 16 sentences, scaled from
0 to 100. Values from 0.59 to 0.76 are uniformly unusable and must not be used
to rank the arms. Adjacent repetition is likewise only a collapse diagnostic,
not a quality metric. Formal generation evaluation requires decoded examples,
the complete fixed test set, and a standard implementation such as sacreBLEU.

Important limitation: all wrappers allocate the same parameters, but the fixed
reference arms do not use the old learned lifting predictor/update parameters
in their forward pass. Equal allocated parameter count is therefore not equal
effective capacity. Multiple seeds and a learnable bounded reference gate are
required before this claim can be upgraded beyond smoke evidence.
