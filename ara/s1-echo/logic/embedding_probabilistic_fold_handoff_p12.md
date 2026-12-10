# P12: Embedding to Probabilistic FOLD Handoff

Date: 2026-09-28

Claim: `S1-EMBEDDING-PROBABILISTIC-FOLD-HANDOFF-P12-C01`

Status: `not_supported` as a complete smoke gate (task `637`)

## Architecture correction

P12 does **not** instantiate the project's previously registered F function.
Its dense transition tensor `T(k|i,j)` has no TreeHeap path, node-local split
axis, threshold, or recursively reused local operator. It can directly couple
every pair of leaf coordinates to every parent coordinate and is therefore an
unconstrained probabilistic bridge baseline.

The historical F line remains:

```text
corpus context field
  -> node-local observation axes and thresholds (A11/A12)
  -> recursive TreeHeap paths and probability-residual states
  -> shared local composition F_theta consumed by READ (F21)
```

Consequently, P12 can test whether a frozen embedding can enter an arbitrary
trainable probability bridge. It cannot test whether the discovered TreeHeap F
operator composes token states, whether F paths preserve useful conditional
information, or whether READ can consume F-produced parent states. The P12
evidence is retained as a control and must not be cited as an F-function result.

## Question

Can a frozen corpus-context TreeHeap token coordinate serve as the leaf prior of a
probabilistic FOLD, so that the resulting parent distribution predicts a third token
and remains causally dependent on both input tokens?

This is the first mechanical bridge from the earlier embedding installer to the
post-P11 generative sufficiency contract. It is not a translation, free-generation,
semantic, or private-protocol claim.

## Model

The frozen installer supplies one simplex coordinate per token:

```text
e_x in Delta^(K-1)
```

For ordered inputs `(a,b)`, the trainable dense transition baseline is:

```text
T(k|i,j) = softmax_k(A[k,i,j])
q_parent(k) = sum_ij T(k|i,j) e_a(i) e_b(j)
```

The initial latent-to-token emission is derived from the embedding and train-only
token prior by Bayes' rule, then receives a trainable residual:

```text
rho(k) = sum_x p(x) e_x(k)
E0(k,x) = p(x) e_x(k) / rho(k)
E(k,x) = softmax_x(log(E0(k,x)) + DeltaE(k,x))
p(c|a,b) = sum_k q_parent(k) E(k,c)
```

Only `A` and `DeltaE` train. The embedding, vocabulary, TreeHeap installer, and
corpus split remain frozen.

## Arms

1. `context_embedding`: train-only corpus-context TreeHeap coordinates;
2. `permuted_embedding`: the same coordinate rows assigned to different tokens by a
   fixed permutation;
3. `uniform_embedding`: every token receives the same `1/K` coordinate.

All arms use identical events, batches, optimizer, parameter budget, steps, and
initial random seed.

## Material

- released `NioText-ZH-Integrity-2985K-v1` only;
- a new line-index region beginning at 450,000;
- train/dev/test identities separated by a shifted modulo split;
- 256-token train-only vocabulary;
- 16 TreeHeap leaves;
- exact unseen trigrams identified from train-only counts.

## Controls

For the selected context-embedding checkpoint:

- shuffle the first input token across test events;
- replace every parent distribution by uniform mass;
- report parent entropy and between-event parent variation.

## Gates

- P0: finite gradients/probabilities, normalized FOLD and at least 1,000 unseen test
  events;
- P1: context arm selects a checkpoint after step 0 and improves development unseen
  NLL by at least `0.01`;
- P2: context arm beats permuted embedding by at least `0.005` unseen-test NLL;
- P3: shuffling the first input worsens NLL by at least `0.005`;
- P4: replacing the parent by uniform mass worsens NLL by at least `0.005`;
- P5: mean parent coordinate standard deviation across events is at least `1e-4`.

Passing supports only a usable embedding-to-FOLD handoff under this trigram budget.
Failure separates coordinate quality, FOLD trainability, and parent causality; it
must not be repaired by inspecting the sealed test region or changing gates post hoc.

## Smoke result

Task `637` completed on the registered material with 36,421 train events and 2,240
unseen exact test trigrams. The context-embedding arm trained stably and selected
step 300. Development unseen NLL improved from `5.444904` to `5.260324`, so P1
passed. Test unseen NLL was:

| Arm | Unseen NLL |
|---|---:|
| context embedding | `5.213651` |
| permuted embedding | `5.219312` |
| uniform embedding | `5.216652` |

The context coordinate beat the matched permutation by `0.005661`, just passing P2.
Its parent distributions were normalized and nonconstant, with mean coordinate
standard deviation `0.005773`; P0 and P5 passed.

The decisive causal gates failed. Shuffling the first input worsened unseen NLL by
only `0.001990`, below the registered `0.005` requirement. Replacing every parent by
uniform mass worsened it by only `0.003931`, also below `0.005`. Top-1 predictions
were unchanged across these controls. P3 and P4 therefore failed and the complete
Claim is `not_supported`.

The smoke supports a narrow mechanical result: the earlier probability embedding can
enter an unconstrained probability bridge, receive finite gradients, and provide a
small advantage over a matched token-coordinate permutation. It does not test the
registered F function and does not support a useful target-sufficient parent. The
learned emission/background distribution still carries most of the predictive result,
while the parent contributes too little conditional signal. Scaling this exact
configuration is not authorized.
