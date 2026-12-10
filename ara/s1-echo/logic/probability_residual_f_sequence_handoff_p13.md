# P13: Probability-Residual F Sequence Handoff Smoke

Date: 2026-09-28

Claim: `S1-F-SEQUENCE-HANDOFF-P13-C01`

Status: supported at smoke level (io task `638`)

## Correction being tested

P12 used an unconstrained dense transition tensor and therefore did not test the
F function registered by A11/A12/F21. P13 removes that tensor. It consumes the
frozen A13 probability-residual TreeHeap checkpoint directly.

For token `x`, its frozen TreeHeap state is reconstructed from the root and the
residuals along its registered path:

```text
q_x = q_root + sum(node_residual[path(x)])
```

This must equal the probability prototype stored at the assigned leaf. For two
equal-mass token states, the historical probability-conserving FOLD is:

```text
F(q_a, q_b) = (q_a + q_b) / 2
```

No trainable composition tensor, emission residual, READ network, or Decoder is
present. A fixed projection selects the context coordinates corresponding to the
512 target tokens and renormalizes them into a target-token probability field.

## Data contract

- checkpoint: frozen A13 200K-line depth-5 artifact;
- corpus and SentencePiece model must match the hashes recorded by A13;
- evaluation: WMT lines from the checkpoint's sealed line-modulo split;
- events: consecutive triples whose three pieces all belong to the frozen target
  vocabulary;
- the non-sealed lines are used only to estimate the matched unigram reference and
  identify exact trigrams unseen in those lines.

## Arms and interventions

1. `f_leaf`: reconstruct each token's A13 leaf probability through its path, then
   apply the registered equal-mass probability FOLD;
2. `exact_profile`: average the two frozen token context rows before TreeHeap
   quantization; this is a reference, not a pass/fail competitor;
3. `permuted_f_leaf`: assign the same frozen leaf states to different tokens by one
   fixed permutation;
4. `unigram`: train-line target-token frequency reference;
5. `shuffle_first`: shuffle only the first input token while retaining the selected
   `f_leaf` computation;
6. `reverse_pair`: swap the two inputs to audit the expected symmetry of the current
   FOLD.

## Gates

Mechanical:

```text
finite probabilities and NLL
at least 1,000 sealed events and 500 unseen exact trigrams
path-residual reconstruction max abs <= 1e-6
FOLD normalization max abs <= 1e-6
reverse-pair probability max abs <= 1e-7
```

Empirical smoke:

```text
f_leaf unseen NLL <= permuted_f_leaf unseen NLL - 0.005
f_leaf unseen NLL <= unigram unseen NLL - 0.005
shuffle_first unseen NLL >= f_leaf unseen NLL + 0.005
```

All gates must pass for the narrow handoff Claim. Failure is evidence about the
existing probability-residual F as a direct sequence-condition operator. It must not
be attributed to a learned READ or Decoder because neither exists here.

## Boundary

The current FOLD is commutative, so P13 cannot establish word order, private
protocol, generation, or translation. Passing would show only that the authentic
frozen F state carries usable pair-conditioned next-token information without a
dense bypass. A later ordered F extension would still be required.

## Smoke result

Task `638` evaluated 30,000 sealed events, including 6,851 exact trigrams absent
from the non-sealed training lines. All preregistered gates passed.

On unseen exact trigrams:

| Arm | NLL | Top-1 |
|---|---:|---:|
| authentic `f_leaf` | `5.651528` | `0.038243` |
| exact token profile reference | `5.515420` | `0.046271` |
| permuted F leaf | `6.026344` | `0.038826` |
| unigram | `5.772170` | `0.039264` |
| shuffled first input | `5.718977` | `0.039410` |

The authentic F beats the permuted F by `0.374816` NLL and the unigram by
`0.120642`. Shuffling only the first input damages NLL by `0.067448`, so both
input tokens contribute to the probability field. Path-residual closure is
`1.39e-17`, FOLD normalization error is `4.44e-16`, and reversing the two inputs
changes no probability (`max abs = 0`).

The narrow Claim is supported: the authentic frozen probability-residual F can
compose two token states into a useful next-token condition without a learned
dense bridge. Two limitations are equally explicit. Tree quantization loses
`0.136108` NLL relative to the exact token profiles, and the current F is exactly
commutative. It supplies a conditional set state, not an ordered sentence state.
