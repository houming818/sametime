# A20 Conditional-Residual Evidence FOLD

Date: 2026-10-01

Status: formal run complete; registered Claim supported

## Question

A19 established that shared recursive FOLD/READ is mechanically trainable, but
its best `d=16` arm did not beat a no-input global context prior. Can the same
recursive bottleneck carry more target-token information when the global prior
is removed from the encoded field and FOLD explicitly separates common and
contrast evidence?

## Frozen Data

Reuse the byte-identical A14 one-million-line count artifact and the A19 split:

```text
ara/s1-echo/evidence/s1_probability_residual_corpus_scale_a14/
  formal/counts/train_1000000/context_counts.pt
```

- target rows: 512;
- context coordinates: 1,024;
- split seed: `20260924`;
- model seed: `20261001`;
- formal dimensions: `4/8/16`;
- `2D` is smoke-only and cannot decide the formal Claim.

## Conditional Residual

For target token `t` and context coordinate `c`, the encoded field is

```text
r_t(c) = log p(c|t) - log p_global(c)
```

plus a signed square-root probability difference. The output distribution is

```text
logit_t(c) = log p_global(c) + residual_decoder(root_t)[c]
```

The output residual head starts at zero. Step zero is therefore exactly the
global-prior baseline. The fixed prior contains no target-token input and is
not evidence that FOLD carried conditional information.

## Arms

1. `residual_a19`: conditional-residual input and global-prior output, while
   retaining the A19 average/candidate FOLD and LayerNorm;
2. `evidence_fold`: replace FOLD with probability-mass-weighted common/detail
   decomposition and adaptive per-dimension routing;
3. `evidence_multiscale`: the same evidence FOLD plus auxiliary losses at READ
   depths `2/4/6/8`, so credit reaches the root through multiple resolutions.

For evidence FOLD, child masses produce

```text
a_l = mass_l / (mass_l + mass_r)
a_r = mass_r / (mass_l + mass_r)
m   = a_l h_l + a_r h_r
d   = sqrt(a_l a_r) (h_l - h_r)
```

One shared gate chooses between learned transforms of `m` and `d` at every
depth. The scale is derived from child evidence and content; there is no fixed
recursive amplification constant. RMS normalization controls numerical scale
without subtracting the state mean.

## Training Contract

- 200 complete epochs for every formal arm and dimension;
- identical fit/dev/test rows, batch order, optimizer, and update count;
- quality is observational and never terminates a formal arm early;
- only OOM, CUDA failure, NaN/Inf, corrupt evidence, or reload failure may stop
  execution;
- every checkpoint must reload with exact output equality.

## Measurements

1. fit/dev/sealed-test NLL, PPL, and row top-1;
2. difference from the explicit global-prior NLL;
3. READ-depth curve from zero through ten;
4. root-shuffle, zero-root, and branchless-READ controls;
5. root effective rank and off-diagonal cosine;
6. per-level state and probability-mass statistics;
7. finite gradients, full budget, checkpoint hashes, and exact reload.

## Registered Claim

`S1-CONDITIONAL-RESIDUAL-FOLD-A20-C01`: at one or more formal dimensions, the
`evidence_multiscale` arm completes the full budget, remains finite, reloads
exactly, obtains sealed-test NLL below the no-input global prior, has positive
root-shuffle damage, and has a non-flat READ-depth curve.

The other two arms attribute any result; they do not independently satisfy the
primary Claim. No dimension is called optimal from this ladder.

## Boundaries

A pass would show only that the recursive context-field codec carries useful
target-token residual information beyond the corpus prior. It would not prove
exact reversibility, learned context topology, sentence generation,
translation, semantic grounding, or superiority to Transformer/PCA.

## Formal Result

All nine formal arms completed 200 epochs with finite values, full budgets,
and exact checkpoint reloads. The no-input global-prior Test NLL was
`5.555696`.

| arm | dimension | parameters | Test NLL | gain over global prior | root-shuffle damage | root effective rank |
|---|---:|---:|---:|---:|---:|---:|
| `residual_a19` | 4 | 249 | 5.547637 | 0.008059 | 0.022554 | 2.250 |
| `residual_a19` | 8 | 881 | 5.527285 | 0.028411 | 0.082830 | 3.587 |
| `residual_a19` | 16 | 3297 | 5.500450 | 0.055246 | 0.154666 | 5.234 |
| `evidence_fold` | 4 | 249 | 5.541173 | 0.014523 | 0.036372 | 2.211 |
| `evidence_fold` | 8 | 881 | 5.511612 | 0.044084 | 0.140482 | 4.817 |
| `evidence_fold` | 16 | 3297 | **5.467703** | **0.087993** | **0.186255** | **8.327** |
| `evidence_multiscale` | 4 | 249 | 5.542355 | 0.013341 | 0.028007 | 1.419 |
| `evidence_multiscale` | 8 | 881 | 5.512790 | 0.042906 | 0.121891 | 5.148 |
| `evidence_multiscale` | 16 | 3297 | 5.477596 | 0.078100 | 0.179016 | 7.941 |

The registered primary arm, `evidence_multiscale`, beats the global prior at
all formal dimensions, has positive root-shuffle damage, and has non-flat READ
depth curves. `S1-CONDITIONAL-RESIDUAL-FOLD-A20-C01` is therefore supported.

The strongest engineering arm is instead `evidence_fold`, which is better than
the fixed-weight multiscale arm at every registered dimension. The auxiliary
depth loss smooths the READ-depth curve but does not improve the final depth
under the present weight of `0.25`; it is not promoted to the default design.

At `d=16`, evidence FOLD improves NLL by `0.104770` over A19, increases
root-shuffle damage from `0.068362` to `0.186255`, increases root effective
rank from `3.758` to `8.327`, and reduces mean off-diagonal root cosine from
`0.9717` to `0.6829`. This supports a stronger token-conditioned root channel,
not semantic grounding or an optimal codec.

## Evidence

```text
ara/s1-echo/evidence/s1_conditional_residual_evidence_fold_a20/
```
