# A01: C08 token-kernel probability audit

Date: 2026-08-11

Status: completed retrospective observation; no new reasoning claim.

## Question

C08 showed that K7 causally used addressed descendants but slightly lost to
K1 on single-token NLL. A01 asks whether the loss is accompanied by a visible
change in the output probability bucket: a stable prefix followed by a wider
set of later candidates.

No parameter was trained. The audit reloaded all nine C08 adapters and used
the same frozen 256-row bilingual validation set per seed.

## Measurements

Teacher-forced tokens were divided into eight relative-position bins. For K1,
K3, and K7 the audit measured output entropy, gold-token NLL and probability.
It also measured K1/K7 Jensen-Shannon divergence and top-1 agreement. A small
set of deterministic free generations and objectively selected high-entropy
examples was retained for human inspection.

## Aggregate result

Across both directions and all three seeds:

| metric | result |
|---|---:|
| K1 entropy | 3.749814 |
| K3 entropy | 3.754453 |
| K7 entropy | 3.758982 |
| K7 minus K1 entropy | +0.009168 |
| K7 minus K1 token NLL | +0.001567 |
| K1/K7 JS | 0.002806 |
| K1/K7 top-1 agreement | 0.931654 |

The effect was stronger for English-to-Chinese (`+0.015410` entropy) than for
Chinese-to-English (`+0.003850`). K7 therefore produced a slightly broader
token distribution on average, while remaining close to K1.

## Position result

The first quarter versus final quarter was:

| metric | first quarter | final quarter |
|---|---:|---:|
| K7 minus K1 entropy | +0.015773 | +0.005773 |
| K1/K7 JS | 0.002565 | 0.002910 |
| K1/K7 top-1 agreement | 0.940397 | 0.929405 |

Two parts of the proposed pattern appeared: K1 and K7 agreed more often near
the prefix, and their distributions diverged slightly more near the suffix.
But entropy broadening was larger at the prefix, not the suffix. The registered
descriptive conjunction therefore evaluated false. This is not monotonic
Bayesian expansion along the sentence.

## Visible examples

Some high-entropy cases showed coherent redistribution. For a gold Chinese
piece `密钥`, K1 assigned `0.5846` and K7 assigned `0.4443`; K7 redistributed
mass to `钥匙`, `组合`, `免费`, and `代码`. For `Dublin`, K1 assigned `0.7815`
and K7 `0.6061`, while K7 increased alternatives including `St`, `Saint`,
`Map`, `West`, and `City`.

Other cases mainly spread mass over spelling fragments, punctuation, or weakly
related tokens. The selected examples are maxima of entropy/JS change and are
not prevalence estimates.

In eight deterministic free generations, five shared a non-empty K1/K3/K7
prefix and three diverged at the first piece. Mean common-prefix length was
6.125 pieces. K7 free-generation entropy exceeded K1 in five of eight cases.

## Conclusion

The narrow observation is supported: larger addressed read kernels can soften
the dominant token and redistribute probability over alternatives. The
stronger interpretation is not supported: the effect is neither consistently
semantic nor progressively stronger toward the suffix, so it is not evidence
of Bayesian reasoning by itself.

The next controlled proof should use a known valid candidate set hidden from
training and measure total valid-set mass, invalid-set rejection, and collapse
under added context. Single-token entropy alone cannot distinguish useful
probability containers from ordinary uncertainty.
