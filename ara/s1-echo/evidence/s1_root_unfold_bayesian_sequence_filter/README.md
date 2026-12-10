# Root-Unfold Bayesian Sequence Filter Smoke

Io tasks `506` and `507` ran the preregistered 20K-line, 64-token, 8-leaf
smoke with seed `19601`. Task `507` is the authoritative replay with matrix
contrast audits. Both runs produced the same quality metrics.

## Result

| Arm | Next-token NLL | Top-1 | State entropy | Mean peak |
|---|---:|---:|---:|---:|
| unigram | `3.448774` | `0.156648` | `0.999046` | `0.133119` |
| last token | `3.448724` | `0.156648` | `0.989747` | `0.161480` |
| additive | `3.448722` | `0.156648` | `0.993516` | `0.153254` |
| static Bayes | `3.448619` | `0.156648` | `0.936879` | `0.225693` |
| transitioned filter | `3.448724` | `0.156648` | `0.998973` | `0.133236` |
| shuffled filter | `3.448758` | `0.156648` | `0.999049` | `0.136558` |

Static Bayes was order invariant as predicted: reverse-prefix JS was
`1.16e-17`. Adding the train-only soft leaf transition did not create useful
order sensitivity: filter reverse-prefix JS was only `2.63e-7`, below the
registered `1e-4` gate.

The failure location is visible in the matrix contrasts:

- token route probability Dobrushin total variation: `0.430068`;
- emission Dobrushin total variation: `0.157704`;
- transition Dobrushin total variation: only `0.007850`;
- likelihood-ratio standard deviation: `0.329820`.

Thus token observations and emissions are not identical, but the soft
outer-product transition has nearly identical rows and erases prior state.
The transitioned filter did not beat unigram, additive, or static Bayes, and
shuffling changed NLL by only `0.000034`, far below the `0.005` gate.

## Decision

`S1-ROOT-UNFOLD-BAYES-C01` is rejected for the tested identification of
sequence transition. Bayes normalization is numerically valid, and posterior
to next-prior recursion is implemented, but a transition estimated by soft
outer products of the current token-context leaf coordinates is almost
rank-one and does not carry word order.

Do not scale this exact estimator. A successor must obtain a conditional,
directional transition from ordered context or add explicit position/action
state; repeating the corpus or increasing vocabulary alone does not address
the measured contraction.

Evidence:

- `smoke_20k_v64_l8_seed19601/summary.json`: initial smoke;
- `smoke_r1_20k_v64_l8_seed19601/summary.json`: authoritative matrix audit.

