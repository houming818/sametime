# Root-Unfold Bayesian Sequence Filter

## Claim

`S1-ROOT-UNFOLD-BAYES-C01`

A root-unfold token coordinate can be used as a Bayesian observation field:
the posterior state after token `x_t` becomes the prior for `x_(t+1)`. A
learned leaf transition matrix must make this recurrence order-sensitive;
plain repeated multiplication is an order-invariant bag of evidence.

## Operator

Let the supported root-unfold coordinate be

```text
q_x(l) = P(leaf=l | token=x).
```

From train-only token frequencies `p(x)`, define the background leaf prior

```text
rho(l) = sum_x p(x) q_x(l).
```

The token likelihood ratio and emission table are

```text
L_x(l) = q_x(l) / rho(l)
E(l,x) = q_x(l) p(x) / rho(l).
```

The adjacent-token leaf transition is estimated from train-only sequences:

```text
T(a,b) proportional to sum_(x,y adjacent) q_x(a) q_y(b).
```

Filtering proceeds as

```text
posterior_t = normalize(prior_t * L_(x_t))
prior_(t+1) = posterior_t T
P(x_(t+1) | x_(1:t)) = prior_(t+1) E.
```

All products are evaluated with positive smoothing. No held-out sequence may
enter `q`, `rho`, `T`, or `E`.

## Smoke Contract

- host: `io.grepcode.cn`, RTX 3090, existing 270 W cap retained;
- WMT massive English side, first 20,000 valid lines;
- line-index split: every tenth line held out;
- 64 readable target pieces, 128 context pieces, 8 leaves;
- maximum 32 source pieces per line; after vocabulary filtering require at
  least three pieces;
- root-unfold coordinate trained for 80 steps with seed `19601`;
- fixed smoothing and no fitting on held-out next-token targets.

Evaluate the same held-out transitions under:

1. global unigram;
2. last-token root-unfold state;
3. normalized additive accumulation;
4. static Bayesian product without inter-token transition;
5. Bayesian filter with `T`;
6. Bayesian filter after a fixed-seed shuffle of token coordinates.

Report next-token NLL, top-1 accuracy, posterior entropy and peak mass. Reverse
held-out prefixes and report Jensen-Shannon divergence between original and
reversed final states.

## Gates

The mechanism is supported in smoke only if all are true:

- all states and predictions are finite and normalized within `1e-6`;
- static Bayesian product reverse-order JS is below `1e-8`;
- transitioned Bayesian-filter reverse-order JS is above `1e-4`;
- transitioned filter NLL is at least `0.01` below unigram NLL;
- transitioned filter NLL is below both additive and static-Bayes NLL;
- shuffled-coordinate filter NLL is at least `0.005` worse than the matched
  transitioned filter.

Failure does not reject Bayes' theorem. It rejects this identification of the
current root-unfold coordinate and train-only leaf transition as a useful
causal sequence state. Passing does not prove generation, translation,
polysemy, or a world model.

## Result

Io tasks `506` and `507` completed the registered smoke. Numerical and
order-invariance controls passed, but every quality and causal-order gate
failed.

| Arm | Next-token NLL | Reverse-prefix JS |
|---|---:|---:|
| unigram | `3.448774` | n/a |
| additive | `3.448722` | `6.81e-18` |
| static Bayes | `3.448619` | `1.16e-17` |
| transitioned filter | `3.448724` | `2.63e-7` |
| shuffled filter | `3.448758` | n/a |

The token route field remained nontrivial, with Dobrushin total variation
`0.430068`, and the emission rows retained `0.157704`. The estimated transition
matrix contracted almost completely: its Dobrushin coefficient was only
`0.007850`. Consequently each transition nearly reset the posterior to the
same background state; filter entropy was `0.998973` and top-1 accuracy was
identical to unigram.

`S1-ROOT-UNFOLD-BAYES-C01` is rejected for this transition estimator. The
experiment supports the narrower mathematical point that static posterior
multiplication is a commutative bag of evidence. A sequence model requires a
directional conditional transition not supplied by soft outer products of the
current context coordinate. Do not scale this estimator.
