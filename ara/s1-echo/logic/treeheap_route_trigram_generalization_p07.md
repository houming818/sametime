# P07: TreeHeap route compression for unseen trigram generalization

Date: 2026-09-28

Claim: `S1-TREEHEAP-ROUTE-TRIGRAM-P07-C01`

Status: `not_supported` (formal task `627`)

## Motivation

P06 proved that individually falling tokens contain a real 2-to-3 conditional signal,
but an exact trigram table improved seen combinations and harmed unseen combinations.
P07 asks whether shared TreeHeap coordinates can compress the two-token history so that
similar tokens share third-order evidence.

## Representation

Every vocabulary token receives one context-probability array estimated only from the
training split. A fixed TreeHeap maps that array to a soft route at several depths.
Tokens still enter separately. At time `c`, the two-token eligibility trace is formed
online from the preceding independent routes:

```text
q_ab = route(a) outer route(b)
W += q_ab outer one_hot(c)
```

There is no pair token, pair embedding lookup, exact pair class, or trainable Decoder.
The tensor `W` is indexed by shared TreeHeap regions, not exact token identities.

For a query history `(a,b)`:

```text
raw(c|a,b) = (q_ab @ W[:,c]) / (q_ab @ W.sum(-1))
P(c|a,b) = lambda raw(c|a,b) + (1-lambda) P(c|b)
lambda = effective_mass / (effective_mass + tau)
```

## Arms

- soft TreeHeap routes at depths 2, 3, 4, and 5;
- hard leaf route;
- randomly permuted token-to-route assignment at the selected soft depth (matched
  capacity control);
- exact trigram and ordinary bigram rulers from P06.

`tau` and the best soft depth are selected on development events whose exact trigram
was absent from training. Formal test data never selects an arm or parameter.

## Primary population

The primary population is test events `(a,b,c)` whose exact trigram did not occur in
the training stream. Overall and seen-combination results are secondary diagnostics.

## Predict

- P0: finite normalized probabilities, disjoint splits, at least 1,000 unseen test
  trigrams, and no OOV bridging.
- P1: selected soft TreeHeap unseen NLL improves over bigram by at least `0.01` nat.
- P2: selected soft TreeHeap unseen NLL improves over exact trigram by at least `0.01`.
- P3: selected soft TreeHeap unseen NLL improves over random-route control by at least
  `0.01` under the same tau search.
- P4: selected soft TreeHeap overall NLL is no more than `0.05` worse than bigram.
- P5: selected soft TreeHeap unseen top-1 is not lower than bigram unseen top-1.

Passing supports a narrow shared-compression mechanism for 2-to-3 generalization. It
does not prove generation, an optimal F, semantic syntax, or end-to-end TreeHeap READ.

## Formal result

Task `627` completed on `io.grepcode.cn` with 163,025 training events and
15,980 test events, including 7,966 exact trigrams absent from training. Development
selection chose `soft_d5` with `tau=1000`.

On the unseen-exact population, `soft_d5` improved NLL from the bigram ruler's
`5.218814` to `5.157978`, and from the exact-trigram ruler's `5.419070`. This supports
the narrower observation that shared compression can smooth unseen combinations.
It does not support the registered TreeHeap-geometric claim:

- matched random routes reached unseen NLL `5.158675`, only `0.000697` worse;
- overall NLL was `4.337985`, versus bigram `4.248087` (`+0.089897`);
- unseen top-1 was `0.074944`, versus bigram `0.078961`;
- selected `tau` reached the upper grid boundary, so the route field still preferred
  stronger backoff.

Therefore P1 and P2 passed, while P3, P4, and P5 failed. The present context-based
TreeHeap coordinates are not shown to encode the predictive 2-to-3 relation better
than a random shared partition. A follow-up must align the installation profile with
the conditional prediction role and use a new sealed split; merely increasing depth
or searching this test result is not authorized.
