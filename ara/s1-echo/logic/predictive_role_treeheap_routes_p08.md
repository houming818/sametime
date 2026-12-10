# P08: Predictive-role TreeHeap routes

Date: 2026-09-28

Claim: `S1-PREDICTIVE-ROLE-ROUTES-P08-C01`

Status: `not_supported` (formal task `629`)

## Motivation

P07 found that shared route compression improves NLL on exact trigrams absent from
training, but a matched random route was almost equally good. Its TreeHeap was built
from ordinary neighboring-token profiles, while the measured task was prediction of
the third token from the first two. P08 tests whether aligning the installation field
with that predictive role creates non-random geometry.

## Sealed material

P08 starts reading the Nio corpus at source line 100,000 and uses a shifted modulo-20
split. No P07 test event is reused. Vocabulary selection, profiles, TreeHeap state,
and relation fields use the P08 training split only. Development selects depth and
backoff; test is read once.

## Two installations

For every training trigram `(a,b,c)`, construct two next-token distributions per
token:

```text
role_A[t,c] = count(t, *, c)
role_B[t,c] = count(*, t, c)
profile(t) = 0.5 P(c | role_A=t) concat 0.5 P(c | role_B=t)
```

The predictive-role TreeHeap installs tokens from this profile. The matched context
TreeHeap uses the ordinary symmetric neighborhood profile from P07. Both then write
the same relation field:

```text
q_ab = route(a) outer route(b)
W += q_ab outer one_hot(c)
```

There is still no pair token, Decoder, or test-trained parameter.

## Controls and gates

- bigram ruler;
- context-profile TreeHeap selected on development unseen trigrams;
- predictive-role TreeHeap selected the same way;
- matched random assignment at the predictive arm's selected depth.

On test exact trigrams absent from training:

- P0: finite outputs, at least 1,000 events, and sealed split receipts;
- P1: predictive route beats bigram by at least `0.01` nat;
- P2: predictive route beats matched random by at least `0.01` nat;
- P3: predictive route beats context route by at least `0.01` nat;
- P4: overall NLL is no more than `0.05` worse than bigram;
- P5: unseen top-1 is not lower than bigram.

Passing supports a task-aligned installation field for this narrow 2-to-3 prediction
problem. It does not establish syntax, generation, a universal F, or TreeHeap READ.

## Formal result

Task `629` used a new corpus region beginning at source line 100,000. It evaluated
16,557 test events, including 8,172 exact trigrams absent from P08 training.
Development selected predictive `role_d5` with `tau=3000`, and context `context_d4`
with `tau=10000`.

The predictive-role route achieved unseen NLL `5.163597`, versus:

- bigram `5.232554` (gain `0.068957`, P1 pass);
- matched random route `5.175116` (gain `0.011519`, P2 pass);
- ordinary context route `5.170472` (gain `0.006875`, P3 fail).

Overall NLL was `4.261395` versus bigram `4.246135`, so P4 passed. Unseen top-1
was `0.074033` versus bigram `0.075012`, so P5 failed. P0 passed.

The full Claim is therefore not supported. The narrower result is important: unlike
P07, a training-only predictive-role installation beat a matched random assignment by
the registered margin on a new sealed region. This is evidence that route geometry,
not only generic smoothing, can carry a small part of the 2-to-3 relation. It is not
yet demonstrably better than the ordinary context geometry by the registered margin,
and its probability ranking improvement does not yet improve argmax accuracy.

The fixed vocabulary used here remains an experimental control. The separate,
unverified growth hypothesis is recorded in
`dynamic_vocabulary_background_field_hypothesis.md`.
