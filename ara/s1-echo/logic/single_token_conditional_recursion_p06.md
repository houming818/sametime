# P06: Single-token fall conditional recursion audit

Date: 2026-09-28

Claim: `S1-SINGLE-TOKEN-CONDITIONAL-RECURSION-P06-C01`

Status: `completed / 2-to-3 conditional signal supported / unseen-combination generalization rejected`

## Correction of the experimental object

P03--P05 constructed a joint pair state and therefore did not test the intended
single-token falling process. P06 does not create a pair token or pair embedding.
Every observed token is represented by one probability array, initially a one-hot
point on the selected vocabulary simplex, and enters the stream alone.

For a stream `a,b,c`, the background receives three sequential events. A one-step
eligibility trace allows the arrival of `b` to update the second-order field and a
two-step trace allows the later arrival of `c` to update the third-order field:

```text
a falls
b falls: C2[a,b] += 1
c falls: C2[b,c] += 1; C3[a,b,c] += 1
```

The tensors are audit instruments for the minimum observable probability law. They are
not yet claimed as the final TreeHeap storage implementation.

## Question

Does the two-token history `(a,b)` contain held-out predictive information about `c`
that is absent from the last token `b` alone?

The primary comparison is:

```text
NLL P(c | a,b) < NLL P(c | b)
```

If this fails on real data under a sound backoff contract, there is no measured signal
for a TreeHeap recursion mechanism to preserve. If it passes, the next experiment may
replace the explicit count tensor with a multiresolution TreeHeap field.

## Data and split

- Nio Chinese integrity corpus;
- deterministic document split by source line index: modulo 20 values 0=test,
  1=development, and all others=train;
- vocabulary selected from training documents only;
- out-of-vocabulary tokens break the eligibility trace and are never bridged;
- train, development, and test identities and hashes are recorded.

## Probability contract

The unigram uses additive smoothing. Bigram and trigram estimates use count-dependent
backoff:

```text
P2(c|b)   = lambda_b  P_MLE(c|b)   + (1-lambda_b)  P1(c)
P3(c|a,b) = lambda_ab P_MLE(c|a,b) + (1-lambda_ab) P2(c|b)

lambda_x = count(x) / (count(x) + tau)
```

`tau2` and `tau3` are selected independently on development NLL from a preregistered
grid. Test data never selects a parameter.

The first smoke selected `tau3=100`, the upper edge of its initial grid. Before the
formal run, the grid is therefore expanded once to `0.1,0.3,1,3,10,30,100,300,1000`.
This calibration change is recorded before formal evidence and will not be adjusted
from formal test results.

## Controls

1. Unigram and bigram baselines use exactly the same test events as trigram.
2. `a` is deterministically shuffled across test events while `(b,c)` remains fixed.
   This preserves the evaluated bigram events and the marginal distribution of `a`
   while destroying its specific three-token alignment.
3. Seen/unseen two-token histories are reported separately.
4. Paired bootstrap intervals are computed for per-event bigram-minus-trigram log loss.

## Predict

- P0: finite probabilities, exact train/dev/test separation, at least 1,000 test
  trigram events, and no OOV bridging.
- P1: bigram test NLL improves over unigram by at least `0.01` nat/token.
- P2: trigram test NLL improves over bigram by at least `0.01` nat/token.
- P3: aligned trigram NLL beats shuffled-`a` trigram NLL by at least `0.005` nat/token.
- P4: the 95% paired bootstrap interval for bigram-minus-trigram NLL gain is entirely
  above zero.
- P5: trigram top-1 accuracy is not lower than bigram top-1 accuracy.

P2--P4 jointly support the existence of a real 2-to-3 conditional relation. This does
not yet prove TreeHeap storage, compression, generation, or a universal recursive F.

## Formal result

Task `624` processed 3,000 training documents, 300 development documents, and 300 test
documents from disjoint deterministic source-line partitions. The resulting stream
contained 163,025 training trigram events and 15,980 test events over a 512-token
vocabulary. Development selection chose `tau2=100` and `tau3=100`; neither selected
value was at the expanded grid boundary.

| model | test NLL | perplexity / relative result |
|---|---:|---:|
| `P(c)` | 5.46519 | 236.2 |
| `P(c|b)` | 4.24809 | 69.97 |
| `P(c|a,b)` | 4.12733 | 62.01 |
| shuffled-`a` `P(c|a',b)` | 4.28367 | 72.51 |

The unigram-to-bigram gain was `1.21710` nat/token. The registered 2-to-3 gain was
`0.12076` nat/token, with paired-bootstrap 95% interval `0.11228..0.12936`. Shuffling
the first token while preserving evaluated `(b,c)` events worsened trigram NLL by
`0.15635`. Bigram/trigram top-1 accuracy was `17.741%/20.144%`. All registered gates
passed.

The result is not yet compositional generalization. On exact trigrams present in the
training stream, the 2-to-3 gain was `+0.43985` nat/token; on unseen exact trigrams it
was `-0.20026`. The explicit count tensor therefore establishes that the sequential
stream contains writeable third-order information, while also showing that raw count
storage overfits exact combinations and must be replaced by a shared multiresolution
representation before it can serve as TreeHeap recursion.

Evidence:

```text
ara/s1-echo/evidence/s1_single_token_conditional_recursion_p06/formal_seed20260928/
```
