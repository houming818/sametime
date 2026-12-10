# P09: Block parameter Monte Carlo search and isolated training

Date: 2026-09-28

Claim: `S1-BLOCK-PARAMETER-SEARCH-P09-C01`

Status: `diagnostic complete; no useful isolated group` (formal task `631`)

## Question

After P08 introduced a predictive-role embedding, which trainable parameter group can
actually improve third-token prediction: the background field, FOLD, READ, or the
combination of FOLD and READ?

## Fixed chain

```text
token IDs
-> fixed predictive-role embedding
-> fixed TreeHeap parameter tree
-> route distributions r(a), r(b)
-> FOLD
-> background field
-> READ
-> P(c | a,b)
```

P09 uses a new sealed corpus region beginning at source line 200,000. It rebuilds the
embedding and TreeHeap parameter tree from the new training split. The formal test
split is not used for parameter selection.

## Parameter groups

- `B-only`: train only the background field.
- `F-only`: train only FOLD parameters initialized as an identity transformation of
  both route distributions.
- `R-only`: train only READ parameters initialized as an identity vocabulary map.
- `F+R`: train FOLD and READ together while freezing the background field.

All arms start from the same count-initialized background field, fixed routes, bigram
backoff, batches, optimizer budget, and seed. The number of trainable parameters is
reported rather than assumed equal.

## Monte Carlo parameter intervention

Before gradient training, each arm receives independent normalized Gaussian parameter
perturbations at registered absolute RMS radii. Development NLL changes measure whether
the local parameter region contains readily reachable improving directions. These
interventions do not select or modify the formal test set.

## Gradient training

Each arm is trained for the same number of steps. Development unseen-trigram NLL
selects its checkpoint. Each selected checkpoint is then evaluated once on test.

Primary diagnostic quantities are:

- change in unseen exact-trigram NLL relative to the fixed baseline;
- overall NLL and top-1;
- finite gradients and parameters;
- FOLD route entropy and READ/background parameter displacement;
- whether isolated training improves development but fails to transfer to test.

## Registered interpretation

- A test unseen-NLL gain of at least `0.01` supports that parameter group as a useful
  optimization location.
- A joint `F+R` gain when `F-only` and `R-only` fail supports a parameter-interaction
  bottleneck.
- Training improvement without test improvement is evidence of overfitting, not a
  repaired mechanism.
- Failure of every arm does not reject the embedding; it rejects these parameter forms
  and this optimization budget.

This experiment does not train the TreeHeap parameter tree and does not establish
generation, translation, or a universal F.

## Formal result

Task `631` used 15,775 test events, including 7,713 exact trigrams absent from P09
training. The fixed baseline unseen NLL was `5.179493`.

Monte Carlo parameter intervention found local development-set improvements in every
parameter group. The best unseen-NLL deltas were:

- `B-only`: `-0.000030`;
- `F-only`: `-0.000022`;
- `R-only`: `-0.007240`;
- `F+R`: `-0.019377`.

This establishes that the sampled parameter region contains improving development
directions, especially for READ and joint FOLD+READ. Ordinary gradient training did
not recover them on the sealed test:

- `B-only` selected step 300 and changed unseen NLL to `5.179860` (`-0.000367`
  gain, i.e. slightly worse), while improving seen and overall NLL;
- `F-only`, `R-only`, and `F+R` all selected step 0 for unseen development NLL;
- no arm reached the registered `0.01` test gain.

For `F-only`, development overall NLL improved monotonically from `4.214096` to
`4.202603`, while unseen NLL worsened from `5.132313` to `5.141895`. This is direct
evidence that the ordinary all-event training objective favors already represented
combinations over the registered unseen-combination objective. READ's full vocabulary
map was additionally unstable at the registered learning rate, so P09 does not isolate
loss weighting from READ parameterization or optimizer scale.

The diagnostic is complete, but `S1-BLOCK-PARAMETER-SEARCH-P09-C01` does not identify
a useful isolated training arm. The next experiment must preregister a training
objective aligned with held-out combinations and a controlled READ parameterization;
it must not tune on P09 test results.
