# P05: Autoregressive pair generation after pair-background growth

Date: 2026-09-27

Claim: `S1-PAIR-AUTOREGRESSIVE-P05-C01`

Status: `completed / sequential read supported / background-growth benefit not supported`

## Correction inherited from P04

P04 selected one class from a finite ordered-pair codebook. It measured pair-codebook
readability, not generation of two tokens by a vocabulary decoder. P05 preserves that
record but changes the measured operation.

P05 uses one shared vocabulary softmax repeatedly:

```text
BOS -> token_a -> token_b -> EOS
```

The generated token is fed back as the next decoder input. There is no pair class,
pair lookup table, or second simultaneous output head.

## Question

Does updating a TreeHeap background with 20,000 ordered-token-pair falls improve
continuous decoding of held-out ordered pairs relative to the seed background?

The mechanistic hypothesis is conditional:

```text
P(token_b | token_a, h_final) > P(token_b | token_a, h_seed)
```

where `h_seed` and `h_final` are measurements of the same pair state before and after
background growth.

## Locked comparison

- same Nio Chinese corpus release and train/eval split;
- same 512-token vocabulary;
- same pair-state construction and 20,000 background updates as P03;
- seed and final decoders have identical initialization, optimizer, batch stream,
  number of updates, and output vocabulary;
- only the measured TreeHeap background differs;
- generation never reads the target and stops only on EOS or a common cap;
- seed is fixed unless a later registered replication explicitly changes it.

## Decoder

The decoder receives a frozen pair measurement `h`. At every step it combines `h`,
the previous token embedding, and its recurrent state. A single shared linear output
maps the recurrent state to logits over the 512 ordinary tokens plus EOS.

Training uses teacher forcing over `[token_a, token_b, EOS]`. Evaluation is free greedy
generation from BOS. The decoder is trained only to test whether the frozen background
exposes the ordered pair; this is not end-to-end language-model training.

## Primary measurements

1. `prefix_pair_exact`: the first two generated tokens equal `(token_a, token_b)`.
2. `second_given_first_accuracy`: the second token is correct among rows whose first
   generated token is correct.
3. `ordered_pair_anywhere`: the gold adjacent pair occurs anywhere before EOS.
4. The paired deltas of these metrics from seed background to final background.

The first two metrics are primary. `ordered_pair_anywhere` is secondary because a long
or repetitive generation can hit a pair accidentally.

## D05 generation diagnostics

Following `S3-RECURSIVE-DEPTH-FREE-LENGTH-D05`, record:

- EOS hit rate and generation-cap rate;
- mean, median, minimum and maximum generated length;
- adjacent repetition rate, maximum-token share and non-empty rate.

These diagnose failed stopping and loops. They are not substitutes for pair accuracy.

## Controls and partitions

- final-background route-only read;
- decoder trained with shuffled pair states;
- post-training zero-state and shuffled-state interventions;
- most-frequent left/right token baseline;
- seen exact pairs and unseen exact combinations reported separately.

An unseen pair remains evaluable because outputs are individual vocabulary tokens, not
registered pair classes.

## Predict

- P0: finite evidence, at least 100 held-out pairs, identical paired training contract,
  and valid EOS/cap accounting.
- P1: final `prefix_pair_exact` is greater than seed-background performance.
- P2: final `second_given_first_accuracy` is greater than seed-background performance.
- P3: final background beats route-only, shuffled-training, zero-state, shuffled-state,
  and most-frequent controls on `prefix_pair_exact`.
- P4: final EOS hit rate is at least 0.90 and cap rate is at most 0.10.
- P5: final background has positive input causality: zeroing or shuffling the measured
  state reduces `prefix_pair_exact` by at least 0.05.

P1 and P2 jointly support the narrow pair-background improvement claim. Failure is a
valid result and does not reject TreeHeap, embedding, or sequence generation generally.

## Boundaries

This experiment does not establish translation, syntax, long-text generation, or an
end-to-end private protocol. The pair state is constructed from corpus statistics and
the read decoder is supervised. The experiment only asks whether pair-background growth
makes a frozen measurement more useful to a genuine sequential vocabulary decoder.

## Formal result

The registered 20K run completed on `io` as task `622` with 20,000 training pair
occurrences and 10,000 held-out pair occurrences. Of the held-out rows, 3,927 were exact
pair combinations absent from the build split.

| measurement | seed background | final background | delta |
|---|---:|---:|---:|
| first-token accuracy | 55.120% | 55.260% | +0.140 pp |
| second-token accuracy | 54.640% | 54.530% | -0.110 pp |
| second given first correct | 96.099% | 95.965% | -0.135 pp |
| prefix pair exact | 52.970% | 53.030% | +0.060 pp |
| unseen prefix pair exact | 31.856% | 32.340% | +0.484 pp |

The final-background decoder reached 100% EOS, zero cap hits, median length 2, and
2.71% adjacent repetition. Its prefix-pair exact score exceeded route-only (17.57%),
shuffled-training (0.43%), zero-state (0%), shuffled-state (0.12%), and the positional
frequency baseline (0.44%). The measured state is therefore strongly causal for the
sequential readout.

P0, P1, P3, P4, and P5 passed. P2 failed. Under the preregistered rule the narrow
background-growth improvement Claim is **not supported**: the +0.06 pp exact-pair change
is negligible and the conditional second-token metric moved in the wrong direction.

The useful positive result is narrower and different: one shared autoregressive token
softmax can read ordered pairs from the complete pair state, including unseen exact pair
combinations. The main remaining error is selecting the first token/order; once the
first token is correct, the second token is correct about 96% of the time. This does not
show that the 20K online background update caused that ability.

Evidence:

```text
ara/s1-echo/evidence/s1_autoregressive_pair_background_p05/formal_20k_seed20260927/
```
