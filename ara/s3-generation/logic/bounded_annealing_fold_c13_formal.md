# C13 Formal Route Probe: bounded annealing FOLD

Date: 2026-08-16

Claim under test: `S3-BOUNDED-ANNEALING-FOLD-C13`

## Question

Does the zero-origin, reference-normalized and exactly invertible FOLD retain its
smoke-level NLL and structural-causality signal when training is long enough to
produce measurable text, or was the 300-step result transient noise?

## Preregistered design

Two arms are compared:

1. `learned`: the current learned lifting FOLD.
2. `ref_zero`: fixed zero-origin normalized FOLD with learned embeddings,
   Butterfly communication, and Decoder.

The experiment uses seeds `13301`, `13302`, and `13303`. Each run receives the
same 100,000 WMT rows, 2,048 fixed validation rows, 2,048 fixed test rows,
8,000 optimizer steps, batch size 16, and the same schedule within a seed.
Initialization and stream hashes must match between arms for every seed.

The allocated model size remains identical. This does not imply equal effective
capacity: the fixed arm leaves the old learned lifting predictor/update
parameters inactive. Results must be interpreted with that limitation.

## Measurements

Primary:

- test NLL and per-seed paired difference;
- source-shuffle NLL delta;
- depth-0 child-pair break NLL delta;
- standard sacreBLEU and chrF, separately for `en2zh` and `zh2en`;
- human-readable fixed examples.

Safety and mechanism:

- closure MSE and maximum error;
- root RMS;
- encoder, communication, and decoder gradient norms;
- runtime Butterfly-to-identity delta;
- adjacent repetition and non-empty generation rate;
- wall time and best validation step.

The home-grown 16-sentence token BLEU from the smoke is retired as claim
evidence.

## Predict

If bounded annealing is genuinely useful, `ref_zero` should preserve numerical
closure, remain source- and pair-sensitive, and improve mean test NLL without a
systematic loss in standard generation metrics. A lower NLL alone is
insufficient if decoded output remains collapsed or chrF/sacreBLEU deteriorate.

## Decision gate

Promote to a learnable bounded-gate experiment only if:

- all runs are finite and closure remains below `1e-4` maximum absolute error;
- at least two of three seeds improve test NLL;
- source shuffle and pair break have positive mean deltas;
- standard generation does not show systematic collapse relative to `learned`.

Otherwise retain the operator as a numerical tool and do not replace the
default semantic FOLD.

