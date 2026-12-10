# STONE-2 C02: High-confidence corpus continuation

Date: 2026-08-22
Status: preregistered / materialization and smoke first
Claim: `S3-STONE2-HIGH-CONFIDENCE-C02`

## Question

Is the 7.304M-pair `score >= 0.98` view large enough to continue the frozen
STONE-1 Butterfly product checkpoint for one complete pass while improving its
raw-corpus held-out behavior and retaining causal TreeHeap communication?

This is a product-candidate run, not a claim that the other 6.866M source rows
are incorrect. The immutable 14.17M scored corpus remains available. The
threshold identifies a high-confidence training view rather than a calibrated
translation-validity boundary.

## Data contract

```text
scored parent       NioScore-ZHEN-14M-v1
source rows         14,170,275
accepted rule       reranker score >= 0.98
training rows       7,304,358
training view       NioView-ZHEN-S098-14M-v1
external eval       original WMT-Massive-ZHEN-14M
```

The materializer must verify all 57 accepted-shard hashes, strict source-line
ordering, the threshold on every row, and the final row count. It emits a
two-column `zh<TAB>en` view because the product trainer must not interpret the
stored source-line and score columns as language text.

Validation and test rows are rebuilt from the original corpus. Their sentence
pairs are excluded from the training stream even if reserialization changes a
line hash.

## Frozen training route

```text
initial checkpoint  product_bi_seed9301/checkpoint_best.pt
architecture        unchanged dynamic-width Butterfly TreeHeap
tokenizer           unchanged 32K WMT SentencePiece
heap width          256
training exposure   one complete high-confidence pass
direction           deterministic bilingual alternation
identity replay     0.20 additive replay, as selected by C07
learning rate       0.0002
GPU                 io RTX 3090, existing 270 W limit retained
```

The checkpoint's optimizer state is continued rather than reset. A smoke run
uses the same code and data view but a bounded line count. Full execution is
allowed only after checkpoint loading, external evaluation, exclusion counts,
finite gradients, saving, and reload all pass.

## Predictions and gates

Primary product trend:

```text
P1 final raw held-out mean NLL < initial raw held-out mean NLL
P2 best raw validation mean NLL improves by at least 0.02
```

Integrity and behavior:

```text
P3 runtime identity damage remains >= 0.05 NLL
P4 every generated Dream is nonempty
P5 severe adjacent repetition remains <= 0.10
P6 checkpoint reload reproduces frozen greedy probes exactly
P7 all gradients and reported losses remain finite
```

Wake observations occur after approximately 100K, 300K, 1M, 2M, 3M, 5M,
and 7.304M physical training rows. Stop on OOM, non-finite values, damaged
checkpoint/evidence, zero source dependence, severe generation collapse, or
three consecutive raw-validation wake regressions.

## Interpretation boundary

A passing run establishes a stronger checkpoint obtained from a large
high-confidence view. It does not isolate purification as the cause, because
there is no equal-update raw continuation arm in this product run. It also does
not prove that excluded rows are bad, that `0.98` is an optimal threshold, or
that the resulting model is a dialogue system.

Planned evidence:

```text
../evidence/s3_stone2_high_confidence_c02/smoke/
../evidence/s3_stone2_high_confidence_c02/formal_seed14201/
```
