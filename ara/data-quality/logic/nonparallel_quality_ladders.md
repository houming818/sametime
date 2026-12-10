# Non-parallel corpus quality pilots and scale ladders

Date: 2026-08-22

Status: Stage 1 scorer smoke completed; Stage 2 held for calibration review

Claims: `NIO-TEXT-CLEAN-C01`, `NIO-QA-CLEAN-C01`, `NIO-MEDICAL-CLEAN-C01`

## Question

Can local, task-specific quality signals identify useful training views for
TreeHeap pretraining and response training without applying the bilingual
translation score to unrelated data structures?

The source corpora remain immutable. Every output is a scored shadow manifest;
"low score" means low confidence under one registered scorer, not false text.

## Dataset families

| Family | Sources | Observed relation |
|---|---|---|
| `mono` | news2016zh, wiki_zh | adjacent natural-text spans |
| `qa` | baike2018qa, BELLE, webtext2019zh | prompt/question to answer |
| `medical` | six Chinese medical CSV files | medical question to answer |

Medical CSV files are GB18030/GBK data. Decoding them as UTF-8 is invalid and
must fail the integrity gate.

`translation2019zh` remains a parallel corpus and will receive a separate
schema adapter plus bilingual calibration. Zhihu parquet is deferred until its
missing shard and parquet runtime are audited.

## Stage 1: scorer smoke

Each family samples 2,000 observed pairs and constructs a length-bucketed
shuffled-right control from the same sample. The local
`bge-reranker-v2-m3` scores both sets. Deterministic flags separately record
mojibake, low Chinese ratio, very short content, URL/contact boilerplate and
extreme repetition.

This tests relation recognition, not factual correctness. Passing gates:

```text
P0 parser emits exactly 2,000 finite observed/control scores
P1 observed-vs-shuffled ROC AUC >= 0.80 for mono
P2 observed-vs-shuffled ROC AUC >= 0.90 for qa and medical
P3 median observed score > median shuffled score
P4 manifests, samples, model path and source identities are recorded
```

Failure stops that family. Thresholds are not selected from the same smoke.

## Stage 1 result

All three family-specific relation tests completed on seed `15101`. Each row
below compares 2,000 observed pairs with 2,000 length-bucketed shuffled-right
controls. `rows_scanned` is the reservoir sampling search budget, not the
number of accepted or rejected training rows.

| Family | Observed median | Shuffled median | ROC AUC | Registered gate | Result |
|---|---:|---:|---:|---:|---|
| `mono` | 0.972571 | 0.017045 | 0.864759 | 0.80 | pass |
| `qa` | 0.926570 | 0.000137 | 0.956339 | 0.90 | pass |
| `medical` | 0.969091 | 0.004265 | 0.946949 | 0.90 | pass |

This supports only the narrow claim that the local reranker carries useful
relation signal for each schema. It does not establish a deletion threshold,
factual correctness, medical safety, or downstream TreeHeap improvement.

The review tails also expose family-specific failure modes:

- In `mono`, genuinely adjacent long spans can receive very low scores when
  truncation hides the boundary or when the first span contains multiple
  unrelated sections. A universal high threshold would discard useful text.
- In `qa`, low scores often identify answers that are context-poor, evasive or
  unrelated, but a short answer can still be valid. Length and source must be
  calibration strata.
- In `medical`, several lowest-score rows are clear question/answer topic
  mismatches. The scorer is useful for mismatch triage, but it cannot certify
  treatment correctness or safety.

Evidence:

```text
ara/data-quality/evidence/nonparallel_quality_ladders/mono_smoke_seed15101/
ara/data-quality/evidence/nonparallel_quality_ladders/qa_smoke_seed15101/
ara/data-quality/evidence/nonparallel_quality_ladders/medical_smoke_seed15101/
```

Decision: do not reuse the WMT `score >= 0.98` rule. Advance only to the 100K
shadow calibration stage, preserving every source row and using separate
thresholds (or weights) per family and source. No full-corpus filtering or
training claim is authorized by this smoke alone.

## Stage 2: calibration pilot

Only a passing family advances to a 100K scored shadow sample. A stratified
review set is drawn from score tails, the center and deterministic-flag strata.
The review distinguishes `usable`, `partial`, `mismatch`, `boilerplate`,
`corrupt` and `unsafe-domain`. Review labels calibrate family-specific
thresholds; no universal `0.98` rule is allowed.

## Stage 3: matched training ladder

Nested accepted views are compared with equal-size raw controls under identical
initialization, batches, tokenizer and update budgets.

```text
mono:     10K -> 20K -> 40K -> 80K next-span pretraining rows
qa:       10K -> 20K -> 40K -> 80K prompt-response rows
medical:   5K -> 10K -> 20K -> 40K prompt-response rows
```

Mono evaluation uses an immutable mixed-source continuation set. QA and medical
use immutable source-stratified prompt-response sets. Every arm reports held-out
NLL/PPL, free generations, repetition, source-shuffle damage, Butterfly
identity damage and checkpoint reload equality.

The ladder stops when two adjacent scale increments each improve mean NLL by
less than `0.05`, or when generation/structural metrics regress materially.
Only then may a full-corpus shadow view be scheduled.

## Pipeline role

Successful releases become Stage 0 inputs to the product pipeline:

```text
released clean views
-> natural-text TreeHeap pretrain
-> bilingual or response task train
-> frozen posterior and structural proof
-> metrics
-> report and checkpoint release
```

Cleaning success alone does not support a TreeHeap model claim.
