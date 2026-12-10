# S3 trace: representation readability to posterior-collapse pipeline

Date: 2026-08-11

```text
C09 partial-state transfer
  |- full-state substitution compatible: narrow positive
  |- upper H sample-specific: narrow positive
  `- PB transfer advantage rejected
        |
        v
Evaluation correction
  |- NLL scores one observed reference
  |- reasonable alternative collapses remain invisible
  `- C09 did not test Bayesian posterior movement
        |
        v
C10 reproducible pipeline
  |- raw continuation pretrain learns prior candidates
  |- matched PT versus SC WMT task transfer
  |- frozen probability buckets and actual collapse
  `- wrong-source / identity / pair-break causality
```

C10 is preregistered in
`../logic/pretrain_task_posterior_pipeline.md` and its Chinese version. Smoke
validates code only.

## 2026-08-11 smoke

- taskd `156`, `io`, exit `0`, elapsed `25.1s`;
- nine P0 integrity checks passed;
- quality gates were deliberately not evaluated as claim evidence;
- observed collapse: one greedy token for every context and severe repetition
  rate `1.0`;
- batch-32 taskd `157` measured about `4.5K` pretraining target pieces/second;
- smoke v1 showed that fresh-window streaming and matched posterior contexts
  had to be implemented before pilot launch.

Before any pilot run, the runner was amended to stream fresh pretraining
windows, train on context widths `4/8/16/32/64/128`, stratify proof contexts by
document and feed the model exactly the same `4/8/16` evidence used to form the
empirical bucket. This removes the comparison mismatch found by smoke v1.

- taskd `158` passed the amended matched-posterior smoke;
- taskd `159` passed the pilot-only fresh-stream branch smoke;
- the pilot is now executable but has not been launched.
