# Packed-token registry T0 evidence

- Task: io nio-taskd 694, started 2026-10-20 08:51:23 Asia/Shanghai.
- Preregistered source: 42918d2; launch notes: e62efb9.
- Frozen remote code: /tmp/packed-token-20261020-bYAUgwNC.
- Remote evidence: /home/nio/log/holds/SameTime/ara/s1-echo/evidence/s1_packed_token_registry_t0/formal_200k_seed20261020.
- Claim: S1-PACKED-TOKEN-REGISTRY-T0.

The task rebuilds its background from training sentences only. It does not
continue the task 693 translation model. Input is the English side of the
cleaned bilingual corpus, not teacher-generated or synthetic example sentences.

Twenty thousand-ish held-out sentences per split provide external-context
counts; token IDs in the phrase are used for grouping evaluation observations,
not provided to the hidden-query lookup function. Retrieval is contextual and
aggregate, not a test of automatic semantic segmentation.

The three fitted arms predict 16-leaf external-context distributions. The
loss averages JS at scales 2/4/8/16. There is no text decoder or BLEU in this
experiment. The one-cell root has no discriminative information and its JS
near floating-point zero is not evidence of successful compression.

Only packed_tree and flat_table allocate learned registry rows (15 scalars
per unit); compose_only uses composition without those learned rows. Final
exports permit matched retrieval evaluation in all arms. Flat/table parameter
counts are equal, but flat softmax and binary descent have different initial
functions and geometry. Report this as a parameterization comparison.

Large dataset.pt, smoke.pt, before_growth.pt, checkpoint.pt and registry.pt
remain on io. Portable JSON/log evidence is copied here after completion.
Do not infer semantic equivalence or sentence generation from registry lookup.
