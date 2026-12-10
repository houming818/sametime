# S3-TREEHEAP-TOKEN-KERNEL-GROWTH-C08 evidence

Formal execution date: 2026-08-10

Host: io, one NVIDIA RTX 3090, existing 270 W power limit retained.

Frozen base checkpoint:

```text
ara/s3-generation/evidence/s3_treeheap_butterfly_bilingual_full/checkpoint_best.pt
SHA-256 821ce8123d78817b37ff8f0a68458fd59427a7af555f93c7c87c297f28861c1d
```

The experiment contains three equal-capacity arms (`k1`, `k3`, `k7`) for
seeds 9401, 9402, and 9403. Each arm has a `summary.json` and the small trained
`adapter.pt`. Root `summary.json` applies the preregistered gates.

Taskd runs:

```text
134-142  nine formal arms
143      aggregate summary
144      completion notification
```

Result: `not_supported_as_registered`. K7 used addressed descendant states,
as shown by positive mirror and wrong-sample damage in every seed, but its
mean held-out NLL was `0.001247` worse than equal-capacity K1 and it lost in
all three seeds.
