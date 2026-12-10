# FOLD relation group smoke

## Question

Is an explicit low-rank bilinear interaction useful inside recursive FOLD, or
does the existing FOLD parameterization already provide the same relation
capacity?

This smoke treats FOLD itself as the binary relation operator. It does not add
a second attention or convolution pass.

## Exact toy system

Use the six elements of the non-commutative permutation group S3. A sequence
target is the ordered group product of all leaf elements. The target is exact,
associative and order-sensitive, so no teacher model or natural-language
annotation is involved.

Train on lengths 2 and 4. Evaluate the same shared FOLD recursively at lengths
2, 4, 8 and 16. The decoder reads only the root; details and leaves are not
available as bypasses.

## Matched arms

All arms use `dim=24`, the same trainable six-element embedding, the same root
decoder, the same batches and nearly matched parameter counts.

1. `lifting`: `detail = right - P(left)` and
   `parent = left + 0.5 * detail`, using the current lifting shape.
2. `mlp`: one parameter-matched MLP over `[left; right]`.
3. `bilinear`: one FOLD containing the interaction
   `rho = (Q left) elementwise_mul (K right)`, followed by a learned projection
   of `rho` into the parent. `rho` is an internal term of FOLD, not another
   relation layer.

## Measurements

- train loss and accuracy;
- root accuracy at lengths 2, 4, 8 and 16;
- balanced-tree versus left-associated rebracketing agreement;
- correctness under left/right swap for non-commuting pairs;
- bilinear relation ablation at evaluation time;
- finite gradients, parameter counts and deterministic hashes.

## Interpretation

- Similar `lifting`, `mlp` and `bilinear` results mean a separate QK-like term
  is not justified by this smoke.
- `mlp` and `bilinear` beating `lifting` means the current lifting
  parameterization is restrictive, but does not uniquely support bilinear QK.
- A repeatable bilinear advantage plus a causal ablation drop supports the
  narrower claim that multiplicative interaction is a useful FOLD inductive
  bias.
- Training fit without depth or rebracketing transfer means the arm memorized
  the observed composition regime rather than learning a recursively closed
  operation.

No natural-language, translation, efficiency or product claim can be drawn
from this smoke.

## Smoke result (2026-10-16)

Taskd `678` completed three seeds (`4101..4103`), 2,500 updates per arm. The
largest parameter-count difference was `0.883%`. Evidence is stored under
`../evidence/fold_relation_group_smoke/smoke_seed4101_4103/`; its
`summary.json` SHA-256 is
`e08cf46b3cb22efda100ebde10a5b2a8ca62b73d5b333cf280833a79cc838bd7`.

Mean balanced-tree accuracies were:

| arm | length 2 | length 4 | length 8 | length 16 |
|---|---:|---:|---:|---:|
| lifting | 1.0000 | 0.7495 | 0.1833 | 0.1667 |
| matched MLP | 1.0000 | 1.0000 | 1.0000 | 0.9864 |
| bilinear | 1.0000 | 1.0000 | 0.9984 | 0.9735 |

All arms were fully correct on both orders of non-commuting length-2 pairs.
Zeroing the bilinear interaction reduced its mean accuracy to approximately
chance (`0.1574/0.1700/0.1668/0.1615` over lengths `2/4/8/16`), so that arm
causally used the interaction. However, the matched MLP was at least as strong
as the bilinear arm. This smoke therefore does not support QK-style bilinear
interaction as uniquely necessary; it supports the user's narrower objection
that FOLD is already the place where relation composition belongs.

Neither nonlinear arm learned a bracket-independent group operation. Mean
balanced-versus-left-associated prediction agreement was only `0.2245` for
MLP and `0.2625` for bilinear. They learned the trained balanced recursive
schedule, not a canonical associative S3 representation. The lifting arm
learned the pair table but collapsed toward six-class chance at deeper balanced
recursion. This diagnoses a FOLD parameterization/closure issue, not the
absence of a second relation layer.

The lifting arm here uses the registered simple lifting shape with fixed
`0.5 * detail`; it is not evidence against every learned-update lifting
variant or against natural-language TreeHeap.
