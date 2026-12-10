# Reference-Normalized FOLD Smoke

Date: 2026-08-16

Parent claim: `S3-BOUNDED-ANNEALING-FOLD-C13`

Status: diagnostic smoke only.

## Question

Can a fixed reference origin plus divisive pair normalization keep every
recursive parent in one bounded coordinate domain while retaining exact
`root + detail + scale` reconstruction and finite gradients?

## Operator

For reference origin `o`, paired children use:

\[
a=l-o,\quad b=r-o,
\]

\[
s=\sqrt{\lVert a\rVert^2+\lVert b\rVert^2+\epsilon},
\]

\[
u=\frac{a+b}{\sqrt{2}s},\quad
d=\frac{b-a}{\sqrt{2}s},\quad p=o+u.
\]

Unpaired prefix-tree nodes are carried unchanged; they are not normalized
against padding. UNFOLD uses the saved child masks, `d`, and `s`.

## Arms

- `zero`: `o=0`.
- `embedding_mean`: frozen mean of ordinary token embeddings.
- `empirical_mean`: mean communicated leaf state of the diagnostic batch;
  this is an oracle diagnostic, not a deployable default.
- `learned_baseline`: checkpoint-native learned lifting, measured only as a
  historical scale reference.

## Measurements and gate

- closure MSE and maximum absolute error;
- root distance from the selected origin;
- parent distance and saved scale by depth;
- normalized pair coordinate energy;
- leaf-to-root gradient gain and coefficient of variation;
- finite-state and finite-gradient checks.

All reference-normalized arms must close and remain finite. The smoke cannot
support C13 or select a production FOLD because it has no matched task training.

