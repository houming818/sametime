# Spectral Context Embedding A07

## Question

Can the sampled token-context field be transformed into a fixed spectral
basis before TreeHeap sequence training, and do low-frequency graph Fourier
coefficients form a more transferable embedding than matched PCA or random
projections?

## Why Not Token-ID FFT

SentencePiece token IDs do not define a physical or semantic neighborhood.
An ordinary FFT over vocabulary index would change when IDs are permuted and
would therefore assign false meaning to frequency. A07 instead builds a graph
from the observed A/B context probabilities.

## Transform

Let `P` be the locked A/B token-context probability matrix. Construct a
symmetric nonnegative graph and normalized adjacency:

\[
W=\tfrac12(P+P^T),\qquad
S=D^{-1/2}WD^{-1/2}.
\]

If `S = U Lambda U^T`, eigenvectors with the largest eigenvalues are the
lowest-frequency modes of the normalized graph Laplacian `I-S`. For each
token-context signal `p_i`, define its low-frequency graph Fourier embedding:

\[
e_i^{GFT}(d)=p_iU_{:d}.
\]

## Locked Inputs And Controls

- Load the exact A05 `stage1_context.pt` and verify its SHA-256.
- Reuse its 945-token A/B target, sealed-C target, and deterministic 80/20
  token-row split.
- Test dimensions `16/32/64`.
- Compare `GFT-low`, PCA scores and a fixed random orthonormal projection.
- Standardize every code using training rows only.
- Initialize every direct linear READ to the same A/B marginal.
- Train each arm for 1,000 steps and record fixed steps
  `0,10,25,50,100,200,400,600,800,1000`; quality cannot stop an arm.
- Save spectrum, transforms, READ checkpoints, hashes and reload equality.

## Claims

- `S1-SPECTRAL-EMBED-A07-C01`: at one or more registered dimensions, GFT-low
  improves final unseen-token sealed-C NLL over random projection by at least
  `0.02`.
- `S1-SPECTRAL-EMBED-A07-C02`: at one or more registered dimensions, GFT-low
  improves final unseen-token sealed-C NLL over PCA by at least `0.01`.

Passing `C01` supports a deterministic corpus-derived coordinate system.
Passing `C02` would support graph-frequency structure beyond ordinary linear
low-rank compression. Neither claim implies sentence encoding, generation, or
TreeHeap advantage.

## Formal Result (2026-09-18)

Io task `536` loaded the exact A05 context artifact and completed all nine
registered arms. Finite-gradient, common-step-0, checkpoint-hash and exact
reload gates passed.

| Dim | GFT-low NLL | PCA NLL | Random NLL | GFT gain vs random | GFT gain vs PCA |
|---:|---:|---:|---:|---:|---:|
| 16 | **4.871344** | 4.876928 | 5.194837 | +0.323493 | +0.005584 |
| 32 | 4.870140 | **4.830179** | 5.102484 | +0.232344 | -0.039961 |
| 64 | 4.912989 | **4.832749** | 5.183979 | +0.270990 | -0.080240 |

`C01` passes: the graph spectrum is a meaningful deterministic coordinate
system relative to random projection. `C02` fails: low graph frequency is not
a better compression rule than PCA. GFT reached diagnostic minima at step 600
for 16 dimensions and step 400 for 32/64, then partially overfit; registered
claims use the fixed final step.

The supported statement is narrow: corpus graph spectrum can initialize a
token embedding. The unsupported statement is that semantics live primarily
in the lowest graph frequencies. A future spectral experiment must select or
regularize frequency bands using training-only criteria and compare against
PCA; merely adding more low-frequency modes is closed by this result.
