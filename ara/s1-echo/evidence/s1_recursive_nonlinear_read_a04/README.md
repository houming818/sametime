# Recursive Nonlinear READ A04 Evidence

## Authoritative Smoke

Io task `528`, evidence `smoke_20k_seed20001/`, used the exact 945 token IDs
frozen by A03. All mechanical gates passed. The existing 16-leaf TreeHeap
background was trained from A/B and frozen. READ fitting used 733 deterministic
token rows; 212 token rows and all C-view targets remained outside gradients.

| READ arm | Parameters | Train A/B NLL | Unseen-token C NLL | Unseen-token C JS |
|---|---:|---:|---:|---:|
| Linear-16 | 16,065 | 4.873450 | **5.023645** | **0.108477** |
| Matched MLP-16 | 113,499 | 4.738427 | 5.084101 | 0.118292 |
| Recursive multiply-16 | 113,393 | **4.607819** | 5.152620 | 0.129309 |

The nonlinear arms increased fitting capacity on READ-train rows. Recursive
sum/difference/product composition gave the strongest fit, improving train A/B
NLL by `0.265631` over the linear arm. The ordering reversed on unseen token
rows: MLP was `+0.060456` NLL worse than linear, and recursive multiplication
was `+0.128975` worse than linear and `+0.068520` worse than the
parameter-matched MLP.

This rejects both registered claim gates at the 20K smoke scale. It supports a
narrower mechanism statement: recursive multiplication expands usable
function capacity beyond a flat linear map, but the current objective spends
that capacity on token-row fitting rather than transferable context geometry.
The result does not show that a complete multiresolution TreeHeap state is
flat, and it does not establish an asymptotic limit from one seed and scale.

The 2K preflight used only five READ updates. Its favorable unseen ordering is
not claim evidence; together with the 1000-step smoke it motivates a separately
registered learning-curve/regularization successor rather than post-hoc early
stopping on this run.

