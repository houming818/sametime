# TreeHeap Resolution Capacity A05

## Scope Boundary

This experiment evaluates the single-token background installer and its
context-reconstruction READ. It does not evaluate an ordered sentence
TreeHeap encoder, a seq2seq private protocol, translation, or the product task
decoder. The historical `decoder_logits` in `SharedTreeHeap` is a background
reconstruction head. See `embedding_encoder_decoder_contract_a06.md`.

## Question

Does increasing the actual TreeHeap leaf resolution increase transferable
state capacity on the locked 945-token context field? This experiment also
audits whether materializing every internal level adds independent state to a
fixed tree.

## Algebraic Boundary

For a tree with `L` leaves, every internal mass is a subtree sum of the leaf
vector. Therefore the concatenated `root + ... + leaves` state contains
`2L-1` float values when materialized, but is a deterministic linear transform
of the `L` leaves. Under mass conservation its affine degree of freedom is at
most `L-1`. Recursive multiplication in READ may enlarge the function class;
it does not add information to this stored state.

The test must distinguish:

- stored floats and bytes;
- affine/numerical/effective state rank;
- task quality obtainable by a fixed READ.

## Locked Pipeline

1. Reuse the exact A03/A04-R1 945-token list and its content hash.
2. Rescan exactly 500,000 records from each registered NIO mono, parallel and
   QA source with the registered SentencePiece model, window `3`, smoothing
   `0.05`, and seed `20001`. Record all hashes and view receipts.
3. Use the same deterministic 80/20 token-row split at every resolution.
4. Train fresh `SharedTreeHeap` backgrounds at `16/32/64/128` leaves for 240
   updates. Quality observations cannot stop a run.
5. Freeze each background and train one direct linear READ for 1,000 updates
   on A/B targets. Initialize all READ heads to the same A/B marginal.
6. Evaluate train A/B and sealed unseen-token C at fixed steps
   `0,10,25,50,100,200,400,600,800,1000`.
7. Save and reload every background and READ checkpoint. Verify conservation,
   finite gradients, frozen background hashes and deterministic level
   reconstruction from leaves.

## Claims

- `S1-RES-CAP-A05-C01`: at least one of `32/64/128` leaves improves final
  unseen-token C NLL over 16 leaves by at least `0.02`.
- `S1-RES-CAP-A05-C02`: the best higher-resolution arm improves final
  unseen-token C NLL monotonically at two consecutive ladder increments.
- `S1-LEVEL-REDUNDANCY-A05-C03`: for every arm, all materialized internal
  levels reconstruct from leaves with max absolute error below `1e-6`, and the
  exact level-expansion matrix has rank `L` (affine rank `L-1`).

`C03` is a structural audit, not evidence that the representation is
semantically sufficient. Failure of `C01/C02` does not prove larger trees are
useless; it means this fixed background objective and READ pipeline did not
convert their extra degrees into sealed-view gain.

## Formal Result (2026-09-18)

Io task `534` completed the locked 500K-per-source run. All material,
finite-gradient, conservation, frozen-background, checkpoint-hash and reload
gates passed. All READ heads had identical step-0 unseen-C NLL `5.802813`.

| Leaves | Leaf bytes | Affine rank | Effective rank | Train A/B NLL | Unseen C NLL | Unseen C JS |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 64 | 15 | 9.6490 | 4.690922 | 4.872615 | 0.092250 |
| 32 | 128 | 31 | 14.2846 | 4.633101 | 4.868270 | 0.093078 |
| 64 | 256 | 63 | 22.6325 | 4.591446 | 4.838967 | **0.089803** |
| 128 | 512 | 127 | 31.3482 | **4.544923** | **4.832660** | 0.090246 |

Final unseen-C NLL gains were `+0.004345`, `+0.029303`, and `+0.006307`
for `16->32`, `32->64`, and `64->128`. The total `16->128` gain was
`0.039955`. Therefore `C01` and the preregistered monotonic `C02` pass, but the
gain is modest and concentrated at `32->64`. The 128-leaf arm reached its best
fixed diagnostic NLL `4.830305` at step 800 and ended slightly worse; no early
stopping was applied.

Every exact level-expansion matrix had rank `L`, every observed route had
float32 affine rank `L-1`, and internal-level reconstruction error was at most
`2.3842e-7`. `C03` passes. Materializing `2L-1` level values therefore does
not create independent state. Increasing actual leaf resolution does.

This is positive evidence for a resolution ladder, not yet for independently
meaningful coarse states. Effective rank grew much more slowly than nominal
rank, hard utilization fell to `0.8828` at 128 leaves, and 64 leaves had the
best final JS. The next architecture change should test independently trained
parent/detail state against a flat control with equal stored bytes; it should
not count deterministic subtree sums as additional capacity.

The result must not be used to choose the hidden width of a future sentence
encoder. It only constrains the efficiency of the current token-coordinate
installation objective.
