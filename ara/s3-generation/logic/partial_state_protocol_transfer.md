# C09: Partial-State Protocol Induction and Full-State Readout

Date: 2026-08-11

Claim: `S3-TREEHEAP-PARTIAL-STATE-PROTOCOL-C09`

Status: pilot complete; registered transfer-advantage claim not supported.

## 1. Research question

Two computational accounts of sequence time are currently compatible with the
TreeHeap evidence:

1. A complete latent state already contains the available sentence information,
   while time is created by recursive Decoder readout.
2. The latent state itself grows through incomplete observations, and this
   incompleteness is an important training condition for the private protocol.

C09 does not try to decide whether either account is a theory of consciousness.
It tests one narrower engineering claim:

> Does causal incompleteness before WRITE/Butterfly/FOLD train an upper
> TreeHeap representation that remains easier to read after the missing input is
> restored?

This is the next gate because C08 showed that addressed descendants are causal
but that a larger frozen read adapter does not automatically improve token NLL.
A01 then found a small widening of token probabilities, but no stable
suffix-growing or semantic probability container. The unresolved variable is
therefore protocol formation, not receptive-field size alone.

## 2. Formal states

For a token sequence `X = (x_1, ..., x_T)` and a sampled cut `c`, define a
dedicated `BLANK` symbol `beta`, distinct from `PAD` and `EOS`:

```text
X_pre(c) = (x_1, ..., x_c, beta, ..., beta)
H_pre(c) = FOLD(Butterfly(WRITE(X_pre(c))))
```

The physical TreeHeap width and valid address mask remain fixed. A blank suffix
is therefore data inside the tree, not a shorter array and not padding.

The Decoder produces the original sequence causally. Teacher forcing may expose
only previous target tokens. Cross-entropy is scored only on positions after
the cut:

```text
L_A = sum_{t > c} CE(D(H_pre(c), x_<t), x_t)
```

The complete state used for transfer is:

```text
H_full = FOLD(Butterfly(WRITE(X)))
```

Only the root-to-depth-3 frontier is exposed to recursive READ. For a width-64
tree this is at most `1 + 2 + 4 + 8 = 15` addressed upper states. Raw token
leaves are not available to the Decoder.

## 3. Matched Stage-A arms

All arms use the same parameters, batches, cuts, target tokens, optimizer
updates, TreeHeap width and depth cap.

| Arm | State construction | Purpose |
|---|---|---|
| `PB` pre-FOLD blank | Ordered prefix plus explicit blank suffix is written before Butterfly/FOLD. | Main causal-incompleteness protocol. |
| `SP` shuffled prefix | The same visible prefix tokens are permuted before WRITE; the suffix remains blank. | Same information quantity without ordered prefix structure. |
| `PF` post-FOLD mask | The complete sequence is folded first; nodes wholly beyond the cut are hidden only from READ. Overlapping parents may still contain future information. | Leakage control showing why masking after FOLD is not causal incompleteness. |

`PF` is expected to obtain an artificially favorable Stage-A loss. That loss is
not the decision metric, because it may be achieved by future leakage.

At each depth, `PF` hides a node only when the complete leaf interval covered
by that node starts after `c`. Any node whose interval overlaps the visible
prefix remains unchanged. The root therefore retains complete-sentence
information. This rule is intentionally leaky and must not be confused with
`PB`.

Within each seed, one freshly initialized state dictionary is cloned into all
three arms before the first update. No C03 or product checkpoint is loaded.
The prefix permutation in `SP` is deterministic from `(row_id, cut, seed)` and
does not change the target sequence.

## 4. Stage-B protocol transfer

After Stage A, every encoder, Butterfly kernel and FOLD kernel is frozen. All
BLANK symbols are removed and each arm receives the same complete input.

Two readout tests are run:

1. **Same-Decoder transfer:** reuse the Stage-A Decoder without an update and
   score the previously hidden positions under `H_full`.
2. **Fresh-Decoder transfer:** initialize the same recursive Decoder from the
   same seed for every arm. Train only that Decoder to echo the complete
   sequence from the frozen upper TreeHeap frontier. Record checkpoints at
   0, 250, 1,000 and 4,000 updates.

The second test asks whether the protocol is carried by the TreeHeap state,
rather than only by a decoder that co-adapted to it.

## 5. Data and platform

- Real Chinese and English strings are taken independently from
  `/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv`.
- The existing bilingual SentencePiece model is reused.
- Eligible sequence length: 16 to 64 pieces including `EOS`; fixed heap width
  64. No extra language-ID leaf is added in this monolingual echo protocol.
- The Butterfly schedule, FOLD/UNFOLD implementation, recursive READ depth cap
  and Decoder architecture are identical in all arms.
- Hash partitioning freezes train, validation and test rows before training.
- Pilot: one seed, 100,000 strings, 5,000 Stage-A updates and 4,000 Stage-B
  updates.
- Multi-seed confirmation is allowed only if the pilot passes the mechanism
  and leakage gates.
- Host: `io`; FP32 or registered AMP; one queued GPU task; existing power and
  frequency limits remain unchanged.

## 6. Predictions and gates

### P0: implementation validity

All arms must match in trainable parameter count, scored target tokens,
optimizer updates and cut histogram. `BLANK`, `PAD` and `EOS` IDs must differ.
No raw leaf, target token or future target state may bypass the registered
frontier. Failure invalidates the run.

### P1: full-state compatibility

For `PB`, replacing `H_pre(c)` by `H_full` in the same Decoder must not worsen
hidden-position NLL by more than `0.05`. All-blank source intervention must be
at least `0.10` NLL worse than native complete state.

This tests the strong statement that a protocol learned under incomplete input
can still read a complete state. It does not require full state to be optimal.

### P2: transferable representation

At 1,000 and 4,000 fresh-Decoder updates, `PB` must beat `SP` by at least `0.02`
NLL and must not be worse than `PF`. Its four-checkpoint learning-curve area
must be lower than both controls. `PF` may have a better Stage-A loss, but that
leakage advantage is not allowed to become a better frozen-state transfer.

The one-seed pilot can only be called a mechanism screen. A supported claim
requires a newly registered three-seed confirmation with the same direction in
every seed.

### P3: addressed upper-state causality

On `PB` Stage B, each of the following must increase NLL by at least `0.02`:

- rolling upper states across samples;
- mirroring left/right addresses at every exposed depth;
- replacing the learned encoder/FOLD with its initialization while retaining
  the trained Decoder.

The raw-leaf access guard must remain zero.

### P4: temporal and length generality

The `PB - SP` advantage must not reverse in both the early and late target
halves, and it must not reverse on the held-out 49--64 piece bucket. These are
direction checks, not claims of human-readable syntax.

## 7. Evidence to save

```text
ara/s3-generation/evidence/s3_partial_state_protocol_transfer/
  README.md
  command.sh
  config.json
  environment.json
  data_manifest.json
  smoke/summary.json
  pilot/<arm>/checkpoint_stage_a.pt
  pilot/<arm>/checkpoint_stage_b.pt
  pilot/<arm>/trace.jsonl
  pilot/<arm>/examples.json
  summary.json
  stdout.log
  stderr.log
```

The summary must report parameter counts, token counts, cut histograms, Stage-A
loss, Stage-B learning curves, intervention damage, length buckets, repetition,
exact echo and at least 32 deterministic examples.

## 8. Falsification and interpretation

The registered claim is rejected if `PB` does not transfer better than `SP`,
if its benefit disappears when upper addresses are destroyed, or if the result
depends on raw-leaf access. A lower partial-state training loss alone is not a
pass.

A positive result would support this limited statement:

```text
causal incomplete-state training
  -> a more transferable addressed TreeHeap representation
  -> sequential readout from a later complete state
```

It would not prove consciousness, understanding, a universally incomplete
latent-state theorem, semantic categories, WMT superiority or product quality.
A finite sentence can in principle be encoded losslessly when capacity and a
reversible codec are sufficient. The experiment concerns an inductive bias
under a fixed upper-state bottleneck.

## 9. Decision after the pilot

| Result | Decision |
|---|---|
| P0 fails | Invalid implementation; repair before interpretation. |
| P0 passes, P1 fails | BLANK training created a state-distribution-specific protocol; the strong full-state claim is rejected. |
| P1 passes, P2 fails | Full-state reuse exists, but causal incompleteness gave no transfer advantage. Do not scale. |
| P1--P3 pass | Register a three-seed confirmation before upgrading the claim. |
| P1--P4 pass after confirmation | Use the frozen protocol encoder as the next S2/S3 initialization candidate. |

## 10. Pilot result

The single-seed pilot ran on `io` with 100,000 training rows. Stage A used
5,000 updates per arm. Stage B froze each encoder/Butterfly/FOLD stack and
trained the same freshly initialized recursive Decoder for 4,000 updates. The
Decoder saw only the 15 addressed states from root through depth 3; raw leaves
were excluded.

Registered gates were:

```text
P0 pass   P1 pass   P2 fail   P3 fail   P4 fail
```

### 10.1 What passed

`PB` remained compatible with the later complete state. Its Stage-A partial
NLL was `5.6467`; substituting the complete state improved it slightly to
`5.6205`, while replacing the complete source with all-BLANK worsened it to
`5.7593`. Thus the learned computation was source-dependent and did not break
when missing information arrived. This supports only the narrow P1 statement.

All three frozen encoders also supported fresh-Decoder learning:

| Arm | Step 0 | Step 250 | Step 1000 | Step 4000 | Token accuracy at 4000 |
|---|---:|---:|---:|---:|---:|
| `PB` ordered pre-FOLD partial state | 10.5652 | 6.6032 | 5.3611 | 4.5252 | 0.3222 |
| `SP` shuffled visible prefix | 10.5599 | 6.7328 | 5.4044 | 4.4119 | 0.3355 |
| `PF` post-FOLD leakage control | 10.6068 | 6.0741 | 4.3658 | 3.4888 | 0.3917 |

Wrong-sample state replacement increased `PB` NLL by `3.2770`, and restoring
the encoder/FOLD to initialization increased it by `3.6597`. The upper state
therefore contained learned, sample-specific information.

### 10.2 Why the main claim failed

At step 1,000, `PB` temporarily beat `SP` by `0.0433` NLL. The advantage did
not persist: at step 4,000, `PB` was worse by `0.1133`. Its registered curve
area was also slightly worse (`5.365536` versus `5.359353`). `PF` dominated
both controls with area `4.445483`. The early-half, late-half and 49--64-piece
comparisons all reversed against `PB` (`-0.0618`, `-0.1666`, `-0.0485`). P2
and P4 therefore fail without threshold reinterpretation.

The result rejects the proposed advantage, not the existence of a readable
state: causal pre-FOLD incompleteness did not create a more transferable frozen
representation than the matched controls under this implementation.

### 10.3 Mirror-gate audit

The registered mirror damage for `PB` was only `5.08e-8` NLL; `SP` and `PF`
were likewise approximately zero. P3 therefore fails as registered. However,
code review found that this particular intervention is non-identifying for the
current Decoder. The intervention flips both node tensors and masks at each
depth, while `RecursiveDecoder.read` computes content scores, applies softmax,
and sums the weighted nodes without a left/right address embedding. The flip
only permutes scores and summands, leaving the result invariant by construction.

Consequently, the pilot does **not** prove that addresses are absent. It proves
that the selected mirror test cannot measure them in this permutation-
equivariant readout. A future address audit must break parent-child assignment
without applying a matching automorphism, or introduce an explicit address-
sensitive read operation and preregister a matched control.

### 10.4 Decision

Do not run the planned three-seed confirmation and do not scale this BLANK
curriculum. Retain the narrower observations that complete-state substitution
works and frozen upper states are learned and sample-specific. Any successor
claim must first repair the address-causality test and propose a mechanism that
predicts a persistent advantage over both shuffled-prefix and leakage controls.

Evidence: `../evidence/s3_partial_state_protocol_transfer/summary.json` and the
per-arm traces/checkpoints under `pilot/`.
