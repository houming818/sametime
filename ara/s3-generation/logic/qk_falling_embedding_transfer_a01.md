# QK-path with falling probability embedding: transfer A01

Date: 2026-10-19. Status: real-corpus smoke passed; formal task 693 running.
This is not a positive language-quality result.

Question: does the T0 recursive co-occurrence split initialization help the
096 QK-path translation model? This is NOT a test of STOP or C11 multilevel
Value reading. Both remain unchanged. Ordinary 096 source embedding is the
baseline; target embedding/decoder remain ordinary in all arms.

## Fixed contract

- Seed 20261017; fresh initialization, not a continuation of task 692.
- Same tokenizer, NioClean release hash and held-out 1000/1000 rows as 692.
- Fixed 25,000 optimizer updates per arm, batch 64, same ordered sentence pairs.
- Same 96-dimensional QK/FOLD/GRU and learned path code; source cap 31+EOS,
  target cap 63+EOS. Retain truncation counts and do not claim long-range proof.
- AdamW 3e-4, 1000 warmup steps, cosine to 3e-5 over 25K, no weight decay.
- Rebuild background from the first 200,000 eligible TRAIN pairs only,
  excluding the evaluation-candidate pairs before counting. Use source BPE
  contexts only, radius 4, 512 highest-frequency valid context tokens.
- Reuse T0 context_features, learned_leaf_assignment and aggregate_by_leaf:
  weighted principal-axis recursive median splits, depth 4 / 16 leaves,
  power steps 12, smoothing 0.1. This extends token coverage to the full SPM
  table, not merely copying T0's selected 2048-token table. Save coverage.
- Unseen/zero-count tokens start uniform. No ordinary-embedding fallback is
  silently substituted. Their token-specific probability logits can learn.

## Arms and interpretation

1. ordinary: original trainable V-by-96 source embedding.
2. falling: trainable V-by-16 logits initialized by log(T0 probability field),
   softmax -> square root -> shared 16-to-96 linear projection -> non-affine
   LayerNorm. This is a probability-field handoff, not a one-hot hash.
3. random_tree: same interface, parameter count, projection initialization and
   count data as falling; context leaves assigned by a fixed random balanced
   split. Its purpose is to isolate learned context grouping from bottleneck
   capacity/normalization/preprocessing differences.

Falling vs ordinary is a composite interface comparison, NOT an isolated
topology proof: effective dimension and trainable parameter counts differ.
Falling vs random_tree is the capacity-matched comparison. Background fitting
is extra preprocessing exposure and cost, reported separately. The tree split
is fixed; source probability logits/projection are fine-tuned. Do not claim
the discrete split tree is learned end-to-end by translation gradients.

All non-source-embedding initial tensors must match exactly across arms.
Initial outputs need not match because input embeddings intentionally differ.
Training receives identical batches in all arms. No quality-based early stop.

## Staged execution and evidence

One serialized task prepares the field, runs 64 real-corpus smoke updates,
checks finite loss/gradients and exact checkpoint reload logits for all arms,
then REINITIALIZES models and optimizers for the 25K formal run. A failed
smoke cannot proceed. No synthetic sentence benchmark substitutes for this.

Check the 270W GPU limit before training and at every evaluation. Preserve
failure evidence and stop on OOM/non-finite state/GPU failure or invalid
contracts. No automatic larger experiment. Save background construction,
token IDs, hashes, coverage, seed, smoke, 5K validation wakes, final NLL/PPL,
128-sample token BLEU/repetition/nonempty and examples, checkpoint and reload.
Only final test evaluation follows the fixed budget; valid curves observe
learning, not select an early checkpoint. Source shuffle/path zero/forced
uniform-route damage are reported at the endpoint.

Historical context: C11 already supports causal parent reading; D03/D04
already tested frozen depth exposure. This experiment does not repeat or
replace those claims. Existing 096 and STOP-array source files remain intact.

## Launch record

- Preregistered implementation commit: 5d168be.
- io task 693, started 2026-10-19 08:42:58 Asia/Shanghai; timeout 24 hours.
- Isolated code snapshot: /tmp/qk-falling-20261019-OhGz8Pti.
- Host Python/Torch runtime reused from 096; no Docker image or GPU limit changes.
- Evidence: evidence/s3_qk_falling_embedding_transfer/formal_25k_seed20261017.
- CPU interface preflight passed: common initialization, capacity match between
  probability arms, simplex normalization, optimizer connection and state reload.
- Background counted 200,000 training pairs; 18,449 token IDs have nonzero
  context counts. Coverage by occurrence in this background sample is
  0.9999414911; this is NOT full-corpus or held-out token coverage.
- Real-corpus smoke: 64 updates per arm, finite losses/gradients; exact reload
  logits error is 0.0 in all three arms. Formal initialization was reset.
- Parameters: ordinary 12,521,025; falling/random_tree each 9,962,481. This
  reduction is an interface confound; use random_tree to test learned grouping.
- Formal step 1 reached; no comparative quality conclusion at this stage.
