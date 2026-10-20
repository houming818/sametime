# Packed token registry T0

Date: 2026-10-20
Claim: S1-PACKED-TOKEN-REGISTRY-T0
Status: T0 complete; mechanics supported, contextual memory partially supported;
tree-specific semantic advantage unproven
Seed: 20261020

## Question and ancestry

Implement the dynamic internal units in IDEA-003 and the 2026-09-28 dynamic
vocabulary hypothesis. Updating a fixed background is not registry growth.
Test storage, ID-free contextual retrieval and recursive reuse separately.
Do not require a coarse state to reconstruct the exact original sentence.

## Data and exclusions

Use the English side of NioClean-ZHEN-S098-7M-v2, first 200,000 unique normalized
source sentences of 4..96 SPM pieces. Normalize NFKC, case and whitespace for
deduplication/split grouping; hash groups into train/valid/test 80/10/10 before
all fitting. No document IDs are available: this excludes normalized exact
duplicates, not all near duplicates. No sentence truncation. Record rejects,
hashes and accepted row IDs. Tokenizer is the existing frozen massive BPE.

Rebuild T0 context split from training sentences ONLY (top 512 context pieces,
window radius 4, recursive principal-projection median split, depth 4, 12 power
iterations). Do not reuse task 693 fields, which may contain held-out sentences.
Freeze base token probability rows and context coordinates in all arms. Learn
the new ordered composition branch parameters, not the discrete context split.

Choose up to 512 ordered BPE pairs by TRAIN frequency >=20, tie-break by IDs.
These are subword-unit candidates, NOT asserted words or semantic concepts.
External context excludes the entire pair/triple span. Use per-unit training
context counts, mapped to the 16 common leaves, with alpha=0.1 per leaf.
No test coverage requirement participates in candidate selection. Report the
number of unseen/unscorable units and total held-out context mass.
Select up to 256 train-observed triples whose prefix is registered, independently
of test availability. Triple targets NEVER enter the training loss; their
constituent sentences may contribute to background/pair training. This tests
untrained triple composition, not necessarily never-seen text.

## Models and interventions

All use ordered [sqrt(p_a),sqrt(p_b)] -> Linear(32,64) -> GELU -> Linear(64,15).
For tree arms, 15 logits parameterize the 15 binary nodes; sigmoid branch
probabilities multiply down the tree to 16 leaf masses. This operation is
differentiable and preserves unit mass. All recursive calls share this Pack.

1. compose_only: tree Pack, no trainable registered rows. Stores exported
   distributions only for retrieval evaluation; this is a composition baseline.
2. packed_tree: same Pack plus an independent 15-logit registered row per pair,
   added to Pack logits before binary descent. Row initialization is zero.
3. flat_table: identical MLP and 15-logit registered rows; instead of binary
   descent, append a fixed zero logit and apply 16-way softmax. Parameter count
   and trainable registry storage exactly match packed_tree. This is a
   compositional flat phrase-table control, not an identity/hash oracle.
4. Post-training controls: shuffle retrieved row-to-content associations;
   shuffle registered prefix states before triple composition; zero registered
   corrections. No extra fitted intervention model.

A registered token is (internal ID, ordered children for audit, learned row,
materialized 16-leaf distribution, field version). ID is allowed to route a
training update, but hidden-query retrieval never receives that ID or children.
No spelling/lookup expansion is available to the predictor.
Final triple prediction is Pack(stored q_ab, p_c), without a triple-specific row.
Stored q_ab is exported and reloaded before recursive evaluation. This is
recursive distribution prediction, NOT seq2seq text generation.

## Objective and budgets

For scales 2,4,8,16, sum contiguous leaf masses and compute JS divergence to
the observed external-context target. Loss is their fixed equal average.
Scale 1 is identically zero and is audit-only, not a successful coarse claim.
Use candidate-balanced sampling of training context distributions (not online
token-order learning), batch128, AdamW lr0.001 weight_decay0, clip1.
Every fitted arm receives exactly the same candidate indices and 10,000 updates.
First 5,000 updates train the first half of candidates, ordered by seeded
permutation. At 5,000 append the remaining rows, preserving old parameters and
Adam moments. The next 5,000 updates sample all candidates, including old ones.
No quality early stop or best-checkpoint selection. Fixed final endpoint.
This is a small registry feasibility experiment, not 200K translation training.

## Smoke and audits

Use the real prepared corpus for 32 smoke updates, check finite nonzero Pack
and row gradients, simplex, ordering, same model/Adam state on append, and exact
save/reload. Reset all seeds/models/optimizers before formal training.
Also unit-test JS/coarsening, tree probabilities and shape contracts; synthetic
numbers in unit tests are not linguistic evidence.

At step1/1000 and growth/end record held-out per-scale JS, field entropy,
parameter counts, CUDA memory, GPU temperature/power and elapsed time.
Final ID-free lookup query is each unit's external context histogram from
held-out sentences; compare by JS against the registered model distributions.
Report top1/top5/MRR and ties at each nontrivial scale, plus frequency and
training empirical-context-table references. The empirical table is an upper
reference for memorized context statistics, not a trained neural arm.
Never report self-vector retrieval as semantic success. Include unrelated and
reversed-order diagnostics without assuming every reversal changes meaning.

Measure old-unit quality at 5K and 10K; report zero-drift frozen basic token rows
as a control, not learned resistance to forgetting. Measure prediction effect
of actual registered correction and recursive prefix interventions. Save
examples, train/valid/test counts, selected units, curves, model checkpoint,
exported registry, source/data/SPM hashes and SHA256SUMS for portable evidence.

## Safety and interpretation

One serialized io task, 270W enforced by existing service and checked during
the run; do not change clocks. Stop on nonfinite loss/gradient, invalid JSON,
hash/reload/contract failure, OOM or CUDA failure, not quality deterioration.
No auto expansion beyond 512 entries or another experiment.
The systemic GPU watchdog is inactive at preflight; do not claim it is active.

Supported conclusions must distinguish: working registry mechanics; useful
held-out contextual memory; recursive transfer; semantic abstraction (not yet
established). A flat-table tie is not evidence for a tree-specific advantage.
No automated claim of 'fruit/banana' hierarchy or symbolic-free semantics.

## Launch record

- Preregistered implementation: 42918d2; io task 694.
- Started 2026-10-20 08:51:23 Asia/Shanghai, six-hour safety timeout.
- Frozen source directory: /tmp/packed-token-20261020-bYAUgwNC.
- Output: evidence/s1_packed_token_registry_t0/formal_200k_seed20261020.
- CPU numeric contracts passed (2 tests). Real-corpus preparation reached
  200,000 accepted unique sentences at source cursor 203,960.
- Existing host Python/Torch is reused; no package, clock or power changes.
  Runtime versions and source hashes are recorded in contract.json.
- Context queries are pooled by known evaluation phrase identity. The lookup
  function receives only the resulting distribution, not that identity. This
  evaluates aggregate contextual retrieval, not automatic unknown-phrase
  discovery from a single unlabelled sentence.
- Status at launch: running data preparation; no quality conclusion at launch.

## Result: task 694

Completed 2026-10-20 08:54:25 Asia/Shanghai, exit 0, 182.5 seconds. All three
arms ran 10,000 updates, with 256->512 actual registered parameter rows in the
two memory arms. Split sizes: 160,093 train / 20,049 valid / 19,858 test.
All 512 pairs and 256 untrained-target triples had test context observations.
Portable evidence: 8/8 SHA-256 checks passed locally; all model reload max-abs
errors 0.0. Smoke verified nonzero gradients and optimizer-preserving growth.

| Arm | Mean multiscale test JS | ID-free top1 at 16 leaves | top5 | Parameters |
| --- | ---: | ---: | ---: | ---: |
| compose_only | 0.00994706 | 15.625% | 38.086% | 3,087 |
| packed_tree | 0.00315637 | 74.414% | 91.992% | 10,767 |
| flat_table | 0.00317591 | 73.633% | 91.797% | 10,767 |
| empirical context table | 0.00315575 | 74.414% | 91.992% | statistical reference |

Frequency-only top1 is 1/512 (0.195%). Packed/flat top1 differ by only four
units, without repeated-seed or sampling uncertainty analysis. The packed
arm nearly reproduces the empirical context table: this is learned storage
of context statistics, not evidence of new semantic abstraction. Fewer cells
reduce identity resolution (packed top1 at 2/4/8 leaves: 2.441/19.141/53.320%).
These figures do not establish useful semantic equivalence classes at coarse
scales. One-cell JS around +/-1e-8 is float32 roundoff, not negative divergence
or meaningful root compression.

For triples, mean test JS using saved/reloaded prefix q_ab:

- compose_only: 0.0312982.
- packed_tree: 0.0286433; zero registered prefix corrections: 0.0359447;
  shuffled stored prefix: 0.0508030.
- flat_table: 0.0291804; zero registered prefix corrections: 0.0355809;
  shuffled stored prefix: 0.0503834.

This supports a limited contextual prediction role for the registered prefix.
Triple prefix identity was supplied here; ID-free retrieval and recursive reuse
were evaluated separately, NOT as a single blind retrieval->composition chain.
Triple text can occur in background/pair data although triple targets were
never optimized. Do not call this unseen-text or general semantic recursion.

Old packed entries' mean test JS changed 0.00314039->0.00312766 after growth
and continued replay (no mean deterioration at this endpoint). This does not
prove absence of per-item forgetting or learning without replay. The original
base field already saw all TRAIN sentences before registry growth; new rows
are new registered units, not an online influx of unseen corpus data.

Training telemetry retained 270W limit, peak observed temperature 59C (see
wakes.jsonl for the actual sequence), peak CUDA allocation 275,814,400 bytes.
Post-run snapshot: 45C, 1MiB, 0% utilization, 270W limit. Kernel journal access
was insufficient to independently audit system NVIDIA Xid records. No CUDA
exception was reported; stderr.log empty. No new task was started.

Conclusion: the finite-budget registry mechanics and aggregate contextual
lookup work; stored distributions can be reused by Pack. A matching ordinary
table works almost as well. Tree superiority, autonomous concept discovery,
end-to-end hidden retrieval followed by recursive generation, and seq2seq text
quality remain open. Do not turn 74.4% contextual retrieval into '74.4% meaning'.
