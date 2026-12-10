# QK / multiresolution READ / STOP-array architecture alignment

Date: 2026-10-18
Claim: S3-TREE-QK-STOP-ARRAY-A01
Status: six tensor contracts passed on io CPU; language quality and learned
stopping OPEN. No GPU training was started and no running job was changed.

## Scope and history

The C10 learned STOP collapsed toward leaves; C11 introduced mandatory
multilevel content READ. Neither is overwritten by this proposal. SPR-096
uses parents in QK but reads only leaf Values. This adapter exposes parent
Values while preserving the 096 parameters and its leaf-only endpoint.

This is not a new trained model, nor a revival of an already validated STOP.
It is the measurement interface needed before learning a stopping decision.

## Agreed component boundaries

1. Encoder: unchanged 096 embedding and FOLD construct all tree states.
   This is NOT the earlier falling/probability-field embedding implementation.
2. QK: globally shared projection weights; different node data and path codes
   produce different local Queries and Keys. Left/right need not be symmetric.
3. STOP policy: separate from binary QK routing. Initially externally supplied
   fixed-depth cuts, mixed-depth cuts, or differentiable probabilities.
   No trained stop predictor is claimed or silently introduced.
4. READ result: an inspectable node array, not an already collapsed vector.
   Store hidden state, projected Value, heap address, depth, path code,
   validity mask and stopped probability mass for every heap slot.
5. Decoder boundary: the first controlled baseline uses the original
   probability-weighted Value sum, GRU and vocabulary projection. The full
   array remains available; sufficiency of sum pooling is NOT established.
   A separate array-attention decoder would be another controlled change.
6. Sequence EOS and READ STOP are different decisions.

## Mass conservation

For incoming node mass m_p, externally supplied stop probability s_p and
binary QK probabilities pi_L, pi_R:

    w_p = m_p * s_p
    m_L = m_p * (1 - s_p) * pi_L
    m_R = m_p * (1 - s_p) * pi_R

Leaves absorb all remaining incoming mass. Invalid/padded nodes get zero.
The stopped masses over the whole tree sum to one for each nonempty source.
Continuing mass must NOT be renormalized to one after stopping.

With hard 0/1 cuts, selected valid nodes form a frontier: a stopped ancestor
and its descendants cannot both receive mass. Soft cuts may contain both,
but partition incoming mass rather than duplicating it.

## Public code interfaces

Source: `src/s3_tree_qk_stop_array.py`

- `prepare_read`: source tree plus cached source-only projections within one
  forward graph. Do not reuse this cache after an optimizer update/backward.
- `depth_stop`: root depth 0 through leaf depth D.
- `read_array`: decoder query + prepared source + explicit STOP probabilities.
- `decode_array`: array -> weighted context baseline -> GRU -> logits.
- `teacher_at_depth`: reference-conditioned logits with one shared decoder.
- `generate_at_depth`: autoregressive candidates, without reference tokens.
- `depth_report`: collect all depth results, never stop at the first plateau.

The inherited `teacher`/`greedy` methods remain the original leaf-only 096
methods. Call the explicit `*_at_depth` interfaces for the new behavior.
The state_dict is strictly compatible with 096; no new parameters are added.
Source-only Key/Value/parent-query caching retains gradients. The adapter is
dense and still evaluates descendant routing; it claims no runtime/energy gain.

## Observation and future training contract

First load the SAME trained 096 checkpoint strictly, freeze it, and evaluate
each depth on the SAME real source/reference pairs. Record checkpoint, source,
SPM and selected-row hashes. Report NLL per token/per example, token count,
free generated text, EOS/nonempty/repetition and stop mass by depth.
Root/parent decoding may fail because the baseline was trained on leaf Values;
this alone cannot establish that parents contain no usable information.

Measure L_d and L_d - L_(d+1) over every depth. A one-step deterioration must
not trigger truncation. Full-reference NLL measures full reconstruction, not
summary quality. Meaningful shortened candidates require a separate agreed
reference/curriculum; short output alone is not compression evidence.

Any learned early-exit target must be derived from TRAIN data, tuned on VALID
and evaluated once on held-out TEST. Reference-based hindsight stopping is an
oracle diagnostic, not a deployable policy. No ground-truth loss is available
at ordinary inference. Soft-to-hard behavior and root/leaf collapse must be
audited independently before efficiency claims.

No training budget, new GPU task, quality stopping threshold, or automatic
replacement of the running 096 experiment is authorized by this alignment.

## Verification boundary

`src/test_tree_qk_stop_array.py` checks tensor contracts: leaf endpoint matches
096, mass conservation, padding, mixed frontier, finite nonzero gradients,
reload, depth report and invalid inputs. Synthetic token IDs here test code,
NOT language ability. Real-corpus semantic evidence remains pending.

Evidence: `evidence/s3_tree_qk_stop_array_alignment/contracts_seed20261018/`.
Six tests passed, including eight 096 intervention endpoint comparisons.
Parameters are shared across depths and strict state_dict reload succeeds.
These are implementation-contract results, not trained-checkpoint semantic
results. Initial isolated execution failed because legacy import dependencies
were absent; staging the three required source modules fixed the environment.
No architecture change was made to make that import check pass.

Each fixed-depth sequence currently evolves its own recurrent decoder state.
Consequently L_d - L_(d+1) measures the complete fixed-depth decoding policy,
not an isolated one-step causal effect at an identical decoder state. A later
continuation-benefit predictor should additionally compare depths from the
same saved state and prefix; do not conflate these measurements.
