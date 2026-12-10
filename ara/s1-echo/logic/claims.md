# S1 Claims Registry: SPR Echo

Owner: Review Engineer
Writer: Codex
Created: 2026-06-16
Updated: 2026-06-25
Purpose: Track SPR S1 claims, evidence, and falsification criteria.

## Claim Status Rules

- `verified`: evidence exists and includes a falsification or baseline check.
- `supported`: positive evidence exists, but baseline/falsification is incomplete.
- `open`: plausible but not yet tested.
- `rejected`: tested and failed.

## Capacity And Order

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-C01 | Decomposed TreeHeap routing has enough capacity to assign most WMT14 words to unique effective leaves. | verified | `spr_echo_proof.py`: `solo=41311/41429`, `solo%=99.7%` on io, 2026-06-16 | If solo rate drops below 95% under fixed seed and same WMT14 slice. |
| S1-C02 | Pure cyclic shift is order-colliding; sign alternation breaks the symmetry. | verified | `spr_hash_cyclic.py`: pure roll collision true, sign-alt separated true | If `A,B` and `B,A` remain equal after sign-alt on a non-degenerate vector set. |
| S1-C03 | Echo reconstruction can reach near-perfect BLEU without learned Transformer attention. | supported | `spr_echo_proof.py`: BLEU-4 `99.99` on io | If shuffled leaf labels or random remapping preserves BLEU, this only proves lookup capacity, not structure. |

## Semantic Routing

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-C10 | SPR paths can encode semantic distinctions when routing is conditioned on context. | supported | `spr_context_proof.py`: controlled polysemy context route acc `1.00`, shuffled acc `0.48`; old token-only route acc `0.43`. | Real-corpus contexts, random-hash baseline, or BoW baseline match/beat the context route. |
| S1-C11 | Current S1 token-only routing can route the same lexical token to different stable semantic states. | rejected | `spr_s1_falsification.py`: token-only real acc `0.43`, shuffled acc `0.43`; no context signal. | Reopen only after route(token, context) beats token-only and random-hash baselines. |
| S1-C12 | Cross-lingual alignment benefits from SPR path geometry beyond nearest-neighbor token identity. | open | S2 claims suggest cross-lingual AUC, but S1-specific path evidence is not isolated. | SPR path features fail to beat frequency, nearest-neighbor, and bag-of-words MLP baselines. |
| S1-C13 | The minimum viable S1b interface is route(token, context), not route(token). | supported | `spr_context_proof.py`: token-only path buckets are mixed, context-conditioned buckets are pure in the controlled setup. | If adding context does not improve over token-only under controlled polysemy and shuffle tests. |

## Collapse And Handoff

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-C20 | Dynamic routing can be collapsed into a static matrix or lookup artifact for downstream S2. | supported | Historical ARA notes mention frozen L1 encoder and massive checkpoint. | Recomputed dynamic routing and frozen artifact disagree on downstream metrics beyond noise. |
| S1-C21 | S1 output is a valid input contract for S2 fold-stack translation. | open | S2 consumes L1-style vectors conceptually. | S2 performance is unchanged when S1 vectors are replaced by random vectors with matched norm/frequency. |

## Shallow Real-Sentence TreeHeap

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-C30 | A learnable shallow TreeHeap write can encode real short sentences into queryable `root/subject/object` slots, including OOD lexical copy-by-address. | supported pilot | `shallow_treeheap_s1_probe.py` on ni, 2026-06-25: soft TreeHeap train/test/OOD exact `1.0/1.0/1.0`; learned position writes `subject/root/object`; BoW and seq linear OOD exact `0.0`. | If a matched copy-capable flat baseline or sequence model matches OOD copy and structural query accuracy under the same parameter and data budget, this pilot does not show a TreeHeap-specific S1 advantage. |

## World-Model Coordinates

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-WM-C01 | Frozen external embeddings can be used as a world-coordinate ruler for compound words; a TreeHeap prob vector plus encoder should map compound inputs toward target compound coordinates at least comparably to simple baselines. | rejected pilot | `s1_world_model_compound_probe.py` on io, 2026-06-25: local cached `all-MiniLM-L6-v2` projected to 128D; `vector_add` OOD cosine/top1 `0.7198/0.833`; `concat_mlp` OOD `0.5766/0.0`; `treeheap_prob_vector_plus` OOD `0.3919/0.0`; pilot_pass=false. | Reopen only if a constrained TreeHeap encoder beats `vector_add` and matches/exceeds copy/concat baselines on held-out/OOD compound families without treating frozen embeddings as a trainable teacher. |
| S1-WM-C02 | When the coordinate system is trained from local corpus co-occurrence rather than a pretrained embedding, a structured TreeHeap kernel can use write/compose constraints to beat `vector_add` on OOD cosine and approach concat MLP. | supported pilot | `s1_corpus_embedding_kernel_probe.py` on io, 2026-06-25: local SGNS corpus embedding, no pretrained model; OOD cosine `vector_add=0.5785`, `concat_mlp=0.7321`, `structured_treeheap_kernel=0.7126`; OOD top1 remains `0.0`. | If vector_add or matched simple baselines beat the structured TreeHeap kernel across seeds/corpus variants, or if TreeHeap only matches train while OOD cosine/top1 collapses, this claim is rejected. |

## WMT Echo Kernel

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-WMT-ECHO-C01 | A structured TreeHeap kernel can write and read real WMT SentencePiece short sequences in an echo setting, using tree addresses and shared compose/read kernels rather than only a flat memorization map. | supported pilot | `s1_wmt_echo_kernel_probe.py` on io, 2026-06-25: WMT17 English side, 3000 samples, length 3-8, vocab limit 2048; `treeheap_kernel_echo` OOD token/exact `0.9818/0.9000` with `423104` params; `seq_mlp` OOD `0.5986/0.0533` with `16794112` params; `bow_linear` OOD `0.1659/0.0033`. | If matched copy-capable baselines or larger flat/sequence models match TreeHeap OOD exact under similar parameter and sample budgets, or if longer/noisy/variable-depth WMT echo collapses, this remains only a short-sequence structure pilot. |

## Multiresolution Internal-State Echo

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-INTERNAL-ECHO-C01 | Shared TreeHeap FOLD kernels can write recoverable information into a multiresolution internal `H_state`; with leaves and residual string bypasses unavailable, held-out echo should remain possible and parent/root/address interventions should cause measurable loss. | partial support / one-level parent codec supported / multiresolution rejected | `multiresolution_internal_echo.md`; `s1_multiresolution_internal_echo.py`; `evidence/s1_multiresolution_internal_echo/main/`, io, seed 71501, 100K real-Chinese train blocks and 8,192 held-out blocks. Equal-parameter mean/single/multichannel NLL `0.616107/0.004979/0.002010`; multichannel token top-1/block exact `0.999428/0.991211`; closest-parent removal `+74.4254` NLL; address destruction `+54.3687`; root zero/shuffle approximately `0`. READ mass was `99.9786%` on the closest parent level. | The no-leaf internal codec and parent/address causality are supported. The multiresolution interpretation is rejected because all levels above the closest parent were causally neutral. P2 also failed: multichannel improved over single learned by only `0.002969`, below `0.02`. Reopen only with a task that cannot be solved by disjoint pair codes and a separate preregistered higher-level causal gate. This is not semantic or world-model evidence. |

## Lifting Information Pump

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-LIFT-PUMP-C01 | A shared lifting FOLD/UNFOLD kernel can form an algebraically closed information pump: parent states alone recurse upward, addressed details remain local, root-to-leaf UNFOLD is exact, and natural next-token loss trains the predictor into a causally useful root without mask/noise. | not fully supported by registered gates / algebraic pump and corpus learning supported | `lifting_information_pump.md`; `s1_lifting_information_pump.py`; `evidence/s1_lifting_information_pump/main/`, io, seed 71511, 100K/8,192 real-Chinese blocks. Depth-6 closure max `3.70e-6`; native state MSE `3.14e-14`; token/block echo `1.0/1.0`; learned/frozen next NLL `8.03468/8.06377`; root-shuffle next NLL `+0.21359`; pairing-break depth 1..4 `+0.03221/+0.03838/+0.04324/+0.05634`; detail-shuffle token drops `0.49878/0.25000/0.12354/0.06323`. | P3 alone failed: root-zero echo token drop `0.06958 < 0.10`, so the full registered decision remains negative. Root-zero block exact nevertheless fell `1.0 -> 0`. Retain the narrower evidence that the invertible pump closes, all levels are addressed, next-token gradients train the predictor, and root/all recursive depths are causal. No semantic hierarchy, world model, or architecture superiority is proved. |

## Explicit Echo Encoder / Decoder

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-ECHO-ED-C01 | An explicit TreeHeap echo encoder/decoder can close the hard echo interface on real WMT SentencePiece short sequences: ordered leaf write, internal summary compose, path-addressed leaf read, subheap decode, and full sequence decode. | supported pilot | `s1_echo_encoder_decoder_probe.py` on io, 2026-06-30. Main run: WMT17 SentencePiece, 2000 samples, train/test/OOD `1600/200/200`, length 3-8, vocab limit 1024, learned parameters `0`, target heap not used in decoder; all sequence/leaf/subheap/summary metrics `1.0000`. Expanded run: `s1_echo_encoder_decoder_probe_expanded`, 20000 samples, train/test/OOD `16000/2000/2000`, length 3-16, vocab limit 4096, train/test/OOD sequence exact, leaf acc, subheap exact, and summary exact all `1.0000`; expanded run includes padded/empty subheap queries and should not be read as semantic evidence. | Reject or downgrade if the decoder secretly uses target heap labels, if ordered leaf writes cannot reconstruct full sequences and subheaps, if internal summaries disagree with decoded subheaps, or if the interface fails when connected to learned write/read kernels. |

## Multi-Kernel Specialization

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-MK-C01 | Structural perturbation tasks can push a TreeHeap kernel bank toward task-dependent specialization, analogous to the opportunity for Transformer multi-head attention to differentiate. | open / mixed pilot | `s1_wmt_multikernel_specialization_probe.py` on io, 2026-06-26. Full vocab run: WMT17, 4000 samples, vocab 2049, length 4-8; gate argmax used all 4 kernels (`echo->2`, `mask_restore->1`, `left/right->3`, `mirror->0`), max OOD ablation exact drop `0.1100`, but OOD mean exact only `0.0600` vs single `0.0495`. Common-token run: vocab 513; gate argmax used all 4 kernels (`echo->0`, `mask_restore->1`, `left->0`, `right->3`, `mirror->2`), max OOD ablation exact drop `0.3050`, but OOD mean exact only `0.1420` vs single `0.1275`. | Reject or downgrade if multi-kernel gates specialize only because of explicit task labels while task accuracy stays low, or if matched single-kernel / flat / small Transformer baselines match specialization and OOD task performance. Support requires both reliable task accuracy and task-specific ablation drops. |

## Probabilistic Read Collapse

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-READ-C01 | TreeHeap read should be modeled as query-conditioned probabilistic collapse over `stop/left/right` from `arr[1]`; `stop` at an internal node is meaningful and should return a subheap state, not only a leaf token. | open / mixed pilot | `s1_probabilistic_read_kernel_probe.py` on io, 2026-06-29. WMT17 short BPE, 3000 samples, length 4-8, vocab 513. Main run with 128 checksum buckets: root OOD acc `0.0638`, read-kernel OOD hard acc `0.6124`, route acc `1.0000`, leaf acc `0.9989`, internal acc `0.2214`. Diagnostic run with 32 checksum buckets: root OOD acc `0.1184`, read-kernel OOD hard acc `0.7177`, route acc `1.0000`, leaf acc `0.9989`, internal acc `0.4332`. | Support requires route collapse, leaf read, and internal subheap read to all pass. Current evidence supports address/path collapse and near-perfect leaf read, but internal subheap summary is not solved. Reject if matched root/flat baselines reach the same OOD route/read behavior, or if route accuracy collapses without teacher-forced routes. |

## Algebraic Internal Readout

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-READ-C02 | After a read kernel reaches an internal node, the first readout targets should be algebraically natural subheap attributes, not arbitrary checksum labels. | supported pilot | `s1_algebraic_readout_probe.py` on io, 2026-06-29. WMT17 short BPE, 5000 samples, length 4-8, vocab 513. On internal OOD queries, routed node state strongly beats the root bottleneck on natural targets: `length=0.9886` vs `0.8388`, `first=0.9277` vs `0.5543`, `last=0.8725` vs `0.2387`, `prefix0=0.9267` vs `0.5543`, `prefix1=0.8725` vs `0.3756`. The deterministic algebraic oracle is `1.0000`. A residue/checksum diagnostic was also recorded, but it is not part of this claim. | If root-only or matched flat/pointer baselines match routed internal readout under the same data/parameter budget, the TreeHeap route advantage is not established. If routed state does not preserve length/first/last/prefix under larger WMT slices or longer variable-depth trees, the natural internal-readout claim should be downgraded. This does not prove translation, semantic phrase meaning, unsupervised routing, or Transformer superiority. |

## Ordered Fold Kernel

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-FOLD-C01 | Natural internal readout requires an order-preserving TreeHeap fold: leaf address/path structure must be preserved before any bag or modulo/cyclic folding is used. | supported pilot | `s1_ordered_fold_kernel_probe.py` on io, 2026-06-29. Pure toy proof, 5000 random length-8..16 sequences, max_len 16, vocab 257. `ordered_tree_fold` natural readout mean/exact `1.0000/1.0000`; `bag_root_fold` mean/exact `0.2766/0.0888`; `modulo_fold_base4` mean/exact `0.3405/0.0888`. The ordered fold beats bag by `+0.7234` mean and early modulo fold by `+0.6595` mean. | Reject or downgrade if a non-addressed bag/global summary or early modulo/cyclic fold preserves the same natural subheap readout under comparable conditions. This does not reject modulo as a later folding operator; it only says modulo should not replace the first order-preserving TreeHeap fold. |

## Latent Plane Fold

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-PLANE-C01 | Language fold should be modeled first as latent placement and attraction over tokens and phrases; TreeHeap is a coordinate and partition system for computing over that placement, not the language law itself. | open theory | `latent_plane_fold.md`, 2026-06-30. This reframes Transformer attention as a dynamic relation field and TreeHeap as a binary/spatial partition over latent placement. No experiment has been run yet. | Reject or downgrade if real-language relation-layout probes show no stable neighborhoods for simple relations such as det-head, aux-verb, quant-head, modifier-head, or predicate-argument, or if TreeHeap partitions do not improve over random/linear partitions after a latent relation layout is established. |

## Controllable Fold Manifold

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-MANIFOLD-C01 | If TreeHeap fold is driven by kernel controls over a latent relation field, product-like structure should emerge as a measurable control surface: increasing relevant control variables should move output from noisy blocks toward stable target blocks on a toy relation task. | supported pilot | `s1_controllable_manifold_probe.py` on io, 2026-06-30. Four short sentence cases, 64 seeds, relation/order weight sweep. Low-control mean F1 `0.0828`; best mean F1 `0.8148`; diagonal gain `0.7319`; product cells `22`; pilot_pass=true. | Reject or downgrade if the sweep is non-controllable across seeds, if quality does not improve from low-control to high-control cells, if random/order-only controls match relation-conditioned controls, or if the same control surface disappears on real relation-layout probes. |

## Heap-State Relaxation

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-RELAX-C01 | A differentiable energy over the current TreeHeap state can generate gradients that relax `arr[i]` toward a lower-energy equilibrium while kernel parameters and address rules remain fixed. | supported pilot | `s1_heap_state_relaxation_probe.py` on io, 2026-06-30. `theta_updated=false`, `heap_state_updated=true`, `target_heap_used_in_loss=false`. Scalar `[2,1,3]` energy ratio `2.47e-31`; vector 7-node TreeHeap mean energy ratio `1.24e-13`, max ratio `3.69e-13`, mean centroid error drop `3.0393`, pass rate `1.0`. | Reject or downgrade if state-only updates cannot lower heap energy across random initial states, if equivalent improvement requires updating kernel parameters, if target heap labels are secretly used in the loss, or if the mechanism fails when connected to real relation fields and probabilistic collapse. |

## Kernel Parameter Learning

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-KERNEL-LEARN-C01 | A parameter TreeHeap `Theta` can learn a local subheap convolution rule from scalar loss and gradient, distinct from SPR-038's heap-state relaxation. | supported pilot | `s1_kernel_parameter_learning_probe.py` on io, 2026-07-01. Hidden scalar kernel `[1,1,1]`; learned theta `[0.9999999999999998,0.9999999999999998,1.0000000000000004]`; theta L2 error `5.44e-16`; TreeHeap test/OOD MSE `8.78e-31/8.93e-30`; wrong-address test MSE `5.9285`; matched-size flat-global test MSE `3.5601`; pilot_pass=true. | Reject or downgrade if `Theta` cannot recover hidden kernels beyond the clean scalar toy, if wrong-address baselines match it, if future proofs only move `H` while `Theta` stays fixed, or if matched flat baselines win without using address/path/subheap structure. |

## Mirror / Chiral Kernel Flip

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-KERNEL-MIRROR-C01 | TreeHeap local convolution is equivariant under mirror / chiral flip: `P_m K_theta(H) = K_{P_lr theta}(P_m H)`, where `P_m` mirrors heap addresses and `P_lr([root,left,right])=[root,right,left]`; scalar loss can learn this mirrored structural slot assignment. | supported pilot / medium reliability | `s1_mirror_kernel_symmetry_probe.py` on io, 2026-07-01. Asymmetric theta `[0.5,1.25,-0.75]`; flipped-kernel test max error `8.88e-16`; OOD max error `3.55e-15`; unflipped-kernel mean error `6.4372`; learned mirrored theta `[0.5000000000000002,-0.7499999999999998,1.2499999999999996]`; theta-mirror L2 error `5.44e-16`; left->original-right error `2.22e-16`; right->original-left error `4.44e-16`; learned test/OOD MSE `1.01e-30/9.76e-30`; pilot_pass=true; Runner audit: structure-assignment level, not rotation/3D-fold, not learned mirror trigger. | Reject or downgrade if mirror equivariance fails for deeper/vector kernels, if the unflipped kernel performs equally well on mirrored heaps, if learned mirrored kernels do not recover `[root,right,left]`, if the proof only works for symmetric left/right kernels, or if later writing promotes this result into a rotation/full-3D-fold/learned-trigger claim. |

## S1 Echo Entry Gate

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-ECHO-GATE-C01 | A controlled S1 echo loop can choose between separate identity/mirror read kernels and decode tokens. | downgraded / misdirected pilot | `s1_echo_entry_gate_probe.py` on io, 2026-07-01. It reached OOD exact `1.0000`, but the design selected output-specific read kernels instead of first canonicalizing mirror input back to echo state. Houming818 rejected this direction. | This claim is not the accepted S1 entry gate. It remains only as a negative design lesson: choosing separate output read kernels is weaker than inverse-gate canonicalization. |
| S1-ECHO-CANON-C01 | A controlled S1 echo loop can learn inverse canonicalization before token collapse: observed identity/mirror token leaves are mapped into one canonical echo state and decoded by one shared echo decoder. | supported numeric / mechanism-limited | `s1_echo_inverse_gate_probe.py` on io, 2026-07-01. Corrected task: target is canonical `[t0,t1,t2,t3]` for both identity and mirrored observations. OOD exact `1.0000`; inverse route argmax `1.0000`; identity inverse gate `0.999794`; mirror inverse gate `0.999784`; canonical state MSE `0.000988962`; no-inverse baseline OOD exact `0.218750`; pilot_pass=true. 2026-07-05 audit: the learned inverse route is a flat learnable route matrix, not a recursive TreeHeap path kernel. | Downgrade if canonical-state loss is removed and route/canonical state collapses, if a no-inverse or matched flat baseline solves the same canonicalization task, if routes do not align with identity/mirror addresses, or if later writing promotes this supervised transform-flag proof into natural-language trigger discovery, translation, or TreeHeap-specific routing. |

## Sentence-Level Flip Echo

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-ECHO-SENT-C01 | On real short English sentences, S1 echo can be measured as same-algebra flip perturbation/recovery: `WriteLeaves(sentence) -> Flip(root, full_depth) -> learned inverse route -> canonical state -> shared decoder`, with exact/token/edit metrics by sentence length and readable examples. | supported numeric / mechanism-limited | `s1_sentence_flip_echo_probe.py` on io, 2026-07-02. WMT17 English side, whitespace tokens, 20,000 samples, length 3-32, vocab 8192, train/test/OOD `16000/2000/2000`; perturbation is TreeHeap `Flip(root, full_depth)` on balanced TreeHeap leaves. Hard closure exact `1.0000`; learned inverse OOD exact/token/edit `0.9645/0.9978/0.9979`; no-inverse OOD exact `0.0000`; readable examples included in `README.md`; pilot_pass=true. 2026-07-05 audit: the perturbation is a TreeHeap flip, but the learned inverse route is a length-conditioned flat `L x L` route matrix. | Downgrade if hard TreeHeap flip closure is not exactly `1.0`, if perturbation is implemented as external array reverse, if readable examples are absent, if no-inverse or matched flat baselines reach similar exact recovery, if longer/variable local `Flip(node, depth)` tasks collapse, or if later writing claims this already proves recursive TreeHeap path-route learning. |
| S1-ECHO-LOCAL-FLIP-C01 | The same-algebra flip echo proof also works at realistic local subheap scale: only a contiguous sentence span is converted into a local TreeHeap and flipped by `Flip(span_root, full_depth)`, while the rest of the sentence remains unchanged; a learned inverse route can restore the canonical sentence through a fixed codebook decoder. | supported numeric / mechanism-limited | `s1_local_flip_echo_probe.py` on io, 2026-07-03. WMT17 English side, whitespace tokens, 20,000 samples, length 8-32, vocab 8192, span length 2-8, train/test/OOD `16000/2000/2000`. Hard local TreeHeap closure exact `1.0000`; learned local inverse OOD exact/token/edit `1.0000/1.0000/1.0000`; no-inverse baseline OOD exact/token/edit `0.0010/0.7698/0.7376`; all span lengths 2..8 and front/middle/back buckets exact `1.0000`; pilot_pass=true. 2026-07-05 audit: the inverse route is a span-length flat route matrix, not a learned stop/left/right recursive TreeHeap reader. | Downgrade if the perturbation is array slicing rather than TreeHeap `Flip(span_root, full_depth)`, if fixed codebook decoding is replaced by a target-leaking decoder, if no-inverse or matched flat baselines catch up, if the next version cannot learn/discover `node, depth` instead of receiving span start/length as metadata, or if later writing claims this already proves recursive TreeHeap path-route learning. |
| S1-RECURSIVE-ROUTE-C01 | S1 mirror recovery can be implemented as a real recursive TreeHeap route: start at `arr[1]`, repeatedly apply a local route kernel, choose `stop/left/right`, and read the reached leaf; this is distinct from a flat `L x L` route matrix. | supported pilot | `s1_recursive_treeheap_route_probe.py` on io, 2026-07-05. WMT-massive English side, 20,000 samples, heap max_len 32, train lengths 3..24, OOD lengths 25..32. Hard TreeHeap oracle OOD exact `1.0000`; learned recursive route OOD exact/token `1.0000/1.0000`; route action traces include actual `left/right/stop`; old length-indexed flat matrix OOD exact/token `0.0000/0.0097`; pilot_pass=true. | Downgrade if a flat shared route or matched pointer baseline solves the same unseen-length route task, if recursive action traces are absent, if the kernel stops using heap addresses, if target-position supervision is promoted into natural-language trigger discovery, or if the result is claimed as translation/semantic grounding. |
| S1-CONTENT-ROUTE-C01 | S1 TreeHeap route can be made content-aware: the route kernel reads `query`, `arr[i]`, `arr[2i]`, and `arr[2i+1]` content summaries instead of geometry-answer flags, then chooses `stop/left/right`. | supported pilot | `s1_content_treeheap_route_probe.py` on io, 2026-07-05. WMT-massive English side, 20,000 samples, vocab 1024, heap max_len 32, train lengths 3..24, OOD lengths 25..32. Train route steps `352110`, OOD route steps `44130`; dense feature memory estimate `6191.25 MB`; learned content route OOD step/route `0.9983/0.9902`; old length-indexed flat matrix OOD token/exact `0.0029/0.0000`; pilot_pass=true. | Downgrade if the kernel receives target-interval or left/right answer flags, if it stops reading heap content, if flat shared/pointer baselines match it, if repeated tokens break routing, if dense vocab summaries cannot be replaced by compact subheap embeddings, or if this is promoted into translation/semantic grounding/unsupervised span discovery. |
| S1-COMPACT-CONTENT-ROUTE-C01 | A compact subheap embedding should preserve the content-aware recursive TreeHeap route mechanism while avoiding dense vocab-count feature materialization. | open / mixed pilot; root-unfold drop-in rejected | Original 64D random-vector compact run reached OOD step/route `0.9973/0.9838` at `324.84 MB`; 128D did not improve route exact. The 2026-09-16 matched recheck used the new corpus-derived root-unfold coordinate with identical downstream data/model/seed: random OOD step/route `0.99710/0.98260`, root-unfold `0.89200/0.48199`. Evidence: `evidence/s1_root_unfold_embedding_dependency_recheck/`. | Directly summing probability coordinates loses token-presence evidence and is rejected. Reopen only with a preregistered coordinate-compatible composition operator, not by scaling this additive contract. |
| S1-SEMANTIC-PREFIX-C01 | A TreeHeap-like semantic prefix can support deductive transfer to unseen leaves: if a leaf inherits an internal semantic class and a predicate has learned to accept that class, the unseen predicate-leaf pair can be accepted without pair memorization. | supported toy | `s1_semantic_prefix_compression_probe.py` on io, 2026-07-07. Controlled ontology: `amoxicillin -> medicine -> consumable`, `rice/noodle/apple -> food -> consumable`, and `eat` accepts `consumable`. The pair `eat + amoxicillin` is held out. Pair memory test acc `0.4`; pair logistic `0.4`; token-additive `0.6`; semantic-prefix model train/test `1.0/1.0`. Key case: pair memory predicts `0`, semantic prefix predicts `1` with probability `0.7088`; pilot_pass=true. | Downgrade if the result depends on pair leakage, if token/pair baselines match under the same held-out leaves, if the prefix tree is not used in features, or if later writing promotes this supervised toy ontology into learned natural-language semantics, WMT translation, or unsupervised concept induction. |
| S1-ENCODER-OBS-C01 | TreeHeap semantic structure must be learned by an encoder-as-world-observer: the encoder should infer placement, fold, and prefix structure from compressibility signals rather than receive semantic labels by philosophical assumption. | supported pilot | `s1_encoder_minimal_observer_probe.py` on io, 2026-07-10, evidence `ara/s1-echo/evidence/s1_encoder_minimal_observer_probe_026/`. Minimal gate uses only `L_context + 0.1 * L_echo`, learnable `Theta_place` and `Theta_compose`, and a shuffled-corpus control. Across 24 structured/shuffled comparisons, structured minus shuffled: cluster_purity `+0.2616`, pairwise_f1 `+0.3720`, heldout_top3 `+0.3079`, heldout_mrr `+0.1827`, full_context_cell_acc `+0.2446`. | Reject or redesign if no differentiable encoder can induce stable prefix/subheap structure from unlabeled co-occurrence, if shuffled corpora produce the same structure, if flat baselines match all held-out transfer metrics, or if future proofs depend on hand-provided food/medicine labels while claiming unsupervised induction. This pilot does not prove WMT semantics or sentence generation. |
| S1-ANNEAL-SPACE-C01 | TreeHeap FOLD/UNFOLD can derive non-random token coordinates directly from observed token-context probability laws, without a randomly initialized trainable token embedding: UNFOLD assigns soft child responsibilities, FOLD updates child prototypes, and deterministic cooling turns route probabilities into a hierarchical coordinate. | supported controlled pilot | `s1_annealed_fold_unfold_token_space.py` on io, task 446, 2026-09-16; evidence `evidence/s1_annealed_fold_unfold_token_space/formal_seed19001/`. Across 24 seeds, structured/shuffled/random-route purity `1.0000/0.3991/0.3906`, pairwise-F1 `0.7438/0.0740/0.0850`, held-out context NLL `2.7745/8.6505/3.6886`, structured route stability `0.7094` vs shuffled `0.2296`, leaf utilization `0.9948`, occupancy entropy `0.9441`, and FOLD conservation max-abs mean `1.02e-16`. All nine preregistered gates passed. | This establishes only a controlled existence result. Reject or redesign for natural language if real-corpus structure does not exceed frequency-, shuffle-, flat-cluster-, and random-route controls; if category-pure leaves remain fragmented and cannot support useful multiscale readout; or if generation requires reintroducing an unconstrained random embedding. It does not yet prove WMT semantics, sentence generation, or TreeHeap superiority. |
| S1-ANNEAL-SPACE-REAL-C01 | Real WMT token-context observations contain enough non-frequency structure for deterministic TreeHeap FOLD/UNFOLD annealing to produce stable hierarchical token coordinates without a trainable token embedding. | supported real-corpus pilot / topology not superior / one-seed occupancy warning | `s1_real_corpus_annealed_token_space.py` on io task 449, 2026-09-16; evidence `evidence/s1_real_corpus_annealed_token_space/formal_200k_seed19101/`. WMT massive English-side: 200K lines, 4.283M tokens, 512 targets, 1,024 contexts, 6.600M train and 0.735M held-out pairs, 8 bootstrap seeds. Mean NLL TreeHeap/frequency-shuffle/random/flat/SGNS/global `5.3590/5.8206/5.4610/5.3626/5.2032/5.5698`; stability TreeHeap/shuffle/random/flat `0.3510/0.0858/0.0312/0.5919`; TreeHeap/SGNS neighbor overlap `0.1715` vs random/SGNS `0.0201`; mean utilization/entropy `0.9141/0.7714`; conservation max `1.11e-16`. All aggregate preregistered gates passed. | The claim is corpus structure, not TreeHeap superiority. Flat K-means is essentially tied on NLL and more stable; SGNS is better on NLL and qualitative neighborhoods. Seed 19105 partially collapsed (`utilization=0.71875`, entropy `0.5093`), so split robustness remains open. Reject broader claims if this does not transfer to larger vocabularies, context-conditioned polysemy, bilingual alignment, or decoder readout. |
| S1-TH-BACKGROUND-C01 | Fixed TreeHeap landing coordinates built only from long-run real-corpus token-context statistics preserve measurable background association without access to the current sentence. | supported BG2 point estimate / frequency-margin uncertainty / soft annealing collapse open | Corrected io task 456, evidence `evidence/s1_treeheap_background_landmarks/formal_r1_200k_seed19201/`: WMT 200K English lines, 8,192 targets, 4,096 contexts, depth 10. Tree/random/global NLL `6.4483/6.6039/6.7758`; SimLex rho on 345 pairs Tree/random/frequency/Hellinger `0.1797/0.0210/0.1236/0.0483`. Post-hoc bootstrap Tree-minus-random 95% interval `0.0064..0.3054`, Tree-minus-frequency `-0.0979..0.2071`. Task 452 remains failed implementation evidence. | BG2 gates pass as point estimates, but the frequency-margin interval crosses zero and SGNS did not form a valid positive ruler. Three seeds required `934/929/920` forced splits, so current soft annealing is not supported. This does not test facts, QA, polysemy, composition, or generation. |
| S1-TH-EMBED-FP-C01 | One embedding table and one shared TreeHeap can form a differentiable fixed-point loop in which repeated token falls are evaluated by fixed corpus pairs and update both parameter bodies. | mechanism supported; root coordinate improves pair ordering but downstream hierarchy collapses | Original 100K/4,096-token formal tasks 460--467 showed no fixed-seed advantage over embedding-only. In the matched 20K/1,024-token recheck, random TreeHeap pair accuracy was `0.62410`; root-unfold initialization reached `0.64350` versus its embedding-only `0.62320`. However leaf use collapsed from `35/64` to `1/64`, LCP margin from `0.14980` to `0`, even though the input coordinate used `31/32` dimensions with entropy `0.93336`. Evidence: `evidence/s1_root_unfold_embedding_dependency_recheck/`. | Pair ordering contains a positive signal, but pair-NCE does not preserve hierarchical routing. Do not call the accuracy gain a TreeHeap route success; require coordinate-compatible route preservation before scaling. |
| S1-TH-ROUTE-INFO-C01 | Minimizing conditional branch entropy while preserving marginal branch entropy can turn the near-0.5 TreeHeap router into confident token-dependent hierarchical routes without destroying fixed-seed pair ordering. | rejected under tested scalar objective | Tasks 469--470 at weights `0.05/0.20` changed minimum branch entropy by less than `1e-5` bit. Calibrated tasks 473--474 at weights `256/1024` reduced entropy but degraded fixed-seed pair accuracy and collapsed hard utilization to `0.125/0.03125`. | The tested scalar information penalty cannot satisfy sharpening, quality, and utilization together. Preserve the negative record; do not scale this exact intervention. A capacity-constrained successor is tracked separately. |
| S1-BALANCED-CAPACITY-C01 | Exact subtree capacities can guarantee uniform landing and mutual exclusion, while corpus-derived token-context probability distances learn a semantic arrangement without NCE or random embeddings. | supported real-corpus capacity/arrangement mechanism through 1024 targets | io tasks 476--478, WMT English-side ladder: 50K/256, 200K/512, 500K/1024 with four tokens per leaf. All runs kept exact capacity, utilization/entropy `1.0/1.0`, finite conservation, lower held-out NLL than balanced random/frequency, and higher held-out neighbor LCP. Semantic neighbor LCP `2.02214/2.45964/2.79785`; strongest-control values `1.28255/1.25065/1.27572`. Evidence: `evidence/s1_balanced_capacity_semantic_tree/`. | This supports exclusion plus arrangement, not decoder training or generation. Reject broader claims if differentiable updates cannot preserve capacity, if new-token insertion destabilizes old routes, or if route prefixes do not improve downstream readout. |
| S1-BALANCED-CAPACITY-TRAIN-C01 | Shared leaf context distributions can be optimized by held-in context cross entropy while Sinkhorn projection preserves equal token-to-leaf mass, without NCE or a trainable token embedding. | rejected for zero-sharpening discrete readout | io task 483: train NLL `4.89265 -> 4.77961`, row/column errors `3.06e-5/1.19e-6`, exact leaf capacity `4..4`, neighbor LCP `2.35026`; but soft/hard held-out NLL `4.78887/5.61469`, so hard readout failed frozen/random gates. Evidence: `evidence/s1_differentiable_balanced_capacity/formal_100k_v256_seed19411/`. | The exact objective learns a multi-leaf mixture rather than a single-leaf code. Do not call soft NLL a discrete TreeHeap success. Preserve capacity and test preregistered conditional route-entropy pressure separately. |
| S1-BALANCED-CAPACITY-SHARP-C01 | With equal Sinkhorn column mass already enforced, conditional route-entropy pressure can sharpen each token to a near-discrete leaf without marginal collapse and close the soft-to-hard readout gap. | rejected for weights 0..1 / capacity exclusion supported | Tasks 484--487: balanced normalized entropy `0.8730/0.8659/0.8539/0.8367`, top-1 mass `0.1581/0.1644/0.1745/0.1846`, hard-soft NLL gap `0.8258/0.8221/0.8635/0.8729`; every balanced leaf stayed exactly `4..4`. At weight `0.05`, the matched unconstrained arm collapsed to occupancy `0..189`. | No tested weight reached the registered sharpness/readout gates. This range is closed. Larger weights require preregistered scale selection from held-in step-0 gradient norms, not held-out quality. |
| S1-BALANCED-CAPACITY-CALSHARP-C01 | Entropy weights calibrated from held-in step-0 gradient norms can reveal whether capacity-safe assignments admit a near-discrete regime with useful hard readout. | rejected / no discrete regime at weights 4..64 | Tasks 489--491: normalized entropy `0.8285/0.8259/0.8253`, top-1 mass `0.1869/0.1863/0.1856`, hard-soft NLL gap `0.9266/0.9344/0.8881`; capacity remained exactly `4..4`. | Constant entropy pressure degraded context quality without meaningful sharpening. Do not extend this weight axis. Put the discrete capacity protocol in the forward path and test it separately. |
| S1-BALANCED-CAPACITY-HARD-C01 | Exact equal-capacity one-hot assignment in the forward path, with straight-through soft Sinkhorn gradients, can train a discrete TreeHeap readout without NCE or token embeddings. | supported 256-token real-corpus smoke | Tasks 492--493: matched soft/hard-forward hard NLL `5.51873/4.77457`; frozen/random `4.77779/4.85159`; hard train NLL `4.81023 -> 4.75460`; capacity `4..4`; row error `9.42e-6`; neighbor LCP hard/random/frequency `2.30339/0.99870/1.15234`. All gates passed. | This proves a 256-token mechanism, not scale or generation. Reject generalization if the same hard protocol loses finite gradients, exact capacity, NLL margins, or topology at 512/1024 targets. |
| S1-BALANCED-CAPACITY-HARD-SCALE-C01 | The supported straight-through hard-capacity protocol retains trainability, exact exclusion, held-out context quality, and semantic topology as vocabulary and context scales increase. | supported through 1024 targets | Tasks 494--495: 512/1024 target hard NLL `5.25649/5.70199`, frozen `5.26116/5.70540`, random `5.32978/5.77995`; train decreases `0.07070/0.07902`; neighbor LCP `2.48307/2.82096`; exact occupancy `4..4`; finite gradients and mass gates passed. Evidence: `evidence/s1_balanced_capacity_hard_protocol_scale/`. | This supports token-context hard readout scaling only. Do not infer sentence generation, bilingual translation, polysemy, or online insertion. Reopen if another fixed corpus/scale fails the same gates. |
| S1-ROOT-UNFOLD-EMBED-C01 | Unit root mass, conditioned only by fixed corpus observations, can be recursively split by shared TreeHeap node gates into a token-dependent leaf vector that acts as a derived embedding; hard selection can train the gates without a token lookup or direct token-to-leaf parameter. | supported through 256 targets | Io tasks 497--498. At 128/256 targets, capacity-selected final NLL `4.36042/4.87234`, global `4.46868/5.02004`, shuffled-input `4.59844/5.29377`; LCP `1.70833/2.06120` vs random `0.84115/0.94010`; exact occupancy `16..16`; local argmax used every leaf at `10..24/12..21`; conservation below `1.8e-7`; no trainable token parameters. Evidence: `evidence/s1_root_unfold_token_embedding/`. | This supports a token-context embedding mechanism, not separation from an identical scalar alone. Context statistics are the token-dependent condition. It does not prove sentence decoding, polysemy, generation, or translation. Reopen if another corpus or larger vocabulary loses conservation, input causality, topology, or full local-argmax leaf use. |
| S1-ROOT-UNFOLD-DOWNSTREAM-C01 | The corpus-derived root-unfold coordinate may repair earlier S1 probes that depended on random token coordinates. | mixed: pair information supported; direct composition and route repair rejected | Io tasks 501--504. Compact route random/root-unfold OOD exact `0.98260/0.48199`. Fixed-point random/root TreeHeap pair accuracy `0.62410/0.64350`, with root embedding-only `0.62320`; however root downstream leaf use was `1/64` and LCP margin `0`. The input root coordinate itself used `31/32` leaves with entropy `0.93336`, locating the collapse downstream. Evidence: `evidence/s1_root_unfold_embedding_dependency_recheck/`. | Reject direct additive subheap composition and pair-NCE-only hierarchical routing. Reopen with an explicit coordinate-compatible composition law and route-preservation objective. |
| S1-ROOT-UNFOLD-BAYES-C01 | A root-unfold token coordinate can update a posterior into the next-token prior, while a learned leaf transition supplies sequence order. | rejected for soft outer-product transition / static Bayes order-invariance confirmed | Io tasks 506--507, 20K WMT lines, 64 tokens, 8 leaves, seed `19601`. NLL unigram/additive/static/filter/shuffled `3.448774/3.448722/3.448619/3.448724/3.448758`; reverse JS static/filter `1.16e-17/2.63e-7`. Token route Dobrushin `0.430068`, but transition only `0.007850`, so transition nearly resets the state. Evidence: `evidence/s1_root_unfold_bayesian_sequence_filter/`. | Do not scale the tested transition estimator. Reopen only with a preregistered directional conditional transition or explicit position/action state that exceeds order and next-token gates. |
| S1-BPE-FALL-C01 | One inherited TreeHeap can install BPE-style units in the order base, reduplication, compound, short phrase, and long phrase while replay preserves old routes and merged units remain topologically related to their children. | mixed / curriculum and child affinity supported / uniform branching gate failed | Io tasks 508--513. Formal scale: 632 controlled units, 38 contexts, 32 leaves, seeds `19801..19805`. Mean final NLL replay/new-only/all-at-once `3.139444/3.369956/3.137172`. Replay drift beat new-only in `5/5`; child JS and LCP beat random in `5/5`. Final used leaves were `20/22/25/23/21`, mean utilization `0.69375`, so only one seed met the 75% gate. Evidence: `evidence/s1_progressive_bpe_treeheap_fall_b01/`. | This supports controlled progressive installation, not automatic BPE merge discovery or language generation. The full claim remains unpassed until branching capacity is explained and preregistered. Do not erase the four-seed utilization failure by changing the threshold post hoc. |
| S1-NIO-BPE-FALL-C01 | On full released NIO text, one inherited TreeHeap can install atomic-to-long BPE units progressively; replay should preserve old routes, retain held-out context likelihood, and place merged units near their registered children. | mixed / replay curriculum supported / complete topology claim unsupported | Io tasks `514--515`, seed `19901`. Full task `515` scanned exactly 15,045,122 records twice, selected 2,758 units after closure, and passed all mechanical gates. Test NLL replay/new-only/all-at-once `5.143084/6.232678/5.175296`; replay/new-only drift `0.420100/1.493376`; leaf use 61/64. Child LCP beat random `2.0306/1.4507`, but child JS was worse `0.4760/0.4087`, and largest leaf `10.33%` missed the `10%` gate. Evidence: `evidence/s1_nio_progressive_bpe_treeheap_fall_b02/formal_full_seed19901/`. | Do not promote lower NLL and route stability into learned composition semantics. The complete claim requires both registered child-affinity metrics and branching gates. Reopen with a mechanism that adds parent-child distributional attraction without erasing replay stability, under a new preregistration. |
| S1-SELF-VIEW-C01 | Independent unlabeled corpus views can optimize TreeHeap placement: cross-view context prediction plus tree-distance stability should improve a sealed third-view prediction while preserving non-collapsed routes. | supported one-seed smoke / unseen-view geometric invariance open | Corrected io task `518`, seed `20001`, 20K records per NIO source. A/B/C had `19.05M/18.92M/18.62M` context pairs and 950 common active units. Sealed-C NLL own/cross/stable `4.612935/4.612799/4.599779`; A-B TreeW cross/stable `0.036422/0.010580`; stable unshuffled/shuffled NLL `4.604628/6.187698`; 16/16 leaves used, largest `13.79%`. All registered gates passed. Mean A/B-to-C TreeW worsened `0.035434 -> 0.038880`. Evidence: `evidence/s1_self_supervised_treeheap_views_a01/`. | Replicate across seeds and scale under a new preregistration. Do not claim human lexical semantics or view-invariant geometry unless external labels remain unused during training and unseen-view route agreement also improves. Task `517` is superseded due C-dependent support selection, although values reproduced after correction. |
| S1-HASH-ECHO-APP-C01 | A frozen 16-leaf self-supervised TreeHeap probability route can be inverted by one shared linear READ to echo the same token on a sealed corpus view. | rejected for linear READ / local codebook positive | Io task `520`, seed `20001`, 950 units. Linear C top-1/top-5/top-10 `0.3021/0.6368/0.7747`, below registered gates; A/B centroid codebook `0.5905/0.8484/0.9158`; shuffled top-1 `0.0021`; hard-leaf identity ceiling `0.01684`; READ CE `6.87264 -> 3.38980`; frozen background hash preserved. Evidence: `evidence/s1_same_language_hash_echo_a01/`. | Do not call this closed hash echo. The route contains recoverable identity, but the inverse is nonlinear or locally crowded. Reopen only with a preregistered decoder-capacity ladder, dimensional ladder, or route-separation objective; retain the failed linear result. |
| S1-SEM-NEIGHBOR-C01 | Without lexical labels or exact echo, nearby TreeHeap coordinates should retrieve alternative tokens whose A/B contexts predict a query token's sealed-C context better than frequency and matched-dimensional random controls. | unsupported / functional neighborhood and data-stability trends exist but are not TreeHeap-specific | Tasks `522--524`, seed `20001`. At 20K/100K/500K records per source, TreeHeap top-1 NLL was `4.715166/4.703524/4.711487`; TreeHeap-minus-random was `+0.065642/+0.059217/+0.052193`; TreeHeap-minus-raw was `+0.155553/+0.168199/+0.160817`; A/B neighbor Jaccard was `0.728951/0.829706/0.854533`. Task `526` found affine rank `944`, probability/sqrt effective rank `73.622/25.840`, and only `0.792/0.340` percentage-point explained-energy gain from dimension 15 to 16. Frequency controls remained much worse, but TreeHeap failed random-16 and raw-context gates at every scale. Evidence: `evidence/s1_semantic_neighborhood_read_a01/`, `evidence/s1_semantic_neighborhood_scale_a02/`, and `evidence/s1_semantic_context_rank_a03/`. | Do not label readable neighbors as TreeHeap semantics while PCA/random projections match or beat them. More data or merely restoring the sixteenth scale degree is not a sufficient repair. Reopen with the frozen 945-token list and theoretically separated 32/64/128 capacity points or a new route geometry under the same sealed-C controls. |
| S1-PRIVATE-CODEC-C01 | A parameter TreeHeap forest can act as a private codec: scalar loss writes query-answer regularities into separate parameter heads, and those heads can compose serially on held-out intermediate buckets. | supported pilot | `s1_private_codec_forest_probe.py` on io, 2026-07-10. Toy vocab of 8 items; source heads learn `food`, `rice_apple`, and `noodle_mango` buckets; fruit-filter head is applied to held-out source outputs without direct composition loss. Held-out serial mean CE `0.2312`; constant baseline mean CE `0.7140`; untrained mean CE `2.0131`; all held-out supports correct; `arr[i]` moved by gradient; pilot_pass=true. | Reject or downgrade if `Q` contains the answer, if the held-out serial composition is directly trained, if constant/untrained baselines match it, if gradients do not move parameter TreeHeap `arr[i]`, or if the result is promoted into natural-language semantics/WMT evidence. |
| S1-MASK-KERNEL-C01 | A TreeHeap mask kernel can convolve over a masked string / masked TreeHeap state and output a probability bucket of structurally plausible fillers, rather than only reconstructing an observed token. | weak positive / baseline-contested | `s1_mask_kernel_structure_extraction_probe.py` on io, 2026-07-10. Controlled masked corpus, gold bucket labels hidden during training. TreeHeap held-out MRR/top5/purity/entropy `0.2833/1.0000/0.8667/0.6998`; pair memory `0.1200/0.0000/0.4000`; shuffled TreeHeap `0.2532/0.6667/0.4667`; flat seq MLP `0.1976/0.5000/0.6000`; BoW MLP matched TreeHeap at `0.2833/1.0000/0.8667`. Decision: weak positive, not TreeHeap-specific advantage. | Reject or downgrade if shuffled corpus matches TreeHeap, if pair memory matches held-out rank, if top-k candidates do not form the expected structure bucket, if output always collapses to one token, or if BoW/flat baselines dominate under the same budget. Upgrade only when the dataset requires substructure/path/local span information that BoW cannot match. |
| S1-SEM-HUFF-C01 | Former S1 placement for the semantic Huffman hypothesis. This has been reframed as the S3 generation claim `S3-SEM-HUFF-GEN-C01` because echo constrains the technical search too tightly. | moved / superseded by S3 | See `ara/s3-generation/logic/semantic_huffman_generation.md`, 2026-07-10. The S1 document remains only as historical design context. | Do not run new proofs under this S1 claim. Use `S3-SEM-HUFF-GEN-C01` for future semantic-Huffman encoder/decoder/generation experiments. |

## WMT Canonical Echo

| ID | Claim | Status | Evidence | Falsification |
|----|-------|--------|----------|---------------|
| S1-CANON-WMT-C01 | S1 echo should learn a low-entropy canonical TreeHeap-style compose state for WMT parallel surface forms: true English/Chinese pairs should map closer than mismatched pairs while each side remains echo-readable. | weak positive / small TreeHeap-style advantage | `s1_wmt_canonical_echo_probe.py` on io, 2026-07-03. WMT17 `train.zh-en`, 50,000 pairs, train/test/OOD `40000/5000/5000`, max eval 2,000, max_len 48, dim 128, epochs 5. TreeHeap OOD positive/negative distance `0.3458/0.9929`, margin `0.6472`, retrieval@1/@5 `0.6300/0.8195`, entropy `4.0443`, EN/ZH echo token `1.0000/0.9981`. BoW OOD margin `0.5939`, retrieval@1/@5 `0.6285/0.8085`, entropy `4.3442`. Untrained TreeHeap margin `0.0030`, retrieval@1 `0.0010`. 2026-07-05 audit: this model uses balanced binary compose plus path embeddings at leaves, not recursive path-route learning. Full streaming queue (`s1_wmt_streaming_full_queue`) is only a GPU/data stability smoke; its last losses were LSTM `0.5158`, Transformer `0.6026`, BoW `0.6075`, TreeHeap `0.6209`, so it must not be used as TreeHeap advantage evidence. | Downgrade if BoW or matched sequence/Transformer baselines match or beat TreeHeap across margin, entropy, and retrieval; if root canonical state cannot be separated from leaf echo memory; if retrieval collapses on larger candidate pools or longer/noisier WMT; or if the result is promoted into BLEU, semantic grounding, path-route learning, or S2 decoding evidence. |

## Architecture Position

Current S1 conclusion:

SPR Echo has proved capacity, order sensitivity, and near-lossless self-mapping. Current token-only S1 routing has failed the first polysemy falsification, so it should be treated as a high-capacity identity/path hash. A controlled context proof now supports the S1b interface, but only as a mechanism proof. The 2026-06-25 shallow sentence pilot adds the first post-M0 S1 bridge: real-word short sentences can be written into shallow TreeHeap slots and queried with OOD lexical copy. The first frozen-embedding world-coordinate probe is a negative result: simple vector addition is already a strong compound baseline, while the current unconstrained TreeHeap prob vector plus overfits train and fails OOD. The local-corpus SGNS probe partially repairs this: once the coordinate system is trained from local co-occurrence and the TreeHeap encoder is structurally constrained, TreeHeap beats `vector_add` on OOD cosine and approaches concat MLP, but top1 retrieval is not solved. The WMT echo probe moves from curated/local corpus to real WMT SentencePiece data: a structured TreeHeap kernel strongly beats BoW and flat seq MLP on short-sequence OOD echo with far fewer parameters. The explicit echo encoder/decoder proof now pins down the hard contract: ordered leaf write, internal summary compose, path-addressed leaf/subheap read, and full sequence decode close exactly on WMT short BPE without learned parameters. The multi-kernel perturbation probe adds a more cautious result: gates and ablations show that structural tasks can induce kernel differentiation, but current root-bottleneck reconstruction accuracy is too low to claim a solved multi-kernel learner. SPR-032 removes the root bottleneck for read by using a probabilistic `stop/left/right` kernel from `arr[1]`: route collapse and leaf read are solved in the pilot, but arbitrary internal checksum summaries remain weak. SPR-034 repairs the framing by replacing arbitrary checksum with algebraically natural internal targets. Routed internal-node readout is strongly better than the root bottleneck on length, first/last token, and prefix targets. SPR-035 adds a pure ordered-fold control: preserving linear leaf order through TreeHeap path/address is necessary for natural subheap readout, while bag/global collapse and early modulo/cyclic folding lose locality. SPR-036 reframes the larger theory: language fold should be discovered as latent placement/attraction in a relation field first; TreeHeap is then a coordinate and partition system for computing over that field. SPR-037 adds a product bridge: kernel controls over a toy relation field form a measurable fold-quality surface, moving from noisy blocks toward stable blocks. SPR-038 supports Houming818's state-gradient hypothesis: fixed TreeHeap rules can generate gradients over `arr[i]` and relax heap state without updating kernel parameters. Residue/mod remains a separate folding hypothesis, not the S1 readout gate. SPR-041 corrects the entry gate: mirror should be inverted into canonical echo state before shared decoding. S1-ECHO-SENT-C01 adds the missing readable sentence proof: on 20k real WMT English short sentences, same-algebra TreeHeap full-root flip echo reaches OOD exact/token/edit `0.9645/0.9978/0.9979`, with examples showing observed flipped sentences restored to target sentences. S1-ECHO-LOCAL-FLIP-C01 repairs the main realism objection: local span subheaps of length 2..8 can be flipped by the same TreeHeap algebra and restored exactly on OOD when span start/length are given. S1-CANON-WMT-C01 then reframes S1 correctly: the goal is not random repair, but a WMT-scale canonical state where English and Chinese surface forms for the same pair move closer while both sides remain echo-readable. The first 50k-pair probe is a weak positive, with only a small TreeHeap advantage over BoW; the next gate is stronger sequence baselines and separating root canonical meaning from leaf echo memory.
# S1-READ-NONLINEAR-C01 / S1-READ-RECURSIVE-C02

Result: unsupported at the registered 20K smoke. Nonlinear READ improved
training fit but not unseen-token sealed-C NLL. Matched MLP was `+0.060456`
worse than linear; recursive multiplication was `+0.128975` worse than linear
and `+0.068520` worse than matched MLP. Recursive multiplication expands
fitting capacity, but transferable recursive geometry is not supported.
Evidence: `../evidence/s1_recursive_nonlinear_read_a04/`.

## S1-READ-NONLINEAR-R1-C01 / S1-READ-RECURSIVE-R1-C02

Formal result: primary claims unsupported; structural-use controls supported.
On exact A03 945-token, 500K/source material with common step-0 and matched
parameters, final unseen-C NLL was linear/MLP/recursive
`4.885752/4.943969/4.986455`. Recursive product removal and route permutation
caused `+0.418981/+3.671601` damage, showing active ordered multiplicative
computation without transferable gain. Evidence:
`../evidence/s1_recursive_nonlinear_read_a04_r1/`.
## S1 resolution-capacity ladder (A05; formal 2026-09-18)

`S1-RES-CAP-A05-C01/C02` are supported under the registered fixed budget.
Final unseen-C NLL at `16/32/64/128` leaves was
`4.872615/4.868270/4.838967/4.832660`: all adjacent gains were positive and
the total 16-to-128 gain was `0.039955`, above the `0.02` gate. The result is
modest and mostly concentrated at 32-to-64; final JS favored 64 over 128.

`S1-LEVEL-REDUNDANCY-A05-C03` is supported structurally. Internal levels were
reconstructed from leaves within `2.3842e-7`; observed affine ranks were
`15/31/63/127`. Thus recursive level materialization does not add independent
state, while increasing actual leaf count does. Evidence:
`../evidence/s1_treeheap_resolution_capacity_a05/formal_500k_seed20001/`.

Scope correction: A03--A05 concern token-context installation and its
background reconstruction head. They do not measure sentence-encoder,
seq2seq-protocol, translation, or product-decoder capacity. Architecture
contract: `embedding_encoder_decoder_contract_a06.md`.

## S1 spectral context embedding (A07; formal 2026-09-18)

`S1-SPECTRAL-EMBED-A07-C01` is supported: final GFT-low gains over matched
random projection were `0.323493/0.232344/0.270990` NLL at dimensions
`16/32/64`. `S1-SPECTRAL-EMBED-A07-C02` is unsupported: GFT-low beat PCA by
only `0.005584` at 16 dimensions and lost by `0.039961/0.080240` at 32/64.
Graph spectrum is a meaningful deterministic token-coordinate basis, but low
frequency alone is not a superior compression rule. This does not imply
sentence encoding or generation. Evidence:
`../evidence/s1_spectral_context_embedding_a07/formal_d16_32_64_seed20001/`.

## S1 frequency-seeded falling field (A08; exploratory 2026-09-18)

The stability mechanism is supported as an exploratory observation, while the
predictive-default hypothesis is unsupported. Io tasks `537--539` evaluated a
60-arm 500K/source surface over the locked 945-token corpus. In all `12/12`
matched `(leaves, candidate)` groups, descending-frequency installation
reduced early-seed route drift relative to the corresponding three-seed random
mean (`0.051704` vs `0.109069`, paired mean delta `-0.0574`). However, descending
ordering had worse sealed-C NLL in `8/12` groups and a mean paired NLL delta of
`+0.2346`; mean leaf utilization was `0.0564` lower. It is retained as a
stability control, not promoted to the default constructor. Since the sweep
was exploratory and inspected sealed C, confirmatory use requires a new sealed
split. Evidence: `../evidence/s1_frequency_seeded_falling_embedding_a08/`;
design and full interpretation: `frequency_seeded_falling_embedding_a08.md`.

## S1 depth-scheduled falling installer (A09; exploratory 2026-09-19)

Depth direction affects the fixed token-context embedding installer. Io tasks
`540--541` tested 48 formal arms at 500K/source. A reversed schedule with high
coarse JS temperature and increasing fine-depth capacity pressure achieved
mean NLL/utilization `5.161707/0.746094`, versus uniform routing
`5.266609/0.609375`; mean seed drift increased from `0.035811` to `0.065390`.
The negative-control direction therefore became the strongest exploratory
candidate. Deepest-level imbalance improved consistently, but 64-leaf
descending utilization remained only `0.328125`, showing that fine pressure
cannot recover subtrees starved at a coarse split. This claim concerns token
embedding address allocation only. It provides no evidence for sentence FOLD
or READ and does not repair moving coordinates, mixed mass units, or missing
within-leaf residuals. Evidence:
`../evidence/s1_depth_scheduled_falling_embedding_a09/`; design:
`depth_scheduled_falling_embedding_a09.md`.

## S1 falling-tree node feature audit (A10; formal 2026-09-20)

`S1-FALL-FEATURE-A10-C01` is supported: the frozen best A09 tree contains
nontrivial, inspectable numerical discriminants at internal nodes. Io tasks
`542--543` exactly reconstructed the 945-token, 500K/source arm with NLL
`4.992762973593261`, leaf utilization `0.90625`, and matching target-id hash.
The root child prototypes have JS `0.5714` and visibly separate Chinese from
Latin/English material. Mean child JS decreases by depth to approximately
`0.57/0.30/0.21/0.05/0.04`.

`S1-FALL-SEMANTIC-A10-C02` remains open. The dominant audited features are
language/script, numerals, punctuation, subword morphology and probable
source/register effects. A few lower nodes look topical, but one selected
seed without nuisance-controlled material cannot establish a semantic
ontology or progressively semantic resolution. Evidence:
`../evidence/s1_depth_feature_audit_a10/formal_500k_best_arm/`; design:
`depth_feature_audit_a10.md`.
## S1 trainable-router usability gate (A17; preregistered)

`S1-TRAINABLE-ROUTER-A17-C01` asks only whether a differentiable probability-
residual TreeHeap router can receive useful gradients, change its hard paths
without collapse, freeze/reload exactly, and preserve A16 Bayesian READ
usability relative to its A14 initializer. Passing is an engineering handoff
gate, not evidence of a globally optimal F or downstream generation quality.
Design: `../logic/trainable_router_usability_gate_a17.md`.

Smoke result: **unsupported as a complete usability gate**. Task `607` proved
finite nonzero gradients, `470/512` changed paths, `0.9375` leaf utilization,
and exact reload, but matched A16 D5 NLL/top-1 regressed by
`+0.070362/-0.0175`, beyond both registered allowances. This supports the
mechanical trainability subclaim and rejects probability-row reconstruction as
a sufficient application surrogate. Evidence:
`../evidence/s1_trainable_router_gate_a17/smoke_seed20261004/`.
## S1 READ-coupled router gate (A18; preregistered)

`S1-READ-COUPLED-ROUTER-A18-C01` asks whether masked-token Bayesian READ loss
can propagate through a differentiable probability field into router axes and
thresholds, then freeze into a noncollapsed checkpoint that preserves A16
quality on an untouched WMT region. This is a serial-gradient usability claim,
not an optimal-F, Decoder, translation, or generation claim. Design:
`../logic/read_coupled_router_gate_a18.md`.

Smoke result: **unsupported**. Task `608` reduced training READ NLL from
`4.906687` to `4.672743` with finite gradients, noncollapsed paths, and exact
reload, but untouched-region hard D5 NLL/top-1 regressed by
`+0.124228/-0.0185`. The result rejects the current soft-train/hard-export
handoff, not serial gradients in general. Evidence:
`../evidence/s1_read_coupled_router_a18/smoke_seed20261005/`.

Task `609` adds a supported narrower mechanism result. With zero further
training, A18 soft unseen NLL was `4.758578`, improving over A14 soft
`4.955857` and slightly beating A14 hard `4.775107`; the A18 hard checkpoint
was `4.899335`. READ-to-router gradients therefore improved the unseen
continuous field, while abrupt threshold hardening caused the registered
handoff failure. This authorizes a soft usability gate, not a claim that hard
routing or an optimal F is solved.

## S1 autoregressive pair-background read (P05; completed)

`S1-PAIR-AUTOREGRESSIVE-P05-C01` asks whether 20,000 ordered-pair falls improve
held-out `BOS -> token_a -> token_b -> EOS` generation by one recurrent Decoder
and one shared vocabulary softmax. This corrects P04, which measured one class
from a finite pair codebook rather than continuous token generation.

Task `622` supports sequential readability and input causality, but **does not
support the registered background-growth benefit**. Final full-state prefix
pair exact was `0.5303`, including `0.3234` on 3,927 unseen exact pair
combinations, versus route-only `0.1757`, shuffled-state `0.0012`, and
zero-state `0.0000`. EOS hit was `1.0`, cap rate `0`, and median length `2`.
However, seed-to-final prefix exact changed only `+0.0006`, while second-token
accuracy conditioned on a correct first token changed `-0.00135`; P2 failed.
The complete pair state is readable by an autoregressive Decoder, but the
current online background update did not materially create or improve that
ability. Design: `autoregressive_pair_background_p05.md`; evidence:
`../evidence/s1_autoregressive_pair_background_p05/formal_20k_seed20260927/`.

## S1 single-token conditional recursion audit (P06; completed)

`S1-SINGLE-TOKEN-CONDITIONAL-RECURSION-P06-C01` asks whether individually falling
tokens expose a real 2-to-3 conditional relation before any TreeHeap storage claim is
made. Task `624` used 163,025 training and 15,980 held-out trigram events. Test NLL for
unigram/bigram/trigram was `5.46519/4.24809/4.12733`; the registered 2-to-3 gain was
`0.12076` nat/token with bootstrap interval `0.11228..0.12936`. Shuffling the first
token worsened NLL by `0.15635`, and top-1 improved from `17.741%` to `20.144%`. All
gates passed, supporting the existence of writeable third-order information.

This is an existence ruler, not TreeHeap recursion. Seen exact trigrams gained
`0.43985` nat/token while unseen exact trigrams regressed `0.20026`; explicit count
tensors memorize combinations and do not provide the required shared generalization.
Design: `single_token_conditional_recursion_p06.md`; evidence:
`../evidence/s1_single_token_conditional_recursion_p06/formal_seed20260928/`.

## S1 TreeHeap route trigram generalization (P07; completed)

`S1-TREEHEAP-ROUTE-TRIGRAM-P07-C01` is **not supported**. Task `627` compressed
two independently falling token routes with `route(a) outer route(b)` and evaluated
7,966 test trigrams absent from training. The selected `soft_d5` route improved unseen
NLL over bigram from `5.218814` to `5.157978`, and over exact trigram from `5.419070`,
so shared compression supplied useful smoothing. However, a matched random route
reached `5.158675`, overall NLL regressed by `0.089897` versus bigram, and unseen
top-1 fell from `0.078961` to `0.074944`. The selected `tau=1000` also hit the search
boundary. The result does not establish useful TreeHeap geometry; the observed gain
is currently attributable to generic capacity-limited sharing. Design:
`treeheap_route_trigram_generalization_p07.md`; evidence:
`../evidence/s1_treeheap_route_trigram_generalization_p07/formal_seed20260928/`.

## S1 predictive-role TreeHeap routes (P08; completed)

`S1-PREDICTIVE-ROLE-ROUTES-P08-C01` is **not supported as a complete usability
gate**, but adds a positive non-random geometry result. Task `629` used a new sealed
corpus region and 8,172 unseen exact test trigrams. Predictive-role `d5` reached unseen
NLL `5.163597`, beating bigram `5.232554` and matched random routing `5.175116`; the
registered random-control margin passed by `0.011519`. Ordinary context routing
reached `5.170472`, so the predictive advantage was only `0.006875`, below its
`0.01` gate. Overall NLL stayed within tolerance, while unseen top-1 was `0.074033`
versus bigram `0.075012`. Thus task-aligned installation has begun to produce useful
route geometry, but has not passed the full application gate. Design:
`predictive_role_treeheap_routes_p08.md`; evidence:
`../evidence/s1_predictive_role_treeheap_routes_p08/formal_seed20260928/`.

## S1 block parameter search (P09; completed diagnostic)

`S1-BLOCK-PARAMETER-SEARCH-P09-C01` completed on task `631`, but no isolated parameter
group passed the registered `0.01` unseen-test gain. Monte Carlo interventions found
improving development directions, strongest for `F+R` (`-0.019377` unseen NLL) and
`R-only` (`-0.007240`), showing that the local parameter region is not uniformly
closed to improvement. Gradient training did not recover those directions. `F-only`
improved development overall NLL from `4.214096` to `4.202603` while worsening unseen
NLL from `5.132313` to `5.141895`; `B-only` similarly improved seen/overall behavior
without unseen test transfer. `R-only` and `F+R` were unstable at the registered
parameterization and learning rate and selected step 0. The result locates a mismatch
between the all-event training objective and unseen-combination goal, but does not yet
separate loss weighting, READ parameterization, and optimizer scale. Design:
`block_parameter_search_p09.md`; evidence:
`../evidence/s1_block_parameter_search_p09/formal_seed20260928/`.

## S1 activation-count-scaled READ response (P10; supported)

`S1-ACTIVATION-SCALED-READ-P10-C01` is supported by task `633`. Development selected
`half_life=1000`, `g_min=0.05`, and `gamma=0.1` for a bounded residual READ. Under
fresh sealed-test parameter RMS interventions of `0.01`, the P09 full READ worsened
unseen NLL by `+1.036744..+1.568309` across all 16 directions, with mean output KL
`1.300473`. The selected READ changed NLL by `-0.002435..+0.003152`, retained 7/16
improving directions, and reduced mean KL to `0.000622`. All registered response gates
passed. This supports controlled READ sensitivity, not successful gradient training
or an optimal READ. Design: `activation_scaled_read_response_p10.md`; evidence:
`../evidence/s1_activation_scaled_read_response_p10/formal_seed20260928/`.

## S1 activation-scaled READ training (P11; unsupported)

`S1-ACTIVATION-SCALED-READ-TRAINING-P11-C01` is not supported by task `636`. On a new
sealed region with 8,053 unseen exact test trigrams, full READ, bounded residual READ,
and activation-scaled residual READ all selected step 0. Full READ remained unstable:
unseen development NLL increased from `5.185473` to `6.27..6.64`. Bounded READ avoided
that explosion but settled at `5.195511`; activation scaling reduced the damage to
`5.190449`. Both residual traces were unchanged after step 100. Thus P10's response
control is real, but the ordinary all-event objective still does not find improving
unseen-combination directions. Design: `activation_scaled_read_training_p11.md`;
evidence: `../evidence/s1_activation_scaled_read_training_p11/formal_seed20260928/`.

## Post-P11 generative FOLD/READ boundary (design note; not a Claim)

The project must not use exact child reconstruction as a universal gate for seq2seq
FOLD/READ. For generation, the primary contract is approximate target sufficiency,
`p(Y|X) ~= p(Y|P)`, with READ producing a conditional distribution. Residual/detail
state is optional evidence access; exact reversibility remains a separate codec/Echo/
reload objective. See `generative_fold_read_sufficiency_boundary.md`. This note is an
architectural decision boundary and has no empirical evidence status by itself.

## S1 embedding to unconstrained probabilistic bridge (P12; control baseline)

`S1-EMBEDDING-PROBABILISTIC-FOLD-HANDOFF-P12-C01` is not supported as a complete
smoke gate by task `637`. The context-coordinate arm trained stably and improved
development unseen NLL by `0.184580`; test unseen NLL `5.213651` narrowly beat the
matched permuted-coordinate arm `5.219312` by `0.005661`. Parent distributions were
normalized and nonconstant. However, shuffling the first input and replacing the
parent by uniform mass damaged unseen NLL by only `0.001990/0.003931`, below both
registered `0.005` causality gates, and top-1 predictions did not change. This
supports a mechanical embedding-to-dense-probability-bridge connection but not a
useful target-sufficient parent. Architecture correction: the dense `T(k|i,j)` has
no TreeHeap path, node-local split rule, or recursively reused operator, so it is not
the F function registered by A11/A12/F21 and cannot provide evidence about F. Design:
`embedding_probabilistic_fold_handoff_p12.md`; evidence:
`../evidence/s1_embedding_probabilistic_fold_handoff_p12/smoke_seed20260928/`.

## S1 authentic probability-residual F sequence handoff (P13; smoke supported)

`S1-F-SEQUENCE-HANDOFF-P13-C01` is supported at smoke level by io task `638`.
The frozen A13 depth-5 checkpoint was consumed directly: each token state was
reconstructed as root probability plus its registered path residuals, and the pair
parent used the historical equal-mass probability FOLD with no learned F, READ,
Decoder, or emission residual. On 6,851 unseen exact sealed trigrams, authentic F
NLL was `5.651528`, versus `6.026344` for a fixed token-to-leaf permutation and
`5.772170` for unigram. Shuffling only the first input damaged NLL by `0.067448`.
Path closure and normalization errors were `1.39e-17/4.44e-16`.

The result supports a direct conditional-field handoff, not ordered language
composition. Reversing the two inputs changed probability by exactly zero, and the
unquantized token-profile reference remained better by `0.136108` NLL. The next F
extension must add order while preserving locality, recursive reuse, and probability
conservation; P12's unconstrained dense tensor is not an authorized repair. Design:
`probability_residual_f_sequence_handoff_p13.md`; evidence:
`../evidence/s1_probability_residual_f_sequence_handoff_p13/smoke_seed20260928/`.

## S1 frozen-encoder multiscale Flat READ (A21; supported codec mechanism)

`S1-MULTISCALE-FLAT-READ-A21-C01` and `C02` are supported by io tasks `645/646`.
Using the byte-identical frozen A20 dimension-16 encoder, 200-epoch Test NLL for
root-unfold/leaf-only/flat-coarse/flat-all was
`5.477452/5.135705/5.119611/5.118257`. Flat-all beat root-unfold by `0.359195` NLL.
Disabling all coarse levels from trained flat-all cost `0.115939` NLL, while non-leaf
levels received `0.418750` mean READ probability. All arms began at exactly the same
global-prior logits, completed the full budget, remained finite, preserved the frozen
encoder hash, and reloaded exactly. The effect is concentrated at leaves and pair
nodes; it supports multiscale exposure for this conditional context-field codec, not
long-range language composition, FPN superiority, Butterfly redundancy, or a semantic
hierarchy. Design: `multiscale_flat_read_a21.md`; evidence:
`../evidence/s1_multiscale_flat_read_a21/formal_seed20261002/`.

## S1 multiscale probability-tree embedding gate (T0; point-estimate supported)

`S1-MS-PROB-EMBED-T0-C01` and `C02` have single-seed point-estimate support from
io task `649`. A deterministic four-level split placed 4,096 context tokens into
16 exactly balanced leaves using only 180K held-in WMT English lines; SimLex was
loaded after construction and served only as an external ruler. At 16 bins,
Tree/random SimLex rho was `0.120264/0.051110`. Held-out target-row retrieval NLL
was Tree/random/prior `6.274350/7.241480/9.952945`, with Tree MRR `0.243256`.
All 16 leaves were used and simplex error was `4.44e-16`.

This supports a static multiscale corpus-conditional partition, not complete lexical
semantics: Tree rho remained slightly below frequency-only `0.123533`, SGNS rho was
negative, and no sentence generation or polysemy was tested. The supplemental local
Qwen3-8B observer failed its calibration contract (`0.725` accuracy, `0.325` order
consistency); all teacher preference counts are excluded from the claim. Design:
`multiscale_probability_embedding_t0.md`; evidence:
`../evidence/s1_multiscale_probability_embedding_t0/`.
