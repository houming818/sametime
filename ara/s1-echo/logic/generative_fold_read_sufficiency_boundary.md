# Generative FOLD/READ Sufficiency Boundary

Date: 2026-09-28

Status: architectural design boundary; not an empirical Claim

## Why this note exists

Discussion after P11 exposed a design drift: requiring every FOLD step to preserve
enough residual information for exact child reconstruction turns TreeHeap into a
deterministic reversible autoencoder. That is not a necessary condition for seq2seq
generation and must not be treated as the default TreeHeap objective.

## Primary contract

For children or source state `X`, parent state `P = FOLD(X)`, and task output `Y`,
the primary generative objective is approximate target sufficiency:

```text
p(Y | X) ~= p(Y | P)
```

`P` therefore need not reconstruct `X`. It must preserve the information about `X`
that is needed for the registered target. A Decoder can generate meaningful output
because it combines the condition in `P` with its learned autoregressive prior:

```text
p(Y | X) = product_t p(y_t | y_<t, P)
```

Meaningful generation is not proof of faithful reconstruction. Missing source detail
can be filled by the Decoder prior and can therefore also produce hallucination.

## FOLD and READ

- `FOLD` is a task-conditioned coarse-graining operation, not necessarily a lossless
  codec.
- `READ` produces a conditional distribution over outputs or finer states; it is not
  required to be the deterministic inverse of `FOLD`.
- Encoder and Decoder consistency is distributional. A useful conceptual constraint
  is Bayes consistency:

```text
p(P | X) p(X) = p(X | P) p(P)
```

This is a design statement, not a claim that the current implementation satisfies
the equality.

## Role of detail and residual state

Residual/detail state remains useful but optional. It can preserve entities, numbers,
positions, quotations, or other evidence that a coarse parent should not carry. A
multi-resolution Decoder may read a parent for broad predictive context and descend
to detail nodes when fidelity is required.

Exact reversibility remains a valid objective for codec, Echo, reload, or memory
integrity experiments. It must not silently become a universal gate for translation
or generation experiments.

## Evaluation consequence

Future generative FOLD experiments should primarily compare the conditional output
distribution from a parent with the distribution available from the full child/source
state, for example:

```text
KL(p_teacher(Y | X) || p_student(Y | P))
```

They should also measure input causality, calibration, generation fidelity, and the
effect of optional detail access. Exact reconstruction belongs in a separate gate.

## Physical interpretation

The appropriate default analogy is statistical coarse-graining rather than a fully
deterministic mechanical inverse: leaves are microstates, a parent is a macrostate,
and READ represents a conditional distribution over compatible outcomes. Classical
mechanical or reversible operators may still be tested as restricted candidates, but
they do not define the whole generative architecture.

## Current decision boundary

Do not reject a generative TreeHeap operator solely because it cannot reconstruct its
children. Reject it when it fails the registered target-sufficiency, causality,
stability, or fidelity gates. Conversely, do not call plausible text evidence of a
successful private protocol unless the output demonstrably depends on the source.

## Current Concept And Architecture Inventory

Date of inventory: 2026-09-28

Purpose: restore a shared vocabulary after context drift. This section lists the
current TreeHeap/F/embedding/READ concepts without promoting hypotheses into facts.

Status labels:

- `implemented`: present in code or a saved artifact;
- `supported`: passed a stated evidence gate in a bounded experiment;
- `partial`: some subclaims passed, but the architecture claim did not;
- `open`: defined but not established;
- `hypothesis`: discussion-level proposal without a direct test;
- `rejected`: the tested form failed its registered gate.

### A. Data and probability objects

1. **Token** (`implemented`)
   - A tokenizer vocabulary item identified by a token ID.
   - It is not assumed to be the smallest semantic unit.
   - Polysemy and context-dependent meaning remain unresolved.

2. **Corpus context observation** (`implemented`)
   - For token `t`, counts of nearby context tokens are normalized into
     `p(c | t)`.
   - A11 routing uses the square-root probability coordinate
     `x_t = sqrt(p(c | t))`.
   - This is a distributional observation, not a sentence hidden state.

3. **Background field** (`implemented`, interpretation `partial`)
   - The collection of token-context probability rows and the TreeHeap partition
     fitted to them.
   - It records corpus co-occurrence regularities.
   - It is not yet a demonstrated world model, grammar, or memory system.

4. **Probability simplex state** (`implemented`)
   - Node prototypes and token context rows have nonnegative coordinates summing
     to one.
   - They all use the same context-vocabulary dimension and unit.

5. **Residual state** (`implemented`)
   - `delta_child = p_child - p_parent`.
   - Root plus path residuals reconstructs the stored node prototype exactly.
   - This residual is an algebraic difference, not independently learned memory.

6. **Token residual** (`implemented`, A16)
   - `delta_token = p_token - p_leaf` restores the full token context row from
     its leaf prototype.
   - It measures information lost by TreeHeap quantization.

### B. Token installer / embedding constructor

7. **TreeHeap token installer** (`implemented`, bounded evidence `supported`)
   - Input: one token's corpus context observation.
   - Internal node state: observation axis and split threshold.
   - Operation: compare the token projection with the threshold and route left or
     right until a leaf is reached.
   - Output: route, path bits, margins, leaf ID, and associated probability states.

8. **Monte Carlo topology search** (`supported` for context reconstruction)
   - A11/A12 propose local changes to axes and thresholds.
   - The objective is held-out context reconstruction NLL.
   - It searches the partition/routing geometry; it does not search a general
     sentence-composition equation.

9. **Embedding handoff artifact** (`implemented`, A13)
   - Contains tokenizer/vocabulary identity, axes, thresholds, paths, margins,
     node probabilities, node residuals, and token observations.
   - Reload and route equality are supported for the registered checkpoints.

10. **Embedding meaning** (`partial`)
    - The installed coordinate is useful for context prediction and identity
      handoff.
    - It has not been shown to be a complete semantic coordinate system.
    - Random or direct context projections remain strong controls in some probes.

### C. Tree and multiresolution representation

11. **TreeHeap topology** (`implemented`)
    - A complete binary heap gives parent/child addresses and recursive partitions.
    - Using a binary tree is an engineering hypothesis, not a proof that language
      has binary grammar.

12. **Node probability prototype** (`implemented`)
    - A mass-weighted average of token context rows assigned below that node.
    - It describes the corpus field represented by a subtree.

13. **Resolution depth** (`implemented`)
    - Depth zero reads the root prototype; deeper levels use progressively smaller
      token partitions; a final token residual restores the uncompressed row.
    - A16 supports that deeper states retain more held-out Bayesian READ
      information for the tested checkpoints.

14. **Independent multilevel memory** (`not established`)
    - Internal node states are computed from descendant data.
    - Existing evidence does not show that every level stores independently learned,
      causally complementary language information.

15. **Coarse certainty / fine uncertainty principle** (`hypothesis`)
    - User proposal: coarse resolution may be determinate while fine resolution
      retains uncertainty; TreeHeap probability certainty should therefore change
      with depth.
    - No current Claim directly measures this statement under one agreed certainty
      definition.
    - A16 measures predictive information by depth, not the proposed certainty law.
    - Required before testing: specify the random variable at each depth and the
      metric, such as entropy, calibration, posterior concentration, or conditional
      branch entropy. These metrics are not interchangeable.

### D. The overloaded term F

16. **A11/A12 searched routing rule** (`supported` in its bounded task)
    - Searchable parameters: node observation axes and thresholds.
    - The search changes which tokens occupy each subtree.
    - The upward probability prototype formula remains a fixed mass-weighted mean.

17. **A11 probability FOLD** (`implemented`, algebraically supported)
    - `m_parent = m_left + m_right`.
    - `p_parent = (m_left p_left + m_right p_right) / m_parent`.
    - It is probability conserving and generally many-to-one.
    - It is not itself the object optimized by the A11 Monte Carlo proposals.

18. **F21 trainable local composition operator** (`partial`)
    - Denoted `h_parent = F_theta(h_left, h_right; c)`.
    - The recorded pilot used learned local linear/tanh transforms over short WMT
      windows and compared fixed composition topologies.
    - It is not the same operator as the A11 probability mean and is not built from
      A11 axes/thresholds.

19. **P13 pair composition** (`supported only as a narrow conditional-field smoke`)
    - It uses A13-derived leaf probability prototypes and the equal-mass special
      case `(p_a + p_b) / 2`.
    - It beats unigram and a token-to-leaf permutation on the registered unseen
      trigram subset.
    - It is exactly commutative and therefore contains no token order.
    - Calling it the complete or unique "historical F" is too broad. It is one
      probability-FOLD specialization over F-derived leaf states.

20. **P12 dense transition** (`rejected as an F implementation`)
    - `T(k | i,j)` is an unconstrained dense bridge.
    - It has no TreeHeap path, local split, or recursive reuse.
    - P12 remains a control baseline and must not be cited as F evidence.

21. **Unified F** (`open`)
    - No single implemented operator currently unifies:
      token installation, searched topology, ordered sequence composition,
      multiresolution state, and Decoder-compatible probability output.
    - This is the largest current architecture gap.

### E. Sequence encoder

22. **Sequence TreeHeap encoder** (`open as an integrated architecture`)
    - Required input: ordered installed token states plus position/order information.
    - Required output: parent/coarse/detail states sufficient for a registered task.
    - Existing token routes are not sentence states.

23. **Order-sensitive composition** (`partial in F21; absent in P13`)
    - F21 fixed-topology pilots show that composition order can affect next-token
      prediction.
    - P13's probability average erases order exactly.
    - There is no accepted operator yet that combines A13 probability states with
      order while retaining the desired TreeHeap constraints.

24. **Butterfly mixing** (`implemented in the separate generation line`)
    - Intended to expose long-range interactions through structured mixing.
    - It is not part of A11-A16 or P13 and has not yet been integrated with the
      probability-residual embedding line under one contract.

25. **STOP/recursive route decisions** (`historical partial/rejected variants`)
    - Earlier generation experiments observed route/STOP collapse.
    - Those results concern recursive READ/generation behavior and should not be
      silently imported as evidence for the A11 token installer.

### F. READ and Decoder

26. **Background reconstruction head** (`implemented`)
    - Reconstructs token context distributions during installer training/audit.
    - It is not a product Decoder and does not generate sentences.

27. **A16 frozen Bayesian READ** (`supported in its bounded task`)
    - Uses observed context tokens and frozen `p(context | candidate token)` rows
      to score candidate tokens.
    - It has no learned downstream parameters.
    - It demonstrates usable multiresolution context information, not free generation.

28. **F21 minimal parent readout** (`partial`)
    - A fresh linear readout can recover next-token information from some frozen
      F21 parent states.
    - This does not establish recursive path READ or a general Decoder.

29. **Recursive READ** (`open`)
    - Intended to choose or combine root, internal, leaf, and optional detail states.
    - Useful learned path decisions beyond fixed/random/flat controls remain open.

30. **Product Decoder** (`implemented in separate seq2seq experiments; integration open`)
    - Autoregressively models `p(y_t | y_<t, H_tree, task)`.
    - It has not yet been joined to the A13 probability-residual installer and an
      accepted ordered sequence F under one validated pipeline.

31. **Private Encoder/Decoder protocol** (`hypothesis/open`)
    - A private protocol requires gradients and a task objective to make Encoder
      states readable by the Decoder.
    - Similar topology or separate successful modules do not prove such a protocol.

### G. Exactness and loss

32. **Exact codec objective** (`supported in bounded Echo/reload experiments`)
    - Requires reconstruction, checksum, or reload equality.
    - Valid for storage/integrity tasks.

33. **Generative sufficiency objective** (`architectural hypothesis`)
    - A parent may be lossy if it preserves the target-relevant conditional
      distribution: `p(Y | X) ~= p(Y | P)`.
    - This boundary is reasonable but not yet a demonstrated property of the
      integrated TreeHeap generation architecture.

34. **Non-exactness of current probability FOLD** (`mathematical property`)
    - Weighted averaging is many-to-one and cannot generally recover both children.
    - This only proves lossiness. It does not prove that the discarded information
      is irrelevant to the task.

35. **Target-aware compression** (`open`)
    - No current evidence shows that the integrated F deliberately retains what a
      product Decoder needs while discarding only irrelevant detail.

### H. Parameters and training ownership

36. **Installer parameters `theta_E`** (`implemented`)
    - Axes/thresholds or differentiable router parameters used to place tokens.

37. **Sequence-composition parameters `theta_F`** (`not settled`)
    - F21 has trainable local transforms; P13 has no trainable composition parameter.
    - Their relation to installer parameters is undefined.

38. **READ/Decoder parameters `theta_D`** (`implemented separately`)
    - Product generation and readout parameters exist in other experiments.
    - Sharing or tying with `theta_E/theta_F` is not established.

39. **End-to-end gradient path** (`open for the integrated design`)
    - There is no accepted full pipeline showing stable gradients through installer,
      ordered F, READ, and Decoder while preserving old background structure.

40. **Loss ownership** (`design requirement`)
    - Embedding reconstruction, sequence/task, Decoder, and retention losses must be
      reported separately.
    - One total loss cannot identify which architectural component learned or failed.

### I. Current evidence-backed statements

41. A corpus context field can be partitioned by a searched TreeHeap without
    violating the registered probability/residual identities (`supported`).
42. The resulting checkpoint is reloadable and contains useful frozen conditional
    information (`supported`).
43. Deeper registered A16 states retain more predictive information than shallower
    states in the tested setting (`supported`, bounded).
44. A13-derived leaf prototypes combined by equal averaging provide some unseen
    trigram signal beyond unigram and permutation controls (`supported`, P13 smoke).
45. That equal-average pair state contains no order (`proved by construction and
    observed exactly`).
46. The complete ordered sequence Encoder -> READ -> product Decoder architecture is
    not solved (`open`).

### J. Highest-priority inconsistencies to review

47. **F terminology collision**
    - Routing search, probability averaging, and trainable sequence composition have
      all been called F. They must receive distinct names before another experiment.

48. **Resolution versus certainty**
    - We have a predictive-information curve by depth, but no agreed certainty curve.
    - Do not infer one from the other.

49. **Installer versus sentence encoder**
    - A good token partition does not automatically define a good sequence-composition
      law.

50. **Lossy versus sufficient**
    - Non-invertibility is easy to obtain. Target sufficiency has not been established.

51. **Probability state versus generic hidden vector**
    - A11/A16 operate on normalized context probabilities; F21 and generation models
      use generic hidden vectors. The conversion and its units are not defined.

52. **Order injection**
    - Current probability FOLD is commutative. No accepted mechanism adds order while
      preserving the probability-state contract.

53. **Private protocol formation**
    - Separate training successes do not show that Encoder and Decoder share a learned
      protocol.

### K. Restored embedding concept design

54. **Embedding is a construction process, not only a lookup table** (`design principle`)
    - The intended TreeHeap embedding is produced by a root-to-leaf process.
    - A token brings a corpus observation into an existing background field, reads
      local node structure, and distributes or routes its mass recursively.
    - The final coordinate is a consequence of this process; it is not an arbitrary
      trainable row assigned before the process begins.

55. **Root-unfold origin** (`implemented in several bounded variants`)
    - Each token begins with unit mass at root.
    - At node `v`, a gate or branch posterior splits incoming mass between children.
    - With soft routing:

      ```text
      m_left  = m_v (1 - g_v(x))
      m_right = m_v g_v(x)
      ```

    - Leaf masses sum to one and form a probability coordinate over TreeHeap leaves.
    - Hard routing is a limiting/engineering variant, not the entire concept.

56. **Path probability as embedding** (`design principle`, partial implementation)
    - A soft token coordinate can be written as the products of conditional branch
      probabilities along all root-to-leaf paths.
    - Thus the embedding is simultaneously:
      - a leaf probability distribution;
      - a collection of local conditional decisions;
      - a multiresolution family of node masses obtained by summing descendant leaves.
    - The current A13 checkpoint exports a hard selected path plus probability-field
      prototypes; it is not a full realization of this soft-path design.

57. **Background-first falling** (`hypothesis with mixed evidence`)
    - Previously installed token/context mass creates node sufficient statistics and
      child prototypes.
    - A new token is compared with this stored field before updating reached nodes.
    - The background therefore affects the new route, and the new observation then
      changes the background.
    - This is the intended reciprocal relation between token and field.

58. **Frequency-seeded background** (`mechanism supported, predictive default rejected`)
    - High-frequency observations were proposed to establish statistically stable
      coarse nodes before rare tokens arrive.
    - A08 supports reduced early-route drift under descending-frequency installation.
    - It often worsened sealed prediction and utilization, so frequency-first is a
      stability control, not the accepted constructor.

59. **Local main axes** (`implemented`)
    - Each internal node may observe a different projection axis and threshold.
    - Consequently, later branch decisions are conditioned on earlier branches; the
      full map is a piecewise hierarchical partition, not one flat linear projection.
    - The axes currently optimize context reconstruction, not a proven semantic
      ontology.

60. **Depth-dependent installation law** (`exploratory evidence`)
    - A09 tested continuous schedules that change similarity pressure and capacity
      pressure from coarse to fine depth.
    - The originally expected coarse-balance/fine-similarity direction did not win.
      The reversed schedule performed better on the tested field: stronger context
      selection coarsely and stronger anti-crowding pressure near leaves.
    - This shows that resolution can change the routing law, but does not establish a
      universal coarse/fine law.

61. **Mutual exclusion / anti-crowding force** (`partial mechanism`)
    - Similarity alone can send many tokens through one branch.
    - Balance or capacity pressure was introduced so occupied regions resist further
      concentration and unused branches remain reachable.
    - Existing schedules reduce some collapse but can also distort predictive
      structure; no accepted universal exclusion equation exists.

62. **Embedding resolution is not merely vector width** (`design principle`)
    - Tree depth determines how many conditional distinctions may be exposed.
    - A coarse state merges many compatible fine states; a fine coordinate separates
      more alternatives.
    - Increasing leaves without adequate branch use does not create effective
      resolution.

63. **Coarse-stable / fine-variable embedding** (`user hypothesis; open`)
    - Proposed behavior: early/coarse decisions can be highly concentrated or stable,
      while later/fine decisions retain distributed probability.
    - One token may therefore have a stable coarse identity but several plausible fine
      realizations.
    - This is the missing embedding-side formulation of the user's
      "coarse determinate, fine uncertain" principle.
    - Existing hard-path checkpoints cannot establish it because they select one
      branch at every depth.

64. **Resolution-conditioned uncertainty profile** (`open measurement`)
    - For a soft leaf distribution `e_x`, the probability of node `v` at depth `d`
      would be:

      ```text
      p_d(v | x) = sum_{leaf below v} e_x(leaf)
      ```

    - Candidate measurements include per-depth node entropy and per-node conditional
      branch entropy.
    - No direction is declared in advance here. The proposed coarse/fine law must be
      tested rather than inferred from A16 predictive accuracy.

65. **Embedding-originated generation randomness** (`hypothesis`)
    - If coarse mass is concentrated but fine branch mass remains distributed, a
      Decoder can preserve the same coarse meaning while sampling different fine
      continuations.
    - Randomness would then come from unresolved probability mass in the representation,
      not from injecting unrelated noise after decoding.
    - This may explain how one parent state supports multiple valid outputs, but no
      current generation Claim demonstrates it.

66. **Deterministic coarse output with stochastic fine realization** (`hypothesis`)
    - The intended behavior is not that the whole model becomes random.
    - Registered coarse properties may remain stable while lexical choice, phrasing,
      or detail varies at finer reads.
    - This requires a Decoder whose read resolution is explicit and measurable.

67. **Progressive units in one inherited field** (`partial support`)
    - Base units, repeated units, compounds, short phrases, and longer phrases were
      proposed to fall through the same inherited TreeHeap instead of receiving an
      unrelated post-hoc phrase composer.
    - B01 supports replay stability and child affinity in a controlled field, while
      its utilization gate failed.
    - It does not yet prove automatic phrase discovery or open-language composition.

68. **Dynamic vocabulary installation** (`hypothesis`)
    - A new token should obtain an observation, fall through the existing field, and
      extend the readable vocabulary without forcing immediate TreeHeap expansion.
    - Vocabulary growth and resolution growth are separate operations.
    - Backward-compatible insertion remains unverified.

69. **UNFOLD before FOLD as a research order** (`restored design principle`)
    - First define how a unit root state becomes a structured probability coordinate.
    - That process fixes the state type, normalization, dimensions, local decisions,
      and meaning of resolution.
    - Only then choose a FOLD that consumes and produces states in the same family.
    - This reverses the earlier habit of inventing a generic FOLD and hoping an
      embedding can later be attached to it.

70. **Closure requirement between embedding and FOLD** (`open architecture contract`)
    - If embedding outputs a multiresolution probability state, FOLD should return a
      valid state of that same declared type or explicitly document a type change.
    - Probability normalization, node-mass consistency, and depth semantics must
      survive the operation.
    - A generic hidden vector or dense transition cannot be called compatible merely
      because tensor dimensions match.

71. **FOLD as combination of uncertainty fields** (`hypothesis`)
    - The intended inspiration from embedding is that FOLD combines structured
      distributions over coarse/fine alternatives, not only point vectors.
    - Its output may deliberately retain multiple compatible fine states while
      concentrating task-relevant coarse states.
    - The current equal-average P13 operator combines probability rows but does not
      implement or test this depth-dependent behavior.

72. **READ as resolution selection or conditional refinement** (`hypothesis/open`)
    - READ may first consume a coarse state and refine only the branches needed by the
      query or generation step.
    - This would connect embedding resolution to output variability and detail access.
    - A16 reads fixed depths for diagnosis; it does not learn this selection process.

73. **Embedding/FOLD/READ generative chain** (`target architecture; not implemented`)
    - Intended conceptual chain:

      ```text
      corpus observations
        -> background field
        -> root-to-leaf probabilistic embedding / UNFOLD
        -> same-state-family sequence FOLD
        -> coarse parent plus unresolved fine probability
        -> resolution-aware READ
        -> Decoder distribution and sampled realization
      ```

    - No current experiment validates this chain end to end.

74. **Important distinction: two sources of uncertainty** (`design requirement`)
    - Representation uncertainty: probability mass is distributed over fine states
      before decoding.
    - Decoder sampling uncertainty: a generation policy samples from output logits.
    - The former may encode unresolved semantic/detail alternatives; the latter may
      exist even when the hidden state is deterministic. Future experiments must
      measure them separately.

75. **Current embedding-to-FOLD gap** (`open`)
    - Existing embedding evidence concerns token/context placement and frozen
      multiresolution READ.
    - Existing sequence-FOLD evidence uses other hidden-state families or a
      commutative mean.
    - The missing object is an order-capable FOLD that is closed over the soft,
      multiresolution probability embedding state and preserves an auditable
      coarse/fine uncertainty profile.

## Inventory Decision

Until the inconsistencies above are reviewed, do not launch a new architecture-scale
training run. Small audits may measure an already-defined object, but they must not
quietly redefine F, resolution, certainty, READ, or Decoder.
