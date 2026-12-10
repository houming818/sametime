# FOLD Resolution Operator Smoke

## Question

Holding the trained token embedding and predictor fixed, how does the FOLD
operator allocate activation energy and leaf-to-root sensitivity across a
runtime TreeHeap?

This smoke is a structural diagnostic. It does not claim translation quality
or semantic abstraction.

## Arms

1. `learned`: the checkpoint's native learned lifting update.
2. `alpha_0_5`: `parent = left + 0.5 * detail`.
3. `haar`: orthogonal average/difference coordinates.
4. `alpha_depth`: a deterministic coarse-to-fine alpha schedule from 0.25 at
   the leaf-side fold to 0.75 near root.

All arms use the same communicated leaf states from one frozen C10 checkpoint.

## Predict

- Every arm must reconstruct its input leaves within floating-point tolerance
  when root and every detail band are retained.
- Haar should keep the total coordinate energy closest to one by construction.
- The learned arm may show uneven leaf-to-root path gain because no explicit
  Jacobian conditioning objective was used during training.
- If all arms produce nearly identical path gain and adjacent-level redundancy,
  changing the lifting update alone is unlikely to explain C12.

## Measurements

- `closure_mse`, `closure_max_abs`: FOLD then UNFOLD reconstruction error.
- `coordinate_energy_ratio`: energy in root plus all detail bands divided by
  communicated-leaf energy.
- `detail_rms_by_fold_depth`: residual scale at each leaf-to-root fold.
- `root_rms`: root activation scale.
- `leaf_to_root_gain`: Hutchinson-style gradient norm from root projections to
  each valid leaf.
- `gain_cv`: coefficient of variation across valid leaf positions.
- `parent_child_mean_cosine`: cosine between each parent and the mean of its
  two children. This is a geometric redundancy diagnostic, not semantics.

## Gate

The smoke passes only when all arms are finite and close exactly. Any quality
claim requires a later matched training experiment with a common decoder,
training stream, parameter budget, and full evaluation set.

