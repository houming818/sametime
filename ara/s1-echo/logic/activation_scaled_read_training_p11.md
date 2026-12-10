# P11: Activation-count-scaled READ training

Date: 2026-09-28

Claim: `S1-ACTIVATION-SCALED-READ-TRAINING-P11-C01`

Status: `not_supported` (formal task `636`)

## Question

P10 showed that an activation-count-scaled bounded residual READ has controlled local
response. P11 asks whether ordinary gradient training can use that parameter space to
improve sealed prediction, and separates the residual bound from activation scaling.

## Arms

All arms freeze the predictive-role embedding, TreeHeap parameter tree, FOLD, and
count-initialized background field.

- `full_read`: P09 full vocabulary matrix initialized to identity.
- `bounded_read`: bounded residual READ with `gamma=0.1` and uniform gain `1`.
- `activation_scaled_read`: the P10-selected formula with `half_life=1000`,
  `g_min=0.05`, and `gamma=0.1`.

All arms use identical training events, batch order, optimizer, learning rate, steps,
and baseline output. Development unseen-trigram NLL selects a checkpoint per arm.

## Sealed material

P11 starts at corpus source line 400,000 with a shifted modulo split. Formal test is
read only after each arm's development checkpoint has been selected.

## Gates

- P0: finite gradients and exact step-0 baseline identity;
- P1: activation-scaled READ selects a checkpoint after step 0;
- P2: activation-scaled READ improves unseen test NLL by at least `0.01`;
- P3: it beats bounded READ unseen test NLL by at least `0.005`;
- P4: its overall test NLL is no more than `0.05` worse than baseline.

Passing supports this READ for ordinary gradient training under the registered budget.
Failure can still distinguish response control from objective alignment.

## Formal result

Task `636` evaluated 16,315 test events, including 8,053 exact trigrams absent from
training. Baseline unseen NLL was `5.151528`. All three arms selected step 0, so no arm
changed the sealed test result and P1--P3 failed; P0 and P4 passed.

The development traces explain the failure:

- full READ remained unstable, worsening unseen development NLL from `5.185473` to
  values between `6.267304` and `6.644452`;
- bounded READ reached unseen NLL `5.195511` at step 100 and then remained numerically
  unchanged through step 800;
- activation-scaled READ reached `5.190449` at step 100 and likewise remained
  unchanged through step 800.

The bounded parameterization therefore prevented the full-READ explosion, and
activation scaling reduced the bounded READ damage, but ordinary all-event training
still moved in the wrong direction for unseen combinations. The flat post-step-100
trace is consistent with the bounded `tanh` residual reaching its response boundary;
P11 did not directly record saturation statistics, so that mechanism remains an
inference rather than a proved subclaim.

P10 and P11 are not contradictory: P10 established a stable local parameter response,
whereas P11 shows that the registered training objective does not select its improving
directions. Further parameter search without changing or separating the training
objective is not authorized by this result.
