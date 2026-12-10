# Same-Language Hash Echo A01

## Claim

`S1-HASH-ECHO-APP-C01`

The frozen 16-leaf probability route produced by the self-supervised
TreeHeap background contains enough token identity to support a shared
same-language READ: an input token such as `bank` should decode back to the
same token on a sealed corpus view.

## Contract

- Reproduce `P-S1-SELF-VIEW-A01` on the same 20K records per NIO source,
  target budget 512 plus parent closure, seed `20001`.
- Train the TreeHeap background only from views A and B using cross prediction
  plus Tree-Wasserstein stability; C remains sealed.
- Freeze all TreeHeap and context-decoder parameters.
- Train one linear echo READ from A and B soft routes to the selected token
  row ID. Token identity supplies the target; no lexical or semantic label is
  used.
- Evaluate exact token recovery on C. Also evaluate a non-parametric A/B route
  centroid codebook, a shuffled-C control, and the collision ceiling when the
  route is reduced to only one hard leaf ID.
- Report readable top-5 outputs for registered pieces including `bank`,
  `push`, and `pull` when present.

## Registered Scale

- 16 route dimensions/leaves;
- 600 READ steps, Adam learning rate `0.03`;
- top-1/top-5/top-10 and MRR on all A/B/C-active units;
- fixed seed `20001`.

## Gates

Mechanical:

- exact input counts and at least 300 C-evaluable units;
- background conservation below `1e-6`;
- finite background and READ gradients;
- READ training CE decreases;
- TreeHeap is frozen during READ training.

Hash-echo claim:

- linear READ C top-1 >= 0.80 and top-5 >= 0.95;
- non-parametric centroid C top-1 >= 0.50 and top-10 >= 0.90;
- shuffled-C linear top-1 <= 0.05;
- hard-leaf identity ceiling <= 0.05, demonstrating that any successful echo
  uses the full probability route rather than only one of 16 leaf IDs.

Passing proves a same-vocabulary hash/read closure only. It does not prove
semantic similarity, unseen-vocabulary generalization, translation, or free
generation.

## Smoke Result (2026-09-17)

Io task `520` completed the registered 20K-per-source smoke with 950 units.
All mechanical gates passed: exact input counts, finite gradients,
conservation, decreasing READ CE (`6.87264 -> 3.38980`), and byte-identical
frozen TreeHeap parameters before and after READ training.

The complete claim was rejected. The shared linear READ reached C-view
top-1/top-5/top-10 `0.3021/0.6368/0.7747`, below the registered `0.80/0.95`
top-1/top-5 gates. In contrast, the non-parametric A/B route-centroid
codebook reached `0.5905/0.8484/0.9158`, passing its top-1 and top-10 gates.
The shuffled-C linear control fell to top-1 `0.0021`, and reducing each route
to one hard leaf gave an identity ceiling of only `0.01684`.

Therefore the 16-dimensional probability route retains substantial token
identity and is readable by local distance, but the inverse map is not closed
by one linear decoder at this scale. This is not a lack-of-signal result: it
is evidence that the current hash geometry is locally discriminative but
globally nonlinearly arranged. `bank`, `push`, and `pull` were not present in
the 950-unit frequency-selected smoke vocabulary, so no examples for those
pieces are reported. A decoder-capacity ladder or a larger registered
vocabulary is a separate successor, not a reinterpretation of this failure.
