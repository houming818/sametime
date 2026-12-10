# Semantic Neighborhood READ A01

## Claim

`S1-SEM-NEIGHBOR-C01`

Without lexical labels, nearby coordinates produced by TreeHeap fall should
identify alternative tokens that predict a query token's sealed-view context
better than frequency and random controls. Exact echo is forbidden.

## Contract

- Same NIO 20K-per-source A/B/C split, five-stage BPE expansion, 512 requested
  units plus parent closure, 16 leaves, and seed `20001` as
  `P-S1-SELF-VIEW-A01`.
- Train the background from A/B only with cross prediction and normalized
  Tree-Wasserstein stability. C is sealed.
- For every C-active query, exclude the query token itself from all candidate
  lists.
- Candidate context distributions are estimated from A+B. Candidate quality
  is evaluated only by weighted C-view substitution NLL.
- No lexical ontology, synonym list, translation pair, POS tag, or human score
  enters training, selection, or evaluation.

## Candidate Spaces

1. 16-dimensional TreeHeap A/B route centroid, ranked by JS distance;
2. raw A/B square-root context probability, ranked by Hellinger distance;
3. PCA-16 fitted on A/B context observations;
4. fixed random projection to 16 dimensions;
5. deterministic frequency-neighbor control;
6. global-frequency control.

Report weighted top-1 substitution NLL, C-oracle best NLL among the first five
and ten retrieved candidates, top-1 hubness, unique retrieved fraction, and
A/B top-10 neighborhood Jaccard. The oracle top-k values are diagnostics, not
deployable selection rules.

## Gates

Mechanical:

- exact source rows, at least 300 A/B/C-active units, finite values, mass
  conservation below `1e-6`, and frozen candidate spaces during C readout.

Claim observations:

- TreeHeap top-1 substitution NLL beats frequency-neighbor by at least `0.05`;
- TreeHeap top-1 beats global-frequency by at least `0.05`;
- TreeHeap top-1 beats random-projection-16 by at least `0.02`;
- TreeHeap top-1 is no more than `0.10` above raw high-dimensional context;
- TreeHeap best-of-10 beats its top-1 by at least `0.05`;
- TreeHeap top-1 hub share is below `0.10` and at least 25% of units appear as
  another unit's top-1 candidate.

Passing supports a compressed functional-neighborhood signal. It does not
prove synonymy: related, syntactically substitutable, morphological, and BPE
composition neighbors may all reduce context loss. Human lexical resources
remain optional external audits after the unlabeled result is frozen.

## Smoke Result (2026-09-17)

Io task `522` completed the registered 20K-per-source smoke in 80.4 seconds.
All mechanical gates passed. The run used 950 A/B/C-active units; A/B/C
contained `19,050,359/18,918,386/18,623,203` context pairs. The learned
TreeHeap route was stable across A and B: top-10 neighborhood Jaccard was
`0.728951`.

| Candidate space | Top-1 NLL | Best-5 | Best-10 | Hub share | Unique share |
|---|---:|---:|---:|---:|---:|
| TreeHeap-16 | 4.715166 | 4.624263 | 4.599917 | 0.0042 | 0.6895 |
| Raw context | **4.559613** | 4.551007 | 4.550393 | 0.0347 | 0.4632 |
| PCA-16 | 4.647513 | 4.585574 | 4.571578 | 0.0053 | 0.6284 |
| Random projection-16 | 4.649524 | 4.583147 | 4.568349 | 0.0074 | 0.5611 |
| Frequency neighbor | 6.596421 | 5.291958 | 4.993672 | 0.0011 | 1.0000 |
| Global frequency | 6.124697 | 5.293549 | 5.286404 | 0.9989 | 0.0021 |

The complete claim is unsupported. TreeHeap decisively beat both frequency
controls, avoided hub collapse, and its best-of-10 candidates improved over
top-1. However, it missed the two discriminating gates: it did not beat the
fixed random 16-dimensional projection, and its top-1 NLL was `0.155553`
above raw context, exceeding the registered `0.10` allowance.

Readable examples show that the evaluation is measuring a real functional
neighborhood rather than exact echo. For example, `可以` retrieved
`还是/就是/所以/可能/但是`, while `什么` retrieved
`朋友/时候/大家/知道/怎么`. These examples are diagnostics only. Because
PCA-16 and a fixed random projection were at least as strong, the result does
not establish that TreeHeap topology created the neighborhood. The next
experiment must change the route objective or capacity under a new contract;
rerunning this seed or relaxing the gates would not resolve the failed
attribution.
