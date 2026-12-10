# Semantic Neighborhood Scale A02

## Question

Does increasing unlabeled corpus evidence, without changing route capacity or
the learning objective, make the TreeHeap-16 neighborhood more predictive on
sealed view C than matched-dimensional random and PCA controls?

## Experiment

`P-S1-SEM-NEIGHBOR-SCALE-A02`

This is a data-scale successor to `P-S1-SEM-NEIGHBOR-A01`. The 20K-per-source
task `522` is the registered baseline. The first successor reads 100,000
records from each NIO source while holding constant:

- seed `20001`;
- requested target budget 512 plus deterministic parent closure;
- 16 TreeHeap leaves;
- 240 background optimization steps;
- A/B-only background training and candidate construction;
- sealed-C substitution evaluation;
- query-token exclusion and every candidate-space definition.

No lexical labels, exact echo target, human judgment, or C-view gradient may
enter the run. This first scale point changes data volume only. Vocabulary and
route-capacity scaling are separate experiments.

## Measurements

Report the same metrics as A01 for TreeHeap-16, raw context, PCA-16, fixed
random projection-16, frequency-neighbor, and global-frequency candidates.
Also report deltas from the 20K baseline:

- TreeHeap top-1 and best-10 substitution NLL;
- TreeHeap minus random-16 top-1 NLL;
- TreeHeap minus raw-context top-1 NLL;
- A/B top-10 neighborhood Jaccard;
- hub and unique-candidate fractions.

## Interpretation

The data-sufficiency hypothesis is supported at this scale only if the two
attribution gaps move in the favorable direction relative to 20K:

1. `TreeHeap - random16` becomes smaller than the baseline `+0.065642`;
2. `TreeHeap - raw` becomes smaller than the baseline `+0.155553`.

The stronger A01 claim passes only if TreeHeap additionally beats random-16
by `0.02` and lies within `0.10` of raw context. Non-monotonic results are
recorded rather than used as an early-stop rule. A 100K result cannot by
itself establish an asymptotic limit.

## 100K Result and 500K Successor

Io task `523` completed the 100K-per-source point with 935 A/B/C-active units
in 381.9 seconds. Every mechanical gate passed. TreeHeap top-1/best-10 NLL was
`4.703524/4.576855`, compared with raw context `4.535326/4.525525`, PCA-16
`4.621919/4.548426`, and random-16 `4.644307/4.545929`. A/B neighbor Jaccard
increased from `0.728951` at 20K to `0.829706` at 100K.

The data-sufficiency observation is mixed. The TreeHeap-minus-random gap
improved from `+0.065642` to `+0.059217`, but the TreeHeap-minus-raw gap
worsened from `+0.155553` to `+0.168199`. Therefore 100K neither supports nor
closes an asymptotic data-scale explanation.

The next registered point is 500,000 records per source. It keeps every model,
target, seed, split, optimization, and evaluation setting identical to the
20K and 100K runs. It is authorized to complete regardless of intermediate
quality metrics; only mechanical failures may terminate it. After 500K, the
three-point gap curves are evaluated before any capacity change or full-corpus
run is considered.

## 500K Result

Io task `524` completed the 500K-per-source point in 1,888 seconds. All
mechanical gates passed. TreeHeap top-1/best-10 substitution NLL was
`4.711487/4.580817`; raw context was `4.550670/4.539567`; PCA-16 was
`4.632505/4.560061`; and random-16 was `4.659294/4.554840`.

| Scale | TreeHeap | Random-16 | Tree-random | Raw | Tree-raw | A/B Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| 20K | 4.715166 | 4.649524 | +0.065642 | 4.559613 | +0.155553 | 0.728951 |
| 100K | 4.703524 | 4.644307 | +0.059217 | 4.535326 | +0.168199 | 0.829706 |
| 500K | 4.711487 | 4.659294 | +0.052193 | 4.550670 | +0.160817 | 0.854533 |

More corpus evidence monotonically improved cross-view neighborhood stability
and slowly narrowed the matched-random gap. It did not improve TreeHeap
top-1 NLL monotonically and did not close the raw-context compression gap.
Therefore data volume alone is not supported as a sufficient repair for the
current 16-leaf objective. The stronger A01 claim remains unsupported.

The scale comparison has one qualification: target selection is rerun from
the frequency table at each scale, producing 950/935/945 parent-closed units.
The budget and selection rule are fixed, but token identity is not perfectly
matched. This makes the monotone Jaccard and random-gap trends useful scale
observations, not a strict per-token paired estimate. A successor should
freeze one target-ID list, then compare route capacity or objective under the
same 500K statistics. A full-corpus repeat of the unchanged 16-leaf system is
not justified by this curve.
