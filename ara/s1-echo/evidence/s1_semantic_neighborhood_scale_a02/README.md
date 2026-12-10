# Semantic Neighborhood Scale A02 Evidence

Tasks `523--524` enlarge the A01 corpus while retaining its model and
evaluation contract.

| Scale per source | Task | Units | Tree top-1 | Tree-random | Tree-raw | A/B Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| 20K baseline | 522 | 950 | 4.715166 | +0.065642 | +0.155553 | 0.728951 |
| 100K | 523 | 935 | 4.703524 | +0.059217 | +0.168199 | 0.829706 |
| 500K | 524 | 945 | 4.711487 | +0.052193 | +0.160817 | 0.854533 |

All runs passed their mechanical gates. Increasing data improved A/B route
stability and narrowed the gap to a fixed 16-dimensional random projection,
but did not close the gap to raw context or pass the TreeHeap-specific claim.
The unchanged 16-leaf model appears data-stable but compression-limited.

The target budget and deterministic selection rule were fixed, but selected
token identities were not frozen across scales. Results are therefore scale
trends rather than exact per-token paired estimates.

## Trend Figure

`semantic_neighborhood_scale_trend.png` and its vector source
`semantic_neighborhood_scale_trend.svg` plot only the three observed scale
points. The x-axis is logarithmic because each point increases records per
source by five times. No extrapolated curve is included. The figure is
generated directly from the three evidence `summary.json` files by
`src/plot_semantic_neighborhood_scale_a02.py`.
