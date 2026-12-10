# S3-CONNECTOME-SUBSTRATE-COMPARISON-G01 Evidence

## Contract

- Source: MaleCNS v1.0 flat connectome.
- Source SHA-256 values are recorded in `graph_manifests/prepare_summary.json`.
- Full retained graph contract passed: 166,700 nodes, 25,582,938 directed
  edges, and 124,177,617 contacts.
- Pilot graph: deterministic top weighted-degree induced subgraph with 4,095
  nodes.
- Readout-only training; graph, token embedding, input interface, and output
  pooling remain fixed.
- Taskd: download `429`, implementation smoke `437`, primary pilot `438`,
  robustness `439`.

## Result

Seven independent `(data_seed, interface_seed)` configurations were counted:
the primary pilot plus the six `robust_*` directories. The six `replicate_*`
directories are an accidental exact rerun and are retained only as a numerical
reproducibility audit.

| arm | delay 0 NLL | delay 0 token acc | delay 8 NLL | delay 8 token acc |
| --- | ---: | ---: | ---: | ---: |
| fly | 3.928054 +/- 0.032606 | 0.208014 +/- 0.004318 | 3.774095 +/- 0.030282 | 0.132578 +/- 0.007894 |
| rewired | 4.146621 +/- 0.037425 | 0.078484 +/- 0.058224 | 4.113461 +/- 0.005832 | 0.021254 +/- 0.003457 |
| treeheap | 3.782881 +/- 0.033547 | 0.250523 +/- 0.004663 | 3.574926 +/- 0.016738 | 0.256272 +/- 0.002674 |
| direct | 0.577082 +/- 0.017923 | 0.847909 +/- 0.008528 | 0.577082 +/- 0.017923 | 0.847909 +/- 0.008528 |

`fly > rewired` and `treeheap > fly` both held in 7/7 paired comparisons for
delay 0/8 NLL and token accuracy. Feature/target shifting removed almost all
graph-arm accuracy, and `no_edges` produced an exactly zero graph state.

The negative result is equally important: graph-arm exact sequence accuracy
was zero, target-presence accuracy stayed near chance, and repeat-logit
monotonicity was 0/7. This pilot therefore establishes topology-sensitive
partial token readability and delay behavior, not language, semantics, or a
replacement for TreeHeap FOLD/READ.

## Reproducibility Note

The six robustness configurations were accidentally executed twice by a
duplicated runner block. The second pass is excluded from statistical counts.
Across paired JSON metrics, the maximum absolute numerical difference was
`9.54e-7`.
