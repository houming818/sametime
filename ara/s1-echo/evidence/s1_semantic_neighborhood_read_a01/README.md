# Semantic Neighborhood READ A01 Evidence

## Authoritative Smoke

Io task `522`, seed `20001`, evidence directory
`smoke_20k_seed20001/`:

- exact input: 20,000 records from each NIO source;
- deterministic A/B/C split with C sealed from training and selection;
- requested targets 512, selected 950 after parent closure;
- all 950 units active in A, B, and C;
- 16 leaves and 240 background steps;
- query identity excluded from every candidate list;
- all mechanical gates passed;
- complete claim unsupported.

TreeHeap top-1 substitution NLL was `4.715166`. It beat deterministic
frequency (`6.596421`) and global frequency (`6.124697`), with low hubness
and broad candidate use. It did not beat fixed random projection-16
(`4.649524`) and was worse than raw context (`4.559613`) by `0.155553`, over
the registered `0.10` allowance.

This run supports the existence of an unlabeled functional-neighborhood
signal in the corpus statistics. It does not attribute that signal to the
current TreeHeap route.

The `preflight_100_seed20001/` directory is a mechanical preflight only and
must not be used as claim evidence.
