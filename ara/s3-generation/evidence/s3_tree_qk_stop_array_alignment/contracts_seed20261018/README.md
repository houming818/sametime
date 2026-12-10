# STOP-array implementation contracts

Executed 2026-10-18 on io CPU with CUDA_VISIBLE_DEVICES empty and one CPU
thread. No GPU queue task was submitted. Remote staging directory:
`/tmp/stop-array-contracts-iEPPYbI9`.

Command:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 /tmp/stop-array-contracts-iEPPYbI9/test_tree_qk_stop_array.py \
  --evidence-dir /tmp/stop-array-contracts-iEPPYbI9/evidence
```

Result: 6 tests passed. summary.json contains source hashes, seed and runtime.
SHA256SUMS covers summary.json and stdout.log. The source dependencies were
copied from the local checkout into the isolated remote staging directory.
The first attempt lacked s2_adaptive_lifting_wmt and failed at import; after
staging that module plus s2_lifting_pump_wmt and s3_wmt_treeheap_seq2seq, tests
passed. The final run also uses nonzero path embeddings to exercise paths.

Supported: mass conservation, zero padded mass, mixed-depth cuts, compatible
leaf endpoint, finite nonzero gradients, checkpoint roundtrip, depth outputs.

NOT supported by these tests: summary quality, semantic compression, learned
STOP quality, real-checkpoint parent usability, reduced compute or energy.
Synthetic IDs are used only as tensor fixtures, not language evaluation data.
