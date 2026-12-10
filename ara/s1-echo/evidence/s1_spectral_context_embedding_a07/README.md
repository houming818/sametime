# Spectral Context Embedding A07 Evidence

- `smoke_d16_seed20001/`: task `535`, 16-dimensional 100-step smoke.
- `formal_d16_32_64_seed20001/`: task `536`, all registered dimensions and
  1,000 fixed READ steps.

The formal run used the exact A05 `stage1_context.pt`. GFT-low beat random
projection by `0.23--0.32` sealed-C NLL, but did not beat PCA under the
registered gate. All checkpoints reload exactly and all gradients were finite.

See the formal `summary.json` for transform hashes, graph spectrum, fixed-step
curves, metrics and claim gates.
