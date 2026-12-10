# Same-Language Hash Echo A01 Evidence

Io task `520`, seed `20001`, completed the registered 20K-per-source smoke.
The frozen self-supervised TreeHeap supplied 16-dimensional probability
routes for 950 units. All mechanical gates passed.

| Reader | Top-1 | Top-5 | Top-10 | MRR | Mean rank |
|---|---:|---:|---:|---:|---:|
| Shared linear READ | 0.3021 | 0.6368 | 0.7747 | 0.4569 | 8.22 |
| A/B centroid codebook | **0.5905** | **0.8484** | **0.9158** | **0.7072** | **4.10** |
| Shuffled-C linear | 0.0021 | 0.0053 | 0.0095 | 0.0082 | 473.25 |

READ cross-entropy decreased `6.87264 -> 3.38980`; TreeHeap hashes before and
after READ training matched exactly. All 16 leaves were used. The hard-leaf
identity ceiling was `1.684%`, showing that useful identity resides in the
full probability vector rather than the argmax leaf alone.

The full claim failed because the linear READ missed its registered top-1 and
top-5 gates. The codebook result supports a readable same-vocabulary hash,
but not linear decoder closure. See `smoke_20k_seed20001/summary.json`.
