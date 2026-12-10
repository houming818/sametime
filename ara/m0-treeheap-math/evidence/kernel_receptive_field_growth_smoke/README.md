# TreeHeap Kernel receptive-field growth smoke

- Claim: `M0-KERNEL-GROWTH-SMOKE-C01`
- Passed: `True`
- Initial maximum logit difference: `0.000e+00`

| window | oracle NLL | learned NLL | token acc | sequence exact | mirror damage |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.625525 | 0.625538 | 0.636719 | 0.007812 | 0.000000 |
| 3 | 0.541098 | 0.541099 | 0.687500 | 0.019531 | 0.875095 |
| 7 | 0.346574 | 0.346589 | 0.750000 | 0.179688 | 2.702387 |
| 15 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 8.496231 |

This is a mechanism smoke only. The hierarchy is constructed by a known mean FOLD; the run does not show that language or a learned encoder induces such a hierarchy.
