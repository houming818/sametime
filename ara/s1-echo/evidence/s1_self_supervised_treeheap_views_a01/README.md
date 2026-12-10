# Self-Supervised TreeHeap Views A01 Evidence

## Authoritative Smoke

Io task `518`, seed `20001`, evidence directory
`smoke_r1_20k_seed20001/`:

- exact input: 20,000 records from each NIO source;
- deterministic A/B/C split: 20,000 records per view;
- context pairs A/B/C: `19,050,359/18,918,386/18,623,203`;
- requested targets 512, selected 950 after parent closure;
- all 950 units active in A, B, and sealed C;
- 16 leaves, 240 steps per arm;
- every mechanical and registered smoke claim gate passed.

| Arm | Sealed-C NLL | A-B TreeW | Mean to C TreeW | Leaves | Largest leaf |
|---|---:|---:|---:|---:|---:|
| own-view | 4.612935 | 0.036727 | 0.035574 | 16/16 | 11.89% |
| cross-predict | 4.612799 | 0.036422 | 0.035434 | 16/16 | 11.89% |
| cross-stable | **4.599779** | **0.010580** | 0.038880 | 16/16 | 13.79% |

Cross-stable unshuffled/shuffled NLL was `4.604628/6.187698`. Its A-B JS was
`0.000570`, versus `0.003062` for plain cross prediction.

Task `517` is a superseded implementation diagnostic: C influenced optimizer
support selection. Task `518` selects training support from A/B only. The
numerical result stayed identical because all selected units existed in all
three views.

This is a positive single-seed self-supervised mechanism smoke. It does not
show that unseen-C routes became geometrically closer, nor does it establish
human lexical similarity, generation, or translation.
