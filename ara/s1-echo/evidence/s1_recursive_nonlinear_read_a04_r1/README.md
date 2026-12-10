# Recursive Nonlinear READ A04-R1 Evidence

## Formal Run

Io task `530`, `formal_500k_seed20001/`, completed the registered audited
pipeline in 1331 seconds. All mechanical gates passed:

- exact A03 target list: 945 active units;
- exact source rows: 500K each from mono, parallel and QA;
- full source, tokenizer, target, source-code and stage-artifact SHA-256;
- 733 READ-train and 212 unseen-token rows;
- background checkpoint reload max error `0` and conservation error
  `1.79e-7`;
- background unchanged by READ fitting;
- all three READ arms had identical step-0 logits (`max_abs=0`);
- arm parameter counts differed by less than 0.1%;
- every final checkpoint reloaded with max error `0`.

| READ arm | Parameters | Train A/B NLL | Unseen C NLL | Unseen C JS |
|---|---:|---:|---:|---:|
| Factorized linear-16 | 113,499 | 4.671588 | **4.885752** | **0.093852** |
| Matched MLP-16 | 113,499 | 4.539362 | 4.943969 | 0.103344 |
| Recursive multiply-16 | 113,393 | **4.403997** | 4.986455 | 0.110975 |

At the registered final step, MLP was `+0.058217` unseen-C NLL worse than
matched linear. Recursive multiplication was `+0.100703` worse than linear
and `+0.042486` worse than MLP. Both primary claim gates are unsupported.

The fixed diagnostic curve does not hide a registered-size nonlinear win.
Best unseen-C NLL was `4.869761` for linear at step 100, `4.867888` for MLP at
step 100, and `4.876085` for recursive at step 50. The MLP best gain over the
linear best was only `0.001873`, below the preregistered `0.02` threshold.

The recursive computation was nevertheless active. Removing learned product
maps worsened unseen-C NLL by `0.418981`; applying a fixed permutation to the
ordered 16-coordinate route worsened it by `3.671601`. Thus the negative
generalization result cannot be explained by an ignored product branch or an
order-insensitive decoder. The current recursive READ learns a strong ordered
multiplicative mapping, but that mapping specializes to READ-train token rows.

This result concerns a frozen 16-coordinate route expanded by READ. It does
not test independently stored parent/detail states and therefore does not
close the full multiresolution-capacity question.

