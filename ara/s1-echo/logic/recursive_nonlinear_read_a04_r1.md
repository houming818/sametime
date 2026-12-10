# Recursive Nonlinear READ A04-R1

## Purpose

Repair the material-state and initialization weaknesses found in A04 while
testing the same question: whether nonlinear or recursive multiplicative READ
extracts transferable information from one frozen 16-coordinate TreeHeap
route.

## Locked Pipeline

1. **Material lock**: use the exact A03 945-token list, 500K records from each
   registered NIO source, the registered SentencePiece model, seed `20001`,
   window `3`, and smoothing `0.05`. Record SHA-256 for source files,
   tokenizer, target IDs and experiment source.
2. **Context build**: reconstruct A/B/C distributions, save A/B and sealed-C
   matrices, and record content hashes.
3. **Background pretrain**: initialize the existing 16-leaf background from
   the locked seed, train 240 A/B-only steps, save checkpoint, reload it, and
   require route equality.
4. **Frozen route**: save the A/B route centroid and deterministic 80/20 token
   split with content hashes. No READ gradient may update the background.
5. **Task train**: compare a parameter-matched factorized linear READ, GELU
   MLP and ordered recursive sum/difference/product READ. Initialize every
   output head to the same global A/B marginal and require step-0 logits to be
   equal within `1e-8`. Run every arm for 1000 updates with the same optimizer,
   LR and full training rows. Record fixed checkpoints at
   `0,10,25,50,100,200,400,600,800,1000`; quality cannot stop training.
6. **Proof check**: evaluate train A/B, train C, unseen A/B and unseen sealed C.
   For the recursive arm also evaluate product-map removal and fixed route
   permutation. Save checkpoints and require reload equality.
7. **Report**: preserve A04 as the original smoke. R1 may refine but never
   overwrite it.

## Registered Claims

- `S1-READ-NONLINEAR-R1-C01`: at step 1000, MLP or recursive READ improves
  unseen-token C NLL over parameter-matched linear READ by at least `0.02`.
- `S1-READ-RECURSIVE-R1-C02`: at step 1000, recursive READ improves
  unseen-token C NLL over matched MLP by at least `0.01`.
- Intermediate curve minima are diagnostics only and cannot replace the
  registered final-step comparison.
- A recursive final gain is structurally attributable only if removing product
  maps or permuting the ordered route worsens unseen-C NLL by at least `0.01`.

## Formal Result (2026-09-18)

Io task `530` completed all registered stages and every mechanical gate. The
three arms started with exactly identical logits and had parameter counts
`113,499/113,499/113,393` for factorized-linear, MLP and recursive READ.

| READ | Train A/B NLL | Final unseen C NLL | Best diagnostic unseen C |
|---|---:|---:|---:|
| Factorized linear-16 | 4.671588 | **4.885752** | 4.869761 at step 100 |
| Matched MLP-16 | 4.539362 | 4.943969 | **4.867888 at step 100** |
| Recursive multiply-16 | **4.403997** | 4.986455 | 4.876085 at step 50 |

Both primary claims are unsupported. At the final registered step, MLP was
`0.058217` NLL worse than linear and recursive was `0.100703` worse than
linear. Even the best fixed diagnostic points differed by only `0.001873` in
favor of MLP, below the `0.02` gate.

Both structural ablations passed: product-map removal damaged recursive
unseen-C NLL by `0.418981`, and ordered-route permutation damaged it by
`3.671601`. The recursive arm therefore used multiplication and address order,
but used them to specialize more strongly to READ-train token rows. This is
evidence for expanded nonlinear fitting capacity, not transferable
multiresolution information.

The next capacity experiment must expose independently stored parent/detail
states and measure their conditional contribution. Increasing READ complexity
over the same frozen 16-coordinate route is not supported as the repair.
