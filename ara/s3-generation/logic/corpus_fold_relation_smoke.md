# Corpus FOLD relation smoke

Status: completed mechanism smoke; no language-quality claim.

## Question

On a fixed real English-Chinese parallel-corpus slice, does an explicit
low-rank bilinear interaction inside FOLD produce a different early learning
signal from the current simple lifting shape and a parameter-matched generic
MLP FOLD?

The relation term is part of FOLD. No second attention/convolution pass and no
synthetic relation labels are introduced.

## Controls

- one deterministic reservoir sample from the existing WMT massive corpus;
- fixed `6000/1000/1000` train/valid/test rows;
- the same SentencePiece model, batch order, seed, optimizer and epoch count;
- identical source embeddings and decoder initial states across arms;
- decoder sees the root only, so leaves/details cannot bypass FOLD;
- matched FOLD parameter counts;
- original translation cross-entropy is the only training loss.

Arms:

1. `lifting`: `detail = right - P(left)` and
   `parent = left + 0.5 * detail`;
2. `mlp`: parameter-matched MLP over `[left; right]`;
3. `bilinear`: one FOLD with
   `rho = (Q left) elementwise_mul (K right)` and a learned projection of
   `rho` into the parent.

## Observations

- train and held-out NLL;
- short greedy generation, token BLEU-4 and non-empty rate;
- source-shuffle NLL damage;
- pair-breaking damage at every FOLD depth;
- bilinear-relation ablation damage;
- finite gradients, initial-state hashes and parameter counts.

## Boundary

This is a one-seed small-corpus smoke. It may identify a trainable candidate or
a broken implementation, but cannot establish a TreeHeap architecture result.
Any apparent advantage must survive independent corpus samples, seeds and a
longer matched budget before entering a formal claim.

## Runs

### R1: padding-layout pilot

Evidence: `evidence/s3_corpus_fold_relation_smoke/smoke_seed20261016`

R1 used source lengths 8--32 (before EOS) and a 64-slot heap. It completed and
showed that all three arms were trainable, but the final pair-breaking damage
was approximately zero. The reason is structural: fitting a 32-token source
plus EOS requires 33 slots, which selected the next power-of-two width (64),
while the upper half of the tree was empty for almost every row. Thus the last
FOLD often became a pass-through. R1 is retained as a pilot and as evidence for
this padding-layout failure mode; it is not the principal comparison.

Task 680 failed before execution because the taskd account could not traverse
the SSH user's temporary directory. Task 681 is the completed R1 run.

### R2: balanced 32-slot comparison

Evidence: `evidence/s3_corpus_fold_relation_smoke/smoke_seed20261016_r2_balanced32`

R2 restricted both sides to 16--31 tokens before EOS and used a 32-slot heap.
Every source therefore had tokens in both top-level subtrees and exercised the
root FOLD. All gradients were finite. The shared embedding and decoder initial
state hashes were identical. FOLD parameter counts were 37,152 (lifting),
37,088 (MLP), and 37,056 (bilinear), a maximum spread of 0.2584%.

| arm | test NLL | PPL | BLEU-4 | source-shuffle damage | mean pair-break damage |
| --- | ---: | ---: | ---: | ---: | ---: |
| lifting | 7.56635 | 1932.07 | 0.3557 | +0.15218 | +0.02841 |
| MLP | 7.52975 | 1862.64 | 0.2231 | +0.19812 | +0.07180 |
| bilinear | 7.52747 | 1858.40 | 0.2134 | +0.28515 | +0.11255 |

For the bilinear arm, zeroing only the learned relation branch after training
increased test NLL by 0.07034. Its per-depth pair-breaking damages from leaf
toward root were +0.14055, +0.12042, +0.09950, +0.08560, and +0.11667. The
branch was therefore used, and the result depended on correct pairings at every
tested depth.

## Interpretation

1. The real-corpus pipeline can train an explicit bilinear interaction inside
   recursive FOLD. Its relation branch is causally active under ablation.
2. Bilinear FOLD is more sensitive than both controls to source shuffling and
   pair breaking. This supports the narrow statement that it encodes more of
   the tested source/pair relationship in the root state.
3. Bilinear and generic MLP FOLD have nearly identical test NLL (difference
   0.00228). The current run does not show a QK-specific quality advantage over
   generic nonlinear capacity.
4. All BLEU values are below 0.36 and generated samples remain repetitive and
   unusable. Greater relation sensitivity has not yet become translation
   quality.
5. This is one seed, 6,000 training rows, and three epochs. It is sufficient to
   reject broken wiring and to nominate follow-up controls, not to replace the
   current FOLD or establish an architecture claim.

The next justified experiment is a multi-seed, longer-budget matched run on R2
with both NLL and generation quality reported. It should test whether the
bilinear-vs-MLP NLL difference persists and whether relation sensitivity ever
transfers to generation, rather than merely increasing dependence on source
perturbations.
