# TreeHeap Background Landmarks

## Claim

`S1-TH-BACKGROUND-C01`

A TreeHeap built only from long-run real-corpus token-context statistics can
serve as a measurable background prior: its fixed token landing coordinates
should predict held-out contexts and preserve a non-trivial fraction of human
lexical-similarity ordering without seeing the current sentence.

This is a background-association claim, not factual knowledge, reasoning, or
world-model proof.

## Construction

```text
corpus: first 200,000 WMT massive English-side lines
tokenizer: existing 32K SentencePiece model
targets: top 8,192 non-special pieces by train-corpus frequency
contexts: top 4,096 non-special pieces
window: 4 on each side
tree depth: 10
coordinate: ten soft right-branch probabilities
bootstrap builds: 3
```

To keep the larger build tractable, each split finds its leading direction by
deterministic covariance power iteration rather than a full SVD.  FOLD/UNFOLD
then uses the same temperature-controlled responsibility update as the prior
pilot.  No SimLex score enters construction.

## Background Measurements

1. Held-out context NLL against global unigram and random routes.
2. Tree partition stability across Poisson bootstrap corpus counts.
3. SimLex-999 Spearman correlation using negative route distance.
4. Controls: random route distance, token-frequency distance, direct Hellinger
   context distance, and a 64D SGNS baseline trained on the same count matrix.
5. Per-POS SimLex results and readable nearest neighbors.

Only SimLex pairs where both words are one SentencePiece and occur in the
8,192-token target vocabulary are evaluated.  Coverage is reported before any
score.

## Pre-registered Gates

```text
SimLex covered pairs >= 300
TreeHeap SimLex Spearman >= 0.12
TreeHeap rho - random-route rho >= 0.05
TreeHeap rho - frequency-only rho >= 0.03
TreeHeap rho / SGNS rho >= 0.35, when SGNS rho > 0
TreeHeap held-out NLL < global unigram NLL
TreeHeap held-out NLL < random-route NLL
TreeHeap bootstrap stability > random-route stability
mean leaf utilization >= 0.75
mean occupancy entropy >= 0.75
FOLD conservation max abs <= 1e-5
```

## Evidence Levels

```text
BG0: no held-out corpus signal
BG1: held-out corpus association only
BG2: external human similarity ordering exceeds controls
BG3: BG2 plus at least 35% of matched SGNS rho and stable landmarks
BG4: downstream factual/query usefulness (not tested here)
```

The formal claim is supported at BG2 or BG3 only if every registered gate for
that level passes.  A high NLL gain with weak SimLex remains BG1.

## Implementation Audit Note

The first formal attempt, task 452, exposed a route/leaf inconsistency: when a
soft node collapsed and the implementation used a deterministic median split,
the hard child path changed but the stored soft route did not. That run is
retained as failed implementation evidence. The corrected implementation
publishes the forced split as a one-hot route and records the number of such
fallback nodes.

## Boundaries

The benchmark is English lexical similarity over single-piece words. It does
not test multi-piece composition, polysemy, bilingual alignment, factual QA,
sentence generation, or dynamic context-conditioned landing.

## Result

Corrected io task 456 supports the preregistered BG2 point estimate. Held-out
NLL was `6.4483` versus random `6.6039` and global `6.7758`; SimLex-999 rho on
345 covered pairs was TreeHeap `0.1797`, random `0.0210`, frequency `0.1236`,
and direct Hellinger `0.0483`. Post-hoc 5,000-sample bootstrap kept the
Tree-minus-random interval above zero but not Tree-minus-frequency. The three
builds required `934/929/920` forced splits, so the evidence supports fixed
hierarchical background landmarks but exposes soft-responsibility collapse.
