# NIO Progressive BPE TreeHeap Fall B02

## Claim

`S1-NIO-BPE-FALL-C01`

The controlled B01 curriculum can be transferred to released NIO text. A
single inherited TreeHeap should learn corpus-context coordinates while BPE
units are installed from atomic pieces through repeated pieces and
progressively longer merges. Replay should preserve old routes without losing
held-out context likelihood relative to all-at-once training.

## Immutable Input

Use the non-overlapping broad members of `STONE2-CORE-v1`:

- `NioText-ZH-Integrity-2985K-v1`: 2,972,976 rows;
- `NioClean-ZHEN-S098-7M-v2`: 7,304,358 parallel rows, both sides;
- `NioQA-ZH-S090-v1`: 4,767,788 rows, prompt and response separately.

Do not also add S095 or S098 QA because they are nested subsets of S090. The
release root is `75caafdc24058eb96a957fd680b41789843eb3726e4febb4a110b7c96b38be29`.
The tokenizer is the existing 32K WMT BPE snapshot; record its SHA-256 in
evidence. Tokenizer fitting is not part of this claim.

## Curriculum

1. atomic pieces after removal of the SentencePiece word-boundary marker;
2. exact reduplication pieces such as `人人` when present;
3. two-character/piece merges;
4. three-to-four-character/piece merges;
5. longer BPE pieces.

For every full-token piece, restricted-vocabulary SentencePiece decoding is
memoized once, so each corpus text is encoded once and expanded into the five
registered resolutions. This avoids five independent full-corpus tokenization
passes while retaining the staged segmentation contract.

## Evidence Construction

- pass 1: scan every released row and count stage-specific piece frequencies;
- choose a bounded active vocabulary by held-in frequency with parent closure;
- pass 2: rescan every row and build stage-specific train/test context counts;
- deterministic test split: source-specific row index modulo 200;
- no text is dropped for length; long records are processed completely;
- cache pass receipts and matrices so interruption does not invalidate a
  completed pass.

"Full corpus" means every released record is scanned. It does not mean every
one of the 32K tokenizer pieces is made trainable in the first run.

## Arms

- progressive replay over all units installed so far;
- progressive new-only diagnostic;
- all-at-once exposure for the same total optimizer updates.

No per-token trainable embedding or per-phrase lookup is allowed. The shared
unfold gates and leaf context decoder are the only learned parameters.

## Registered Scale

Smoke before full execution:

- first 20,000 rows from each source;
- active target budget 512, 16 leaves, 40 steps per stage;
- seed `19901`.

Full run after mechanical smoke:

- all 15,045,122 released rows and all corresponding text fields;
- active target budget 2,048 plus required parent closure;
- 64 leaves, 120 steps per stage;
- context window 3, test modulus 200;
- seed `19901`;
- RTX 3090 remains capped at 270 W.

## Gates

Mechanical smoke gates:

- exact selected input row counts;
- finite counts, gradients, and metrics;
- mass conservation below `1e-6`;
- non-empty train and held-out context counts at every stage;
- every stage lowers its held-in NLL.

Claim gates for the full run:

- progressive held-out NLL no more than `0.05` above all-at-once;
- progressive held-out NLL at least `0.05` below new-only;
- replay accumulated old-route JS drift below new-only;
- merged units closer to registered parents than frequency-matched random
  units by both JS and path-prefix LCP;
- at least 75% of 64 leaves used without one leaf holding more than 10% of
  active units.

Failure is retained. This tests real-corpus BPE background installation, not
generation, translation, world knowledge, or automatic tokenizer learning.

## Smoke Result (2026-09-17)

Io task `514` completed the registered 20K-row-per-source smoke. It processed
60,000 records / 100,000 text fields, including about 15.82M full-BPE tokens.
All 32K tokenizer pieces decomposed at every stage with zero segmentation
fallbacks. Parent closure expanded the 512 requested targets to 950 units;
all five stages had non-empty train and held-out context evidence.

All mechanical gates passed. Test NLL was progressive replay/new-only/
all-at-once `4.557741/5.517087/4.609256`. Replay used all 16 leaves and had
less accumulated old-route drift (`0.289365`) than new-only (`0.379869`).
However, its largest leaf held `12.63%` of units and real BPE children were not
closer than frequency-matched controls: child/random JS
`0.481785/0.347428`, child/random LCP `1.13242/1.55698`. These are claim
outcomes, not mechanical failures, so the preregistered full run is
authorized without changing any gate.

## Full Result (2026-09-17)

Io task `515` completed the preregistered full run in `17,668.90` seconds.
Both corpus passes consumed exactly 15,045,122 records: 2,972,976 NioText,
7,304,358 NioClean-ZHEN, and 4,767,788 NioQA records. Pass 1 observed about
2.586B full-BPE tokens. Parent closure expanded 2,048 requested targets to
2,758 active units, including 1,959 registered binary merge links. Pass 2
produced 21,034,812,128 train and 105,997,746 held-out context pairs; every
curriculum stage had non-empty evidence.

All mechanical gates passed. Final held-out NLL for progressive replay,
new-only, and all-at-once was `5.143084/6.232678/5.175296`. Replay therefore
beat new-only by `1.089595` NLL and all-at-once by `0.032212`; its accumulated
old-route JS drift was `0.420100`, versus `1.493376` for new-only. Replay used
61/64 leaves (`95.31%`) and every replay stage reduced its held-in NLL.

The complete claim remains unsupported because two preregistered topology
gates failed. Replay's largest leaf held `10.33%` of units, narrowly above the
`10%` ceiling. Parent-child paths shared a longer prefix than random controls
(`2.0306` versus `1.4507`), but their context-distribution JS was worse
(`0.4760` versus `0.4087`). Thus scale repaired the smoke's LCP ordering and
nearly repaired branching, but did not establish distributional parent-child
affinity. The evidence supports progressive replay as a stable installation
curriculum; it does not yet support the stronger claim that the learned
TreeHeap geometry realizes BPE composition semantics.
