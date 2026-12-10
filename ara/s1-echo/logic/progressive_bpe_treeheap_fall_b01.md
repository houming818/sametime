# Progressive BPE TreeHeap Fall B01

## Correction

The target is not a second phrase-composition network after embedding. It is
a BPE-style curriculum over one shared TreeHeap background:

```text
base units -> repeated units -> compounds -> short phrases -> long phrases
```

Every new unit starts at root mass `1`, falls through the current shared
unfold gates, and then participates in continued background training. Old
units are replayed so that the meaning of an existing path is not silently
rewritten when longer units arrive.

This is **BPE-style representation installation**, not yet a replacement for
SentencePiece's frequency-based tokenizer. Merge order is controlled here so
the representation mechanism can be tested independently of merge discovery.

## Claim

`S1-BPE-FALL-C01`

If a base-token background is trained before progressively merged units are
introduced, one inherited TreeHeap can install longer units while preserving
useful old routes. A merged unit should occupy its own route but remain closer
to its children than to unrelated units. Replay should reduce old-route drift
relative to training only the newly added units.

## Shared Operator

For context observation `x`, node `j`, temperature `tau`, and incoming mass
`m_j`:

```text
g_j(x) = sigmoid((x W_j + b_j) / tau)
left_j  = m_j (1 - g_j)
right_j = m_j g_j
```

Children exactly conserve parent mass. The same `W,b` and leaf context
decoder survive every curriculum stage. There is no trainable lookup row per
token or per phrase.

## Controlled Material

- 24 roots and 8 modifiers;
- 8 reduplication bases;
- 192 root-modifier compounds;
- one short and one long phrase unit per compound;
- semantic, syntactic-role, and resolution labels form a fixed observation
  space across all stages;
- formal scale is roughly 600 progressively installed units.

The controlled labels make route quality measurable. They do not prove open
domain Chinese semantics or tokenizer quality.

## Arms

1. `progressive_replay`: inherit gates and train all units seen so far;
2. `progressive_new_only`: inherit gates but train only the newest stage;
3. `all_at_once`: expose the complete unit set from step zero for the same
   total number of optimizer updates.

## Measurements

- context reconstruction NLL before and after every stage;
- conservation, finite gradients, leaf utilization and occupancy entropy;
- route JS drift for old units after each installation;
- merged-unit JS to its two children versus unrelated controls;
- longest-common-prefix affinity to children versus random units;
- decoded top context labels for `葡萄`, `干`, `葡萄干`, its short phrase, and
  its long phrase.

## Registered Runs

Smoke:

- 8 roots, 4 modifiers, 8 leaves;
- 40 steps per stage;
- seed `19801`.

The smoke authorizes formal execution when the implementation is finite,
mass-conserving, and every replay stage can lower its own training NLL. The
remaining gates are claim outcomes and are not prerequisites for measuring
the claim at multiple seeds.

Formal after operational smoke:

- 24 roots, 8 modifiers, 32 leaves;
- 240 steps per stage;
- seeds `19801..19805`;
- RTX 3090 under the existing 270 W cap.

## Gates

- finite metrics and finite gradients;
- mass conservation error below `1e-6`;
- at least 75% of leaves used at the final formal stage;
- every progressive-replay stage lowers its own training NLL;
- final progressive-replay NLL is no worse than all-at-once by more than
  `0.05`;
- replay old-route JS drift is lower than new-only drift in at least four of
  five seeds;
- mean merged-to-child JS is lower than merged-to-random JS in at least four
  of five seeds;
- child longest-common-prefix affinity exceeds random affinity in at least
  four of five seeds.

Failure is retained. Passing supports the curriculum and shared routing
mechanism only; it does not yet support automatic BPE merge discovery,
generation, or translation.

## Result (2026-09-17)

Smoke task `508` and formal tasks `509--513` completed without OOM, non-finite
values, or conservation failure. Formal runs used 632 units, 38 fixed context
labels, 32 leaves, 240 steps per stage, and seeds `19801..19805`.

Across five seeds, final context NLL was:

```text
progressive replay:   3.139444
progressive new-only: 3.369956
all-at-once:          3.137172
```

Replay therefore retained almost all final reconstruction quality of
all-at-once exposure while strongly beating training only the newly installed
stage. In all five seeds, replay had less accumulated old-route JS drift than
new-only. Also in all five seeds, merged units were closer to their children
than to random units by both JS and path-prefix LCP. Mean child/random JS was
`0.238676/0.273477`; mean child/random LCP was `2.40137/1.39555`.

The strict claim is not fully supported because the registered final branch
utilization gate failed: only `20/22/25/23/21` of 32 leaves were used, a mean
of `22.2/32 = 0.69375`; only seed `19803` reached 75%. Mean occupancy entropy
was `0.76032`, and the largest leaf held about 71 units. Thus progressive BPE
installation, inheritance, and child affinity are supported in this
controlled field, but uniform branching is not. The next experiment must
separate whether unused leaves indicate excessive requested capacity or an
insufficient exclusion term; it must not silently change this result.

Decoded examples add a second limitation. Base units were readable (`干`
decoded `耐储存` first in every seed, and `葡萄` often decoded `甜`), but merged
units frequently decoded `resolution:base` ahead of semantic labels. The
shared leaf decoder currently mixes semantic content with resolution/stage
metadata. A successor should evaluate separate semantic and resolution heads
before claiming that longer BPE units preserve readable meaning.
