# Frequency-Seeded Falling Embedding A08

## Core Hypothesis

Install tokens in descending corpus frequency. High-frequency tokens enter the
root first and create persistent sufficient statistics. Later tokens read the
existing node distributions, fall probabilistically through the tree, and
update only the nodes on their route. The accumulated node field is the
background; the route distribution is the token embedding.

This is not Huffman output coding and the root does not emit `the`. Frequency
determines installation order and statistical confidence. Context determines
branch direction.

## Corpus State

For token `w`, retain its context-count vector and total observed mass:

\[
c_w=(c_{w1},\ldots,c_{wV}),\qquad f_w=\sum_jc_{wj}.
\]

Sort tokens by decreasing `f_w`. A node `n` stores Dirichlet-style cumulative
counts rather than only a trainable vector:

\[
A_n=\alpha+\sum_w r_{wn}c_w,
\qquad
q_n=\frac{A_n}{\sum_jA_{nj}}.
\]

`r_wn` is the probability mass with which token `w` reaches node `n`.
`A_n` is explicit historical memory and can be checkpointed, merged and
audited without replaying an optimizer trajectory.

## Root Seeding

The first frequency band, not one manually selected word, initializes root:

\[
A_{root}^{(0)}=\alpha+\sum_{w\in topK}c_w.
\]

Words such as `the`, `of`, `的`, and `是` contribute strongly because they are
frequent. Their aggregate establishes the broad corpus background. No one
token is declared to be the semantic origin.

The first binary split cannot be obtained from frequency alone. After root is
seeded, use the residuals of the seed band relative to `q_root` to initialize
two child poles. The preregistered implementation should use a deterministic
farthest-pair or leading-residual-axis rule and preserve that choice in
evidence.

## Probabilistic Fall

At an initialized node with child predictive distributions `q_L,q_R`, compute
the token's branch posterior:

\[
\ell_c(w)=\log\pi_c-\beta\,D_{JS}(p_w,q_c),
\qquad
P(c\mid w,n)=softmax(\ell_L,\ell_R),
\]

where `p_w=c_w/f_w`, `pi_c` is the registered branch prior and `beta` is the
temperature. The complete leaf embedding is the product of conditional branch
probabilities along each path.

After routing `w`, update only reached nodes:

\[
A_c\leftarrow A_c+r_{wc}c_w.
\]

This makes the relation to the existing distribution explicit: a new token is
compared with stored child fields before it changes them.

## Why Frequency-First May Preserve History

If a node currently has mass `M` and distribution `q`, then adding token mass
`m` with distribution `p` gives:

\[
q'=\frac{Mq+mp}{M+m},
\qquad
q'-q=\frac{m}{M+m}(p-q).
\]

Therefore:

\[
\|q'-q\|\le\frac{m}{M+m}\|p-q\|.
\]

When high-frequency tokens establish a large `M` first, later low-frequency
tokens have a bounded effect on coarse nodes. This is the mathematical reason
to test descending-frequency installation. It is not a proof that semantic
routes remain stable: small prototype drift can still cross a branch boundary.

## Failure Risks

- Top-frequency function words may create a broad but semantically weak field.
- The first pair of child poles can impose lasting order dependence.
- Raw frequency weighting may suppress rare but coherent concepts.
- A popularity prior can cause rich-get-richer branch collapse.
- Updating prototypes can still change old routes even though counts are
  retained.
- Multilingual corpora may split by language before meaning.

The experiment must report these failures rather than only reconstruction
loss.

## Experiment A08-Toy

Generate a known mixture of context distributions with Zipf token frequencies.
Compare insertion orders:

1. descending frequency;
2. fixed random permutation;
3. ascending frequency.

Measure prototype error, true-cluster recovery, branch utilization, and route
drift of the first frequency decile after each later decile is inserted. This
establishes mechanism behavior before real-corpus interpretation.

## Experiment A08-Real

Use the locked 945-token count matrices, without sealed-C access during field
construction:

1. construct the field from A counts only;
2. route B through the frozen field to measure cross-view route stability;
3. route C only for final predictive NLL/JS and neighborhood evaluation;
4. compare descending/random/ascending orders and the current sigmoid-gate
   installer;
5. record every node's count hash, child initialization event, route version,
   utilization and old-token drift curve.

Primary questions, not yet numeric claims:

- Does descending-frequency installation reduce early-token route drift?
- Does it improve sealed-C prediction over random/ascending insertion?
- Does the resulting topology contain context structure beyond frequency
  ordering alone?
- Can a new token be inserted by updating local sufficient statistics without
  globally retraining gate parameters?

Numeric gates must be fixed after the toy distributions and metrics are
implemented, before running the real-corpus comparison.

## Night-Build Parameter Registry

| Parameter | Night values | Meaning |
|---|---|---|
| `leaves` | `16,32,64` | Route resolution |
| `seed_tokens` | `max(64,2*leaves)` | First installed tokens used to initialize all child poles |
| `order` | `descending,random,ascending` | Frequency installation order |
| `update` | `hard,soft` | One-path or posterior-mass sufficient-statistic update |
| `beta` | `8,16` | JS-distance inverse temperature |
| `balance` | `0,0.25,0.50` | Penalty against already high-mass children |
| `alpha` | `0.05` | Context-count smoothing |
| `split_iters` | `4` | Deterministic seed-band two-prototype refinement |
| `seeds` | `21001,21002,21003` | Random-order controls; deterministic orders run once because their result is seed-invariant |

Candidate bundles:

- `hard-u8`: hard update, `beta=8`, no balance prior.
- `soft-u8`: soft update, `beta=8`, no balance prior.
- `soft-b25`: soft update, `beta=8`, balance `0.25`.
- `soft-b50-t16`: soft update, `beta=16`, balance `0.50`.

The night build is exploratory and may not promote sealed-C winners into a
claim. It exists to expose parameter behavior and set later confirmatory gates.

## Night-Build Execution Contract

The queue is intentionally staged:

1. `A08-Toy`: 24 arms, mechanism and numerical smoke.
2. `A08-Real-Smoke`: 20K rows/source, 16 leaves, 12 arms.
3. `A08-Real-Formal`: 500K rows/source, 16/32/64 leaves, 60 arms.

The formal arm count is `3 leaves * 4 candidates * (1 descending + 3 random
seeds + 1 ascending)`. Deterministic orders are not redundantly repeated.
Every arm reports sealed-C predictive NLL, A/B route JS, early-seed route
drift, root drift, leaf utilization, occupancy entropy and finite-value status.

There is no quality-based early stop. Temporary non-monotonicity and a worse
NLL are observations, not infrastructure failures. Stop only for process
failure, non-finite outputs, evidence corruption or an invalid data contract.

The run is not a winner-selection proof. In particular, sealed-C is used to
describe the parameter surface; any selected bundle must be rerun later on a
new sealed split before it can support a confirmatory claim.

## Exploratory Result (2026-09-18)

Io tasks `537--539` completed the toy smoke, 20K/source real smoke and
500K/source formal night build. The formal sweep evaluated all 60 registered
arms over 945 active tokens in `2018.35` seconds; every arm was finite.

Across the 12 matched `(leaves, candidate)` groups, descending-frequency
installation reduced early-seed route drift in `12/12` comparisons against
the corresponding three-seed random mean. Mean drift changed from `0.109069`
for random ordering to `0.051704` for descending ordering, a difference of
`-0.0574`. This is exploratory support for the bounded-history mechanism.

That stability did not become better prediction. Mean sealed-C NLL was
`5.588657/5.354101/5.627078` for descending/random/ascending ordering. Descending
was worse than the random mean in `8/12` matched groups, with mean paired NLL
difference `+0.2346`. Its mean leaf utilization was also `0.0564` lower than
random. The best individual arm was `l16_hard-u8_random_s21001` at NLL
`5.042139`, utilization `0.9375` and seed drift `0.027735`.

Increasing leaves did not provide one universal direction. Mean NLL over the
whole surface improved from `5.49` at 16 leaves to `5.40` at 64 leaves, while
mean utilization fell from `0.69` to `0.32`. Under hard-random routing, 16
leaves was best; under high-temperature balanced-soft random routing, NLL
improved modestly toward 64 leaves. Resolution therefore interacts with the
route/update rule and cannot be selected from a global average alone.

Decision: retain frequency-first installation as a stability control, not as
the default embedding constructor. The next design problem is to preserve its
bounded old-route movement without sacrificing branch utilization or sealed-C
prediction. Because this sweep inspected sealed C and fixed no numeric gates,
any successor selected from it requires a fresh sealed split.
