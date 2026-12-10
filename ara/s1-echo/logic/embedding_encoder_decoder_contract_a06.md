# Embedding / Encoder / Decoder Contract A06

## Purpose

Prevent three different jobs from being treated as one model merely because
they all contain a TreeHeap-shaped computation or a module historically named
`decoder`. This document fixes the architecture boundary before another
end-to-end experiment is designed.

## Three Distinct Tasks

### 1. Token Background Installation

Input: one token's corpus-derived context observation `x_i`.

```text
context counts -> normalized observation x_i -> shared TreeHeap gates -> route e_i
```

The output is a token coordinate:

\[
e_i = R_{\theta_E}(x_i), \qquad e_i\in\Delta^{L-1}.
\]

The current training-only reconstruction head stores one context prototype
per leaf:

\[
\hat p_i = e_i Q.
\]

Its objective is context reconstruction plus routing regularizers:

\[
\mathcal L_{embed}
= CE(p_i,\hat p_i)
+\lambda_b\mathcal L_{balance}
+\lambda_s\mathcal L_{view\ stability}.
\]

This head must be called **background reconstruction head**, not language
decoder. It does not generate an ordered sentence and is not the product
decoder.

### 2. Sequence TreeHeap Encoder

Input: an ordered sequence of installed token coordinates and positions:

\[
(e_{t_1},e_{t_2},\ldots,e_{t_n};\ pos_1,\ldots,pos_n).
\]

The encoder must compose them through an explicit fold contract:

\[
H_{tree}=F_{\theta_F}(e_{t_1},\ldots,e_{t_n},pos).
\]

Its responsibility is to preserve task-relevant identity, order, local
relations, long-range relations, and any registered coarse/detail states. A
token route alone is not a sentence hidden state. Deterministic subtree sums
must not be described as independently learned parent memory.

### 3. Task Decoder / READ

Input: `H_tree`, the generation/query prefix, and the task protocol.

\[
p(y_k\mid y_{<k},H_{tree},task)
=D_{\theta_D}(y_{<k},H_{tree},task).
\]

Its objective may be translation, same-language generation, echo, QA, or a
registered structural proof. This is the only component that should be called
the product **decoder**.

## Parameter Ownership

The current implementation has no proven parameter-sharing contract between
the three tasks:

| Component | Parameters | Current role |
|---|---|---|
| Token installer | `theta_E`: TreeHeap gate weights/biases | Learn token routes from corpus context |
| Background reconstruction head | `Q`: historical `decoder_logits` | Train/audit token routes only |
| Sequence encoder | `theta_F` | Compose ordered token states |
| Task decoder | `theta_D` | Generate or answer from sentence state |

Reusing TreeHeap topology does not imply shared parameters or a private
encoder-decoder protocol. Any tying of `theta_E`, `theta_F`, and `theta_D`
must be a separately registered architecture choice.

## Required Handoff Artifact

The installer may hand the encoder an immutable or versioned embedding table:

```text
token_id -> route/coordinate e_i
```

Every handoff must record:

- vocabulary and tokenizer SHA-256;
- coordinate dimension, dtype, normalization and byte width;
- installer checkpoint and corpus release hashes;
- whether coordinates are frozen, jointly tuned, or updated through a
  constrained adapter;
- unknown/new-token installation rule;
- route drift and backward-compatibility measurements;
- reload equality.

The sequence experiment must compare at least:

- frozen installed coordinates;
- a matched random coordinate table;
- a matched conventional learned embedding table;
- optionally joint tuning, but only with an old-coordinate drift audit.

## Loss Separation

Do not report one aggregate loss without its ownership:

\[
\mathcal L_{total}
=\alpha\mathcal L_{embed}
+\beta\mathcal L_{encode/task}
+\gamma\mathcal L_{decode}
+\delta\mathcal L_{retention}.
\]

Each term needs a separate curve. If the installer is frozen, then
`L_embed` is an audit metric, not a gradient source. If it is trainable, the
retention term must measure old-route and old-readout drift.

## Scope Correction For A03--A05

- A03 measured the intrinsic rank of the token context field.
- A04 tested READ functions over one frozen 16-coordinate token route.
- A05 tested the resolution efficiency of the **token installer/background
  coordinate**, not the capacity of a sentence encoder or product decoder.

Therefore A05 cannot determine the required TreeHeap sentence width, model
parameter scale, translation capacity, or generation ceiling. Its valid result
is narrower: increasing installer leaves from 16 to 128 increased route rank
but produced only modest sealed-context transfer gain, with diminishing gain
after 64 leaves.

## Next Registered Question

Before end-to-end seq2seq training, test the handoff itself:

> Under the same sequence encoder and task decoder, do frozen TreeHeap-installed
> token coordinates improve convergence, held-out quality, or robustness over
> matched random and conventional learned embeddings?

This is an open architecture question. No positive claim is registered until
the controls, task corpus and fixed budget are specified.

