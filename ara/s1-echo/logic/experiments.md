# S1 Experiment Plan: Falsification First

Owner: Review Engineer
Writer: Codex
Created: 2026-06-16
Updated: 2026-06-16
Purpose: Convert SPR Echo from demo scripts into ARA-verifiable experiments.

## E1: Hash And Echo Smoke

Question: Does the implementation still reproduce the basic capacity and order-sensitivity claims?

Commands on io:

```bash
cd /data/homecicd/sametime/code/wmt
python3 spr_hash_cyclic.py
sudo -n python3 spr_echo_proof.py
```

Acceptance:

- Pure cyclic roll collision is true.
- Sign alternation separates reversed order.
- Effective leaf solo rate is at least 95%.
- BLEU-4 is at least 99 on the same WMT14 slice.

## E2: Shuffle Falsification

Question: Is SPR using semantic structure, or just token identity/capacity?

Design:

- Keep sentence lengths, token frequencies, and train/validation split fixed.
- Shuffle semantic labels or syntax labels across examples.
- Train/evaluate the same path-feature classifier on real vs shuffled labels.

Required metrics:

- real score
- shuffled score
- delta
- bootstrap confidence interval or repeated-seed mean/std

Pass condition:

Real labels must beat shuffled labels by a material margin. If not, claims S1-C10/S1-C11 stay open or become rejected.

## E3: Polysemy Routing

Question: Can one token route to different stable states under different contexts?

Initial target words:

- `light`: illumination vs weight
- `bank`: financial institution vs river side
- `charge`: payment/legal/electric senses

Design:

- Build minimal context pairs or sample from corpus.
- Extract SPR path or collapsed vector features per occurrence.
- Evaluate sense separation against labels.
- Compare to random hash, static token embedding, and bag-of-words context baseline.

Controlled proof result:

`spr_context_proof.py` passes the mechanism test on 2026-06-16:

```text
token_acc=0.429
context_acc=1.000
shuffled_acc=0.482
context_purity=1.000
```

This proves that the S1 path operator can separate senses when the route input includes a context signal. It does not prove real-corpus semantic routing.

Full pass condition:

SPR path/context features must separate senses above random hash and token-only baselines.

## E4: Baseline Battle

Question: Is SPR necessary?

Baselines:

- token frequency template
- nearest neighbor in embedding space
- random high-dimensional hash with same leaf capacity
- bag-of-words MLP

Pass condition:

SPR must beat cheap baselines on at least one semantic task while matching them on echo capacity.

## Reporting Contract

Every experiment output must write:

- command
- git or file timestamp
- dataset slice
- seed
- metrics
- failure mode if failed
- claim IDs affected

Evidence goes in `ara/s1-echo/evidence/README.md`.

---

## E5: Shallow Real-Sentence TreeHeap Write

Question:

```text
Can real short sentences be encoded into a shallow TreeHeap memory and queried
by root/subject/object/subheap probes?
```

Why this is the first post-M0 S1 step:

```text
M0 proved that TreeHeap operations can be defined.
S1 must now test whether data can be written into a TreeHeap-shaped memory.
```

Script:

```text
ara/s1-echo/src/shallow_treeheap_s1_probe.py
```

Remote host:

```text
ni.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/shallow_treeheap_s1_probe/
```

Dataset:

```text
curated real-word short sentences
train = 63
test  = 17
ood   = 10
vocab = 37
slots = root / subject / object
```

The OOD split contains lexical items unseen as train outputs:

```text
erin draws cup
nurse brings water
teacher holds book
...
```

Models:

| Model | Meaning |
|---|---|
| `bow_linear` | unordered bag-of-words linear probe |
| `seq_linear` | position-aware sequence linear probe |
| `soft_treeheap` | learned position-to-slot soft write plus copy-by-address memory |

Result:

| Model | Train exact | Test exact | OOD exact | Test subheap | OOD subheap |
|---|---:|---:|---:|---:|---:|
| `bow_linear` | 0.873 | 0.765 | 0.000 | 0.765 | 0.000 |
| `seq_linear` | 1.000 | 0.765 | 0.000 | 0.765 | 0.000 |
| `soft_treeheap` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Learned TreeHeap write:

```text
position 0 -> subject 0.9968
position 1 -> root    0.9968
position 2 -> object  0.9968
```

Decision:

```text
S1-C30 -> supported pilot
```

Interpretation:

```text
This supports the first S1 bridge: a learned shallow TreeHeap write can encode
real short sentences into queryable slots, and copy OOD lexical items by
address. It does not prove WMT, full syntax, deep TreeHeap, or superiority over
copy-capable sequence models.
```

Next falsification:

```text
Add variable length, modifiers, passive/OSV order, and matched pointer/copy
sequence baselines. If those baselines match TreeHeap, this pilot is only an
existence proof, not a TreeHeap advantage proof.
```

---

## E6: Frozen Embedding Compound Coordinate Probe

Question:

```text
Can a TreeHeap prob vector plus encoder use M0 diff/loss machinery to write two
word vectors into a zero TreeHeap and read out a compound concept vector close
to a frozen external world-coordinate target?
```

Distillation guard:

```text
The external embedding model is frozen and used only as a coordinate ruler.
This experiment must not claim that TreeHeap learned the external model's world
knowledge. It only tests whether TreeHeap can fit and generalize in that
coordinate system.
```

Script:

```text
ara/s1-echo/src/s1_world_model_compound_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Embedding source:

```text
sentence-transformers/all-MiniLM-L6-v2
local cached snapshot:
/home/nio/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
raw_dim = 384
projected_dim = 128
```

No `proxychains4` was needed for this run because the model snapshot was already
cached on `io`. If a future dataset or embedding is not cached, use
`proxychains4` explicitly and record the download command in the evidence.

Dataset:

```text
compound words
train = 20
test  = 11
ood   = 6
targets = 37
```

Examples:

```text
foot + ball -> football
basket + ball -> basketball
hand + ball -> handball
rain + coat -> raincoat
book + shelf -> bookshelf
flash + light -> flashlight
```

Models:

| Model | Meaning |
|---|---|
| `vector_add` | normalize(left + right), zero trainable parameters |
| `concat_mlp` | MLP over `[left, right, left*right, abs(left-right)]` |
| `treeheap_prob_vector_plus` | write left/right into a zero TreeHeap with probabilistic vector plus, then read out |

Result:

| Model | Train cosine | Test cosine | OOD cosine | Test top1 | OOD top1 |
|---|---:|---:|---:|---:|---:|
| `vector_add` | 0.7117 | 0.7256 | 0.7198 | 0.909 | 0.833 |
| `concat_mlp` | 1.0000 | 0.6269 | 0.5766 | 0.000 | 0.000 |
| `treeheap_prob_vector_plus` | 0.9999 | 0.5051 | 0.3919 | 0.000 | 0.000 |

Decision:

```text
S1-WM-C01 -> rejected pilot
```

Interpretation:

```text
The frozen embedding coordinate experiment did connect TreeHeap to an external
world-coordinate ruler, but the current TreeHeap encoder overfits the small
training set and fails OOD. Simple vector addition is a strong baseline for
compound coordinates and must be treated as the first baseline to beat.
```

Next action:

```text
Do not add more parameters to the current TreeHeap reader. Instead, constrain
the encoder so that TreeHeap structure actually matters: shared family slots,
subheap reuse, copy/read pointer constraints, and route entropy/collapse
controls. Then rerun against vector_add.
```

---

## E7: Local Corpus Embedding + Structured TreeHeap Kernel

Question:

```text
Can we avoid pretrained-vector distillation by training a small coordinate
space from local corpus co-occurrence, then test whether a structured TreeHeap
write/compose kernel improves over vector_add?
```

Script:

```text
ara/s1-echo/src/s1_corpus_embedding_kernel_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Coordinate source:

```text
local SGNS corpus embedding
external_model = false
vocab_size = 85
corpus_sentences = 888
skipgram_pairs = 10448
```

Kernel design:

```text
left token  -> left child
right token -> right child
root        -> compose kernel(left_child, right_child)
```

This is different from E6's unconstrained TreeHeap reader. The kernel design
forces the write operation to use TreeHeap structure.

Models:

| Model | Meaning |
|---|---|
| `vector_add` | normalize(left + right), zero trainable parameters |
| `concat_mlp` | MLP over `[left, right, left*right, abs(left-right)]` |
| `structured_treeheap_kernel` | child writes plus root compose kernel |

Result:

| Model | Train cosine | Test cosine | OOD cosine | OOD top1 |
|---|---:|---:|---:|---:|
| `vector_add` | 0.5705 | 0.5965 | 0.5785 | 0.000 |
| `concat_mlp` | 0.9994 | 0.6957 | 0.7321 | 0.167 |
| `structured_treeheap_kernel` | 0.9999 | 0.6801 | 0.7126 | 0.000 |

Decision:

```text
S1-WM-C02 -> supported pilot, narrow scope
```

Interpretation:

```text
The local-corpus coordinate setup removes the pretrained-vector advantage. In
this setting, structured TreeHeap kernel beats vector_add on OOD cosine and is
close to concat_mlp. However, OOD top1 is still 0, so the probe supports
coordinate closeness but not reliable target retrieval.
```

Next action:

```text
Run multi-seed/corpus variants and improve kernel constraints:
family slots, explicit subheap reuse, route collapse regularization, and
nearest-neighbor margin loss. The next proof should require OOD top1 or MRR
improvement, not only cosine.
```

---

## E8: WMT SentencePiece Echo Kernel Probe

Question:

```text
Can a structured TreeHeap kernel write and read real WMT SentencePiece short
sequences, using address/path structure rather than only flat token
memorization?
```

Why this follows E7:

```text
E7 tested a local co-occurrence coordinate system.
E8 returns to real WMT text, but uses an echo target rather than translation.
This isolates the write/read kernel before asking for semantic generation.
```

Script:

```text
ara/s1-echo/src/s1_wmt_echo_kernel_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_wmt_echo_kernel_probe/
```

Dataset:

```text
WMT17 English side
source file = /mnt/nas/datasets/wmt17/train.zh-en
SentencePiece model = /mnt/nas/datasets/wmt17/sp_bpe.model
samples = 3000
train/test/ood = 2400/300/300
token length = 3..8
average non-pad length = 5.9533
vocab limit including PAD = 2048
```

Kernel design:

```text
token id -> shared token embedding
position -> fixed heap leaf address
internal nodes -> shared bottom-up compose kernel
leaf readout -> shared decoder
```

This means the model is not free to read from an arbitrary flat vector. It must
write token states into leaf addresses, compose them upward through a TreeHeap,
and decode from leaf states.

Models:

| Model | Meaning |
|---|---|
| `bow_linear` | unordered bag-of-token baseline |
| `seq_mlp` | flat position-aware MLP baseline |
| `treeheap_kernel_echo` | fixed leaf write plus shared TreeHeap compose/read kernels |

Result:

| Model | Params | Test token | Test exact | OOD token | OOD exact |
|---|---:|---:|---:|---:|---:|
| `bow_linear` | 33,570,816 | 0.1679 | 0.0033 | 0.1659 | 0.0033 |
| `seq_mlp` | 16,794,112 | 0.5801 | 0.0567 | 0.5986 | 0.0533 |
| `treeheap_kernel_echo` | 423,104 | 0.9818 | 0.8900 | 0.9818 | 0.9000 |

Training traces:

```text
bow_linear loss:          7.5012 -> 2.6490 -> 1.0412
seq_mlp loss:             6.7628 -> 0.0105 -> 0.0034
treeheap_kernel_echo loss:6.0619 -> 0.0149 -> 0.0049
```

Decision:

```text
S1-WMT-ECHO-C01 -> supported pilot
```

Interpretation:

```text
TreeHeap kernel can write/read real WMT short BPE sequences in this echo
setting. The result supports address/path-sensitive kernel design: the
TreeHeap model is much smaller than the flat sequence MLP but generalizes much
better on held-out and OOD short sequences.
```

What this does not prove:

```text
not translation
not semantic world model
not compression
not long-sequence syntax
not victory over copy-capable sequence baselines
```

Next falsification:

```text
1. length 8 -> 16/32 echo
2. noisy echo: mask/drop/swap one token, ask kernel to restore
3. subheap query: read a phrase/window, not the whole sequence
4. matched copy/pointer sequence baseline
5. multi-seed and larger WMT slices
```

---

## E8b: Explicit Echo Encoder / Decoder Interface

Question:

```text
Can we implement the hard TreeHeap echo encoder and decoder contract directly?
```

Why this follows the recent S1 work:

```text
E8 proved a learned TreeHeap echo kernel can approximate short WMT echo.
SPR-035/034 clarified ordered internal readout.
SPR-038 clarified state gradients.
E8b pins down the algebraic encoder/decoder interface before replacing pieces
with learned kernels.
```

Script:

```text
ara/s1-echo/src/s1_echo_encoder_decoder_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_echo_encoder_decoder_probe/
```

Dataset:

```text
source = wmt_sentencepiece
wmt_path = /mnt/nas/datasets/wmt17/train.zh-en
spm_model = /mnt/nas/datasets/wmt17/sp_bpe.model
samples = 2000
train/test/ood = 1600/200/200
length = 3..8
vocab_limit = 1024
```

Design:

```text
learned_parameters = 0
encoder = token sequence -> ordered TreeHeap leaves -> internal NodeState summaries
decoder = root length + path-addressed leaf/subheap reads -> token sequence
uses_target_heap_in_decoder = false
```

Result:

| Split | Sequence exact | Leaf acc | Subheap exact | Summary exact |
|---|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| test | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ood | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Expanded result:

```text
out = ara/s1-echo/evidence/s1_echo_encoder_decoder_probe_expanded/
samples = 20000
train/test/ood = 16000/2000/2000
length = 3..16
vocab_limit = 4096
sample_nodes = 31
```

| Split | Sequence exact | Leaf acc | Subheap exact | Summary exact |
|---|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| test | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ood | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

The expanded run includes padded/empty subheap queries because it samples all
internal nodes; future learned/semantic variants should report non-empty
subheap metrics separately.

Decision:

```text
S1-ECHO-ED-C01 -> supported pilot
```

Interpretation:

```text
The hard/algebraic echo encoder-decoder interface is closed. This gives the
next learned experiment a clean target: approximate ordered write, compose,
path read, and subheap decode without using target heap labels at decode time.
```

What this does not prove:

```text
not translation
not learned semantic encoding
not compression
not superiority over neural baselines
not noisy-channel correction
```

---

## E9: WMT Multi-Kernel Specialization Probe

Question:

```text
If TreeHeap has a bank of convolution-style kernels, will structural
perturbation tasks push those kernels to specialize, or will they remain
redundant?
```

Relation to Transformer multi-head:

```text
Transformer multi-head attention gives different heads the opportunity to
learn different relations, but it does not guarantee every head is useful.
This experiment asks the analogous TreeHeap question: do multiple tree kernels
actually differentiate under gradient pressure?
```

Script:

```text
ara/s1-echo/src/s1_wmt_multikernel_specialization_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_wmt_multikernel_specialization_probe/
ara/s1-echo/evidence/s1_wmt_multikernel_specialization_probe_common512/
```

Dataset:

```text
WMT17 English side
SentencePiece model = /mnt/nas/datasets/wmt17/sp_bpe.model
samples = 4000
train/test/ood = 3200/400/400
token length = 4..8
```

Tasks:

| Task | Meaning |
|---|---|
| `echo` | reconstruct the original sequence |
| `mask_restore` | one token is masked; reconstruct the sequence |
| `left_query` | read the left subheap |
| `right_query` | read the right subheap |
| `mirror` | reconstruct the reversed sequence |

Model design:

```text
token id -> leaf embedding
leaf addresses -> complete binary heap leaves
internal node -> kernel(left_child, right_child)
task query -> soft gate over K kernels
selected node -> task decoder
```

The multi-kernel model has four kernels. The single-kernel model has the same
TreeHeap shape but only one compose kernel.

Predict:

```text
P-S1-MK01:
If structural perturbation creates useful gradient pressure, multi-kernel
TreeHeap should outperform single-kernel TreeHeap, and kernel gates/ablations
should show task-dependent specialization.
```

Pass gate:

```text
multi OOD mean exact - single OOD mean exact >= 0.05
multi OOD mean exact >= 0.65
at least two task argmax kernels are used
max ablation exact drop >= 0.10
```

Run A: full vocab pilot

```text
vocab limit including PAD/MASK = 2049
epochs = 28
```

Result:

| Model | Params | OOD mean exact |
|---|---:|---:|
| `single_kernel_treeheap` | 4,641,545 | 0.0495 |
| `multi_kernel_treeheap` | 4,938,764 | 0.0600 |

Specialization signals:

```text
task_argmax_kernel = {
  echo: 2,
  mask_restore: 1,
  left_query: 3,
  right_query: 3,
  mirror: 0
}
unique_argmax_kernels = 4
max_ood_ablation_exact_drop = 0.1100
```

Run B: common-token pilot

```text
vocab limit including PAD/MASK = 513
epochs = 60
```

Result:

| Model | Params | OOD mean exact |
|---|---:|---:|
| `single_kernel_treeheap` | 1,286,921 | 0.1275 |
| `multi_kernel_treeheap` | 1,584,140 | 0.1420 |

Task exact on OOD:

| Task | Single exact | Multi exact |
|---|---:|---:|
| `echo` | 0.0300 | 0.0375 |
| `mask_restore` | 0.0050 | 0.0025 |
| `left_query` | 0.1475 | 0.1775 |
| `right_query` | 0.4525 | 0.4925 |
| `mirror` | 0.0025 | 0.0000 |

Specialization signals:

```text
task_argmax_kernel = {
  echo: 0,
  mask_restore: 1,
  left_query: 0,
  right_query: 3,
  mirror: 2
}
unique_argmax_kernels = 4
max_ood_ablation_exact_drop = 0.3050
drop_kernel_0 left_query = 0.1775
drop_kernel_3 right_query = 0.3050
```

Decision:

```text
S1-MK-C01 -> open / mixed pilot
```

Interpretation:

```text
The positive signal is real: task gates use different kernels, and kernel
ablation causes task-specific damage, especially for left/right subheap
queries. This supports the idea that structural perturbation can create
kernel differentiation pressure.

The negative signal is also real: OOD mean exact is low, multi-kernel improves
single-kernel by only 0.0105 to 0.0145, and echo/mask/mirror remain weak under
the current root-bottleneck decoder. Therefore this is not yet a supported
multi-kernel capability proof.
```

Next action:

```text
1. Replace single root bottleneck decoding with path-conditioned read kernels.
2. Keep subheap/path/noise tasks, but score token accuracy and exact separately.
3. Add matched flat MLP and small Transformer baselines.
4. Add kernel dropout and task-free query variants to test whether
   specialization survives without explicit task labels.
```

---

## E10: WMT Probabilistic Read Collapse Kernel Probe

Question:

```text
Can TreeHeap read be implemented as a query-conditioned collapse process from
arr[1], where each step chooses stop/left/right, instead of decoding every
answer from the root bottleneck?
```

Why this follows E9:

```text
E9 showed that a root-bottleneck decoder makes multi-kernel tasks hard.
SPR-032 tests the missing read mechanism directly: do not ask the root to
contain the whole answer; let a read kernel walk the TreeHeap address/path.
```

Script:

```text
ara/s1-echo/src/s1_probabilistic_read_kernel_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_probabilistic_read_kernel_probe/
ara/s1-echo/evidence/s1_probabilistic_read_kernel_probe_b32/
```

Dataset:

```text
WMT17 English side
SentencePiece model = /mnt/nas/datasets/wmt17/sp_bpe.model
samples = 3000
train/test/ood = 2400/300/300
token length = 4..8
vocab limit including PAD = 513
```

Toy target:

```text
1. Write the short BPE sequence into the leaves of a complete binary heap.
2. Query a target heap node id.
3. If the target is a leaf, return the token id at that leaf.
4. If the target is an internal node, return a checksum bucket of the whole
   subheap span.
```

The internal checksum is intentionally synthetic. It gives `stop` at an
internal node a measurable meaning:

```text
stop at leaf     -> read one token
stop at internal -> read a subheap summary
```

Models:

| Model | Meaning |
|---|---|
| `root_query_decoder` | TreeEncoder root state plus query id directly predicts the answer. This is the root bottleneck baseline. |
| `probabilistic_read_kernel` | TreeEncoder states plus `K_read(q, h_node, path)` choose `stop/left/right`; hard mode is a tail-recursive while loop, soft mode is frontier probability accumulation. |

Predict:

```text
P-S1-READ01:
If TreeHeap read should be a probabilistic path collapse, then a read kernel
should beat root-only decoding on OOD queries, route accurately from arr[1],
and support both leaf stop and internal stop.
```

Pass gate:

```text
tail_recursive_interpreter_ok = true
read OOD hard acc >= 0.80
route acc >= 0.95
read OOD hard acc - root OOD acc >= 0.20
internal stop route acc >= 0.90
leaf stop route acc >= 0.90
```

Run A: 128 checksum buckets

```text
epochs = 40
labels = 641
```

Result:

| Model | Params | OOD acc | OOD internal | OOD leaf | Route acc |
|---|---:|---:|---:|---:|---:|
| `root_query_decoder` | 398,209 | 0.0638 | 0.0205 | 0.1066 | n/a |
| `probabilistic_read_kernel` | 499,588 | 0.6124 | 0.2214 | 0.9989 | 1.0000 |

Run B: 32 checksum buckets diagnostic

```text
epochs = 80
labels = 545
```

Result:

| Model | Params | OOD acc | OOD internal | OOD leaf | Route acc |
|---|---:|---:|---:|---:|---:|
| `root_query_decoder` | 373,537 | 0.1184 | 0.0765 | 0.1598 | n/a |
| `probabilistic_read_kernel` | 474,916 | 0.7177 | 0.4332 | 0.9989 | 1.0000 |

Decision:

```text
S1-READ-C01 -> open / mixed pilot
```

Interpretation:

```text
The positive result is strong: path collapse from arr[1] is learnable, and
the hard tail-recursive read and soft frontier read agree. The read kernel
nearly solves leaf copy, and beats the root bottleneck by 0.55 to 0.60 OOD
accuracy.

The negative result is also important: internal subheap summaries are still
weak. Reducing checksum buckets from 128 to 32 improves internal OOD accuracy
from 0.2214 to 0.4332, but this is not enough to claim solved subheap meaning.
```

What this does not prove:

```text
not translation
not semantic world model
not unsupervised route learning
not long-sequence syntax
not solved internal subheap summaries
```

Next action:

```text
1. Replace arbitrary checksum labels with compositional subheap targets:
   length, first/last token, bag checksum, or learned phrase vector.
2. Add a matched pointer/Transformer read baseline.
3. Remove or weaken route supervision to test whether the path kernel can
   learn collapse from answer loss alone.
4. Feed this read kernel back into the multi-kernel tasks from E9.
```

---

## E11: WMT Algebraic Internal Readout Probe

Question:

```text
After a probabilistic read kernel reaches an internal TreeHeap node, does
internal-node readout become easier if the target is an algebraically natural
subheap attribute instead of an arbitrary checksum bucket?
```

Why this follows E10:

```text
E10 proved that path collapse from arr[1] can route to the target node, but
internal checksum labels stayed weak. E11 tests whether the failure was caused
by asking the internal state to predict an unnatural label.
```

Script:

```text
ara/s1-echo/src/s1_algebraic_readout_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_algebraic_readout_probe/
ara/s1-echo/evidence/s1_algebraic_readout_probe_b16/
```

Dataset:

```text
WMT17 English side
SentencePiece model = /mnt/nas/datasets/wmt17/sp_bpe.model
samples = 5000
train/test/ood = 4000/500/500
token length = 4..8
vocab limit including PAD = 513
```

Targets:

| Target | Meaning |
|---|---|
| `length` | number of non-pad tokens in the queried subheap span |
| `first` | first non-pad token in the subheap span |
| `last` | last non-pad token in the subheap span |
| `residue` | side diagnostic for possible modular folding; not part of the core claim |
| `prefix0` | first ordered token slot |
| `prefix1` | second ordered token slot |

Models:

| Model | Meaning |
|---|---|
| `root_query_decoder` | TreeEncoder root state plus query id predicts all targets. This is the root bottleneck baseline. |
| `routed_state_decoder` | Target node state plus query id predicts all targets. This assumes E10's route collapse has selected the node. |
| `algebraic_oracle` | Deterministic TreeHeap span decoder. This is the mathematical upper bound, not a trainable model. |

Predict:

```text
P-S1-READ02:
If internal TreeHeap state contains useful algebraic subheap information, then
routed internal-node state should beat root bottleneck on natural subheap
attributes: length, first token, last token, and ordered prefix. The residue
column is recorded only as a side diagnostic for modular-folding speculation.
```

Run A: natural readout plus 64-bucket residue diagnostic

```text
epochs = 80
```

Internal OOD result:

| Model | Length | First | Last | Residue | Prefix0 | Prefix1 | Mean | Exact all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `root_query_decoder` | 0.8388 | 0.5543 | 0.2387 | 0.0847 | 0.5543 | 0.3756 | 0.4411 | 0.0516 |
| `routed_state_decoder` | 0.9886 | 0.9277 | 0.8725 | 0.3675 | 0.9267 | 0.8725 | 0.8259 | 0.3571 |
| `algebraic_oracle` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Run B: natural readout plus 16-bucket residue diagnostic

```text
epochs = 80
```

Internal OOD result:

| Model | Length | First | Last | Residue | Prefix0 | Prefix1 | Mean | Exact all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `root_query_decoder` | 0.8527 | 0.5624 | 0.2303 | 0.1087 | 0.5637 | 0.3675 | 0.4476 | 0.0380 |
| `routed_state_decoder` | 0.9919 | 0.9355 | 0.9011 | 0.5203 | 0.9367 | 0.8849 | 0.8617 | 0.4755 |
| `algebraic_oracle` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Decision:

```text
S1-READ-C02 -> supported pilot
```

Interpretation:

```text
This supports the idea that internal-node readout should first target natural
TreeHeap algebraic attributes. Routed node state is much better than the root
bottleneck on length, first/last token, and ordered prefix. The residue column
is kept as a diagnostic artifact only; it should not decide whether S1-READ-C02
passes or fails.
```

What this does not prove:

```text
not translation
not semantic phrase meaning
not unsupervised route discovery
not long-sequence syntax
not superiority over Transformer/pointer baselines
```

Next action:

```text
1. Add matched pointer/Transformer read baselines.
2. Remove teacher-forced target node state and connect E10 route probabilities
   to E11 algebraic readout.
3. Use the natural algebraic readout as the base for semantic phrase decoders.
```

---

## E12: Ordered Fold Kernel Probe

Question:

```text
When a 1D ordered token array is folded into a TreeHeap, what must be preserved
for natural internal-node readout to work?
```

Why this follows E11:

```text
E11 clarified that residue/mod should not decide SPR-034. E12 separates the
issue: first prove that order-preserving TreeHeap fold is sufficient for
natural subheap readout, then treat modulo/cyclic folding as a later optional
operator.
```

Script:

```text
ara/s1-echo/src/s1_ordered_fold_kernel_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_ordered_fold_kernel_probe/
```

Dataset:

```text
pure toy data
samples = 5000
sequence length = 8..16
max_len = 16
vocab = 257
mod_base = 4
```

Models:

| Model | Meaning |
|---|---|
| `ordered_tree_fold` | Complete binary TreeHeap. Leaf addresses preserve original order; internal nodes compose exact subheap summaries. |
| `bag_root_fold` | Collapses the whole sequence into one global/root summary, losing subheap locality. |
| `modulo_fold_base4` | Folds positions by `position % 4` before answering; this intentionally aliases distant positions. |

Targets:

```text
length, first, last, prefix0, prefix1
```

Predict:

```text
P-S1-FOLD01:
If natural TreeHeap readout depends on ordered path/address preservation, then
ordered_tree_fold should be exact, while bag/global fold and early modulo fold
should lose subheap locality. Modulo may still be useful later, but not as a
replacement for the first ordered fold.
```

Result:

| Model | Length | First | Last | Prefix0 | Prefix1 | Mean natural | Exact all |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ordered_tree_fold` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `bag_root_fold` | 0.0888 | 0.3236 | 0.3236 | 0.3236 | 0.3235 | 0.2766 | 0.0888 |
| `modulo_fold_base4` | 0.0888 | 0.4032 | 0.4034 | 0.4032 | 0.4036 | 0.3405 | 0.0888 |

Derived:

```text
ordered_minus_bag_mean_natural = +0.7234
ordered_minus_mod_mean_natural = +0.6595
pilot_pass = true
```

Decision:

```text
S1-FOLD-C01 -> supported pilot
```

Interpretation:

```text
The first fold from a linear ordered array into a TreeHeap must preserve leaf
address/path locality. A bag/root collapse cannot answer local subheap
queries. An early modulo/cyclic fold aliases positions and also fails natural
subheap readout. This does not reject modulo as a later operator; it only says
modulo should be studied as a separate folding kernel after ordered structure
exists.
```

What this does not prove:

```text
not translation
not learned semantic routing
not a neural baseline battle
not proof that modulo is useless
not long real syntax
```

Next action:

```text
1. Connect ordered fold with probabilistic route collapse from E10.
2. Add learned baselines: flat MLP, pointer network, small Transformer read.
3. Separately design a modulo/cyclic folding experiment where the target is
   truly periodic, not natural subheap readout.
```

---

## E13: Controllable Fold Manifold Probe

Question:

```text
Can TreeHeap fold quality be controlled by kernel variables, so that output
structure moves from noisy blocks toward stable product-like blocks along a
measurable surface?
```

Why this follows E12:

```text
E12 proved that order-preserving fold is necessary for natural readout.
SPR-036 then reframed language fold as latent placement and attraction.
E13 connects the algebra/product gap: expose kernel controls and measure how
the generated fold changes.
```

Script:

```text
ara/s1-echo/src/s1_controllable_manifold_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_controllable_manifold_probe/
```

Dataset:

```text
pure toy relation field
sentence cases = 4
seeds = 64
weights = {0, 0.25, 0.5, 1, 2, 4}
```

Example cases:

```text
the cat is running for a car
the book that i bought yesterday is expensive
```

Kernel score:

```text
score(A, B)
  = relation_weight * relation(A, B)
  + order_weight    * order(A, B)
  - balance_penalty
  + noise
```

Predict:

```text
P-S1-MANIFOLD01:
If kernel controls can form a product-facing fold manifold, then increasing
relation/order control should improve block F1 from low-control noisy output
toward stable target blocks.
```

Result:

| Metric | Value |
|---|---:|
| low-control mean F1 | 0.0828 |
| best mean F1 | 0.8148 |
| high-sum-control mean F1 | 0.8148 |
| diagonal gain | 0.7319 |
| product cells | 22 |
| pilot pass | true |

Decision:

```text
S1-MANIFOLD-C01 -> supported pilot
```

Interpretation:

```text
On a transparent toy relation field, fold quality can be treated as a control
surface over kernel variables. This supports a product-development method:
debug TreeHeap by exposing controls, structure quality, energies, and
uncertainty, not only by asking whether final generation is good.
```

What this does not prove:

```text
not WMT
not unsupervised relation discovery
not natural language understanding
not Transformer superiority
not that these two knobs are final
```

Next action:

```text
Replace the toy relation field with a relation field estimated from real data:
co-occurrence, weak dependency pairs, masked-token restoration, or contrastive
phrase pairs. Rerun the same control-surface analysis.
```

---

## E14: Heap-State Relaxation Probe

Question:

```text
Can gradient information update the current TreeHeap state H itself, rather
than only updating kernel parameters theta?
```

Why this follows E13:

```text
E13 proved a manually controlled fold surface. Houming818 then proposed that
the gradient on this surface may also act as heap balance adjustment:
H <- H - eta * grad_H E(H).
```

Script:

```text
ara/s1-echo/src/s1_heap_state_relaxation_probe.py
```

Remote host:

```text
io.grepcode.cn
```

Evidence:

```text
ara/s1-echo/evidence/s1_heap_state_relaxation_probe/
```

Design:

```text
theta_updated = false
heap_state_updated = true
target_heap_used_in_loss = false
loss_type = energy over current heap state
```

Scalar energy:

```text
E = (left - right)^2 + (root - (left + right) / 2)^2
```

Vector energy:

```text
parent-child consistency + relation-anchor consistency
```

Result:

| Metric | Value |
|---|---:|
| scalar energy ratio | 2.47e-31 |
| scalar left delta | +1.0000 |
| scalar right delta | -1.0000 |
| mean vector energy ratio | 1.24e-13 |
| max vector energy ratio | 3.69e-13 |
| mean centroid error drop | 3.0393 |
| pass rate | 1.0000 |
| pilot pass | true |

Decision:

```text
S1-RELAX-C01 -> supported pilot
```

Interpretation:

```text
TreeHeap has a state-gradient path in addition to parameter-gradient learning.
The current arr[i] values can be moved by gradients from a differentiable
energy function while fixed address rules and fixed kernel coefficients remain
unchanged.
```

What this does not prove:

```text
not WMT
not natural language understanding
not unsupervised relation-field learning
not Transformer superiority
```
## P-S1-KERNEL39: Parameter TreeHeap Learns A Local Convolution Kernel

Status: executed
Claim: S1-KERNEL-LEARN-C01
Design: `logic/kernel_parameter_learning.md`
Script: `src/s1_kernel_parameter_learning_probe.py`
Evidence: `evidence/s1_kernel_parameter_learning_probe/`

### Question

Can a parameter TreeHeap `Theta` learn the hidden local convolution kernel
that maps each internal node and its children to a new state?

### Toy Data

Use complete binary heaps:

```text
        h1
      /    \
    h2      h3
   /  \    /  \
 h4   h5 h6   h7
```

Hidden kernel:

```text
theta* = [1, 1, 1]
```

Target:

```text
y1 = h1 + h2 + h3
y2 = h2 + h4 + h5
y3 = h3 + h6 + h7
```

Example:

```text
H  = [1,2,3,4,5,6,7]
H' = [6,11,16,4,5,6,7]
```

### Pass Gate

- learned `Theta` is close to `[1,1,1]`
- train/test/OOD MSE is low
- wrong-address baseline fails or is materially worse
- result updates `Theta`, not only `H`

### Result

```text
pilot_pass = true
learned_theta = [0.9999999999999998, 0.9999999999999998, 1.0000000000000004]
theta_l2_error = 5.43896e-16
treeheap_test_mse = 8.78177e-31
treeheap_ood_mse = 8.92978e-30
wrong_address_test_mse = 5.92848
flat_global_test_mse = 3.56010
```

Decision:

```text
S1-KERNEL-LEARN-C01 -> supported pilot
```

### Boundary

This is a kernel-learning proof, not a language proof.

## P-S1-KERNEL40: Mirror / Chiral Kernel Flip

Status: executed
Claim: S1-KERNEL-MIRROR-C01
Design: `logic/mirror_kernel_symmetry.md`
Script: `src/s1_mirror_kernel_symmetry_probe.py`
Evidence: `evidence/s1_mirror_kernel_symmetry_probe/`

### Question

Can a geometric left/right mirror on TreeHeap be implemented as algebraic
permutation of heap addresses and local kernel slots?

Can scalar loss learn the mirrored root/left/right slot assignment without
claiming rotation-angle learning or full 3D fold?

### Definition

Physical mirror:

```text
M(1)=1
M(2)=3, M(3)=2
M(4)=7, M(5)=6, M(6)=5, M(7)=4
```

Kernel:

```text
theta = [root,left,right]
P_lr(theta) = [root,right,left]
```

Expected law:

```text
P_m K_theta(H) = K_{P_lr theta}(P_m H)
```

### Pass Gate

- flipped-kernel equivariance error near zero
- unflipped kernel fails on mirrored heaps
- learned mirrored kernel recovers `[root,right,left]`
- learned left slot matches original right coefficient
- learned right slot matches original left coefficient

### Result

```text
pilot_pass = true
test_max_flipped_error = 8.88e-16
ood_max_flipped_error = 3.55e-15
test_mean_unflipped_error = 6.4372
learned_theta = [0.5000000000000002, -0.7499999999999998, 1.2499999999999996]
theta_mirror_l2_error = 5.44e-16
left_slot_learns_original_right_error = 2.22e-16
right_slot_learns_original_left_error = 4.44e-16
learned_test_mse = 1.01e-30
learned_ood_mse = 9.76e-30
```

Decision:

```text
S1-KERNEL-MIRROR-C01 -> supported pilot
```

### Boundary

This is a local algebraic/convolution proof, not a language proof. It is also
not a rotation-angle proof or a full 3D fold proof.

## P-S1-RECURSIVE-ROUTE01: Recursive TreeHeap Route

Status: executed
Claim: S1-RECURSIVE-ROUTE-C01
Design: `logic/s1_recursive_treeheap_route.md`
Script: `src/s1_recursive_treeheap_route_probe.py`
Evidence: `evidence/s1_recursive_treeheap_route_probe/`

### Question

Can S1 mirror recovery be implemented as a real recursive TreeHeap route instead
of a flat `L x L` route matrix?

### Definition

A flat route matrix is:

```text
route_logits[length, out_pos, in_pos]
state = route @ leaf
```

A TreeHeap route is:

```text
i = 1
S_i = [arr[i], arr[2i], arr[2i+1]]
K_theta(q, S_i, address_i) -> stop/left/right
if left:  i = 2i
if right: i = 2i + 1
if stop:  read arr[i]
```

### Pass Gate

- hard TreeHeap mirror oracle reaches OOD exact 1.0
- learned recursive route reaches OOD exact >= 0.99
- evidence includes actual `stop/left/right` action traces
- old length-indexed flat route matrix fails on unseen lengths

### Result

```text
data = /mnt/nas/datasets/wmt_massive/train.massive.zh-en.tsv
samples = 20,000
heap max_len = 32
train lengths = 3..24
OOD lengths = 25..32

oracle_ood_exact = 1.0000
recursive_ood_exact = 1.0000
recursive_ood_token_acc = 1.0000
flat_length_matrix_ood_exact = 0.0000
flat_length_matrix_ood_token_acc = 0.0097
pilot_pass = true
```

Example route:

```json
{
  "pos": 0,
  "target_leaf": 31,
  "actions": [2, 2, 2, 2, 2, 0],
  "node": 63
}
```

Here `2` means `right`, and `0` means `stop`.

Decision:

```text
S1-RECURSIVE-ROUTE-C01 -> supported pilot
```

### Boundary

This repairs the mechanism boundary for S1 route proofs. It does not prove
translation, semantic grounding, unsupervised span discovery, or natural
language trigger learning. The target position is still supervised. The next
control should compare against flat shared route and pointer baselines.

## P-S1-CONTENT-ROUTE01: Content-Aware Recursive TreeHeap Route

Status: executed
Claim: S1-CONTENT-ROUTE-C01
Script: `src/s1_content_treeheap_route_probe.py`
Evidence: `evidence/s1_content_treeheap_route_probe_20k_e5/`

### Question

Does recursive routing still work when the kernel reads heap content instead of
precomputed geometry-answer features?

### Definition

Allowed kernel input:

```text
query token summary
arr[i]
arr[2i]
arr[2i+1]
```

Forbidden shortcut:

```text
target-in-left flag
target-in-right flag
precomputed interval answer
```

### Result

```text
data = /mnt/nas/datasets/wmt_massive/train.massive.zh-en.tsv
samples = 20,000
vocab = 1024
heap max_len = 32
train lengths = 3..24
OOD lengths = 25..32

train_route_steps = 352110
ood_route_steps = 44130
dense_feature_memory_mb = 6191.25
content_epoch_sec ~= 12.8

OOD step_acc = 0.9983
OOD route_exact = 0.9902
flat_length_matrix OOD token_acc = 0.0029
flat_length_matrix OOD exact = 0.0000
pilot_pass = true
```

### Boundary

This is still a controlled echo route proof. It uses supervised query tokens,
bag/count summaries, and unique-token query positions. It is not translation,
semantic grounding, or unsupervised span discovery.

The complexity profile says the dense proof form is not scalable:

```text
vocab=1024 => dense feature memory ~= 6.2GB
```

The next implementation should replace vocab-count summaries with compact
64D/128D subheap embeddings and generate route examples on the fly.

## P-S1-COMPACT-CONTENT-ROUTE01: Compact Content-Aware Route

Status: executed / mixed
Claim: S1-COMPACT-CONTENT-ROUTE-C01
Script: `src/s1_compact_content_treeheap_route_probe.py`
Evidence:

```text
evidence/s1_compact_content_treeheap_route_probe_20k_e5/
evidence/s1_compact_content_treeheap_route_probe_20k_d128_e8/
```

### Question

Can the dense content-aware proof be converted into a compact TreeHeap
subheap embedding without losing recursive route accuracy?

### Mechanism

The dense proof represented each node with a 1024D vocab-count vector. The
compact proof instead fixes a random token embedding table and computes:

```text
leaf token id -> fixed d-dimensional token vector
arr[i]        -> sum of token vectors under node i
kernel input  -> query, arr[i], arr[left(i)], arr[right(i)]
kernel output -> stop / left / right
```

No target interval flags, target-in-left/right flags, or geometry-answer bits
are provided. The kernel still has to read heap content.

### Result

64D run:

```text
samples = 20,000
vocab = 1024
heap max_len = 32
train lengths = 3..24
OOD lengths = 25..32

train_route_steps = 352110
ood_route_steps = 44130
compact_memory_mb = 324.84
dense_prior_memory_mb = 6191.25
memory_reduction_x = 19.06

OOD step_acc = 0.9973
OOD route_exact = 0.9838
flat_length_matrix OOD token_acc = 0.0029
flat_length_matrix OOD exact = 0.0000
pilot_pass = false
```

128D follow-up:

```text
compact_memory_mb = 637.59
memory_reduction_x = 9.71
OOD step_acc = 0.9973
OOD route_exact = 0.9837
pilot_pass = false
```

### Decision

```text
S1-COMPACT-CONTENT-ROUTE-C01 -> open / mixed pilot
```

The useful result is memory reduction: 64D compact embeddings cut the dense
feature memory estimate from about `6.2GB` to `325MB`.

The blocker is path-level exactness. Step accuracy remains high, but a route is
a sequence of local decisions; small per-step errors compound over depth.
Increasing the compact dimension from 64D to 128D did not improve OOD route
exactness, so this is probably not a simple dimension shortage.

### Boundary

This does not defeat the content-aware route design. It says that naive compact
sum embeddings are not yet a drop-in replacement for dense vocab-count subheap
summaries. The next proof should test learned token/subheap embeddings,
normalization, collision controls, repeated-token cases, and matched pointer
baselines.

## P-S1-SEMANTIC-PREFIX01: Semantic Prefix Compression

Status: executed / supported toy
Claim: S1-SEMANTIC-PREFIX-C01
Script: `src/s1_semantic_prefix_compression_probe.py`
Evidence: `evidence/s1_semantic_prefix_compression_probe/`

### Question

Can a TreeHeap-like semantic prefix support deductive transfer to an unseen
leaf pair?

The motivating example:

```text
amoxicillin -> medicine -> consumable
eat accepts consumable
therefore eat + amoxicillin should be accepted
```

The pair `eat + amoxicillin` is intentionally absent from training.

### Mechanism

The toy world gives each object a semantic prefix path:

```text
rice        -> entity -> consumable -> food
noodle      -> entity -> consumable -> food
apple       -> entity -> consumable -> food
amoxicillin -> entity -> consumable -> medicine
ibuprofen   -> entity -> consumable -> medicine
water       -> entity -> drinkable  -> beverage
shirt       -> entity -> wearable   -> clothing
car         -> entity -> drivable   -> vehicle
```

The semantic-prefix model receives features equivalent to:

```text
(verb, object prefix class)
```

So `eat + rice` and `eat + amoxicillin` share the internal node:

```text
consumable
```

Baselines:

```text
pair_memory       = exact seen positive pair lookup
pair_logistic     = pair-id feature only
token_additive    = verb-id + object-id, no prefix class
semantic_prefix   = verb + object semantic prefix
```

### Result

```text
train_size = 72
test_size = 10

pair_memory_test_acc     = 0.4
pair_logistic_test_acc   = 0.4
token_additive_test_acc  = 0.6
semantic_prefix_test_acc = 1.0
semantic_prefix_train_acc = 1.0
```

Key held-out case:

```text
question = Can eat + amoxicillin be accepted without that pair in training?

pair_memory:
  gold = 1
  pred = 0

semantic_prefix:
  path = [entity, consumable, medicine]
  gold = 1
  prob = 0.7088
  pred = 1
```

### Decision

```text
S1-SEMANTIC-PREFIX-C01 -> supported toy
```

This supports the narrow claim that prefix structure can carry a deductive
transfer signal that pair memorization does not have.

### Boundary

The semantic ontology is supervised and hand-provided. This proof does not show
that TreeHeap can learn semantic prefixes from raw text, does not prove WMT
translation, and does not prove natural-language understanding. The next proof
must learn or induce prefix nodes from data, or connect the prefix state to a
real corpus co-occurrence signal.

## P-S1-ENCODER-OBS01: Encoder as World Observer

Status: planned
Claim: S1-ENCODER-OBS-C01
Design: `logic/s1_encoder_world_observer.md`

### Question

Can a TreeHeap encoder infer useful placement, fold, and prefix structure from
observation statistics rather than receiving food/medicine-style labels?

### Core Hypothesis

TreeHeap ordering should be selected by compressibility:

```text
good TreeHeap placement
  = preserves echo
  + predicts context
  + aligns positive observations
  + separates mismatched observations
  + reduces description length
```

### Reviewed Minimal Loss

```text
L = L_echo + L_context_prediction
```

The first proof intentionally does not include InfoNCE, replacement
consistency, or description-length pressure.  Those losses are reserved for
later ablation if the minimal gate works.

The context term is positive-observation learning plus a density constraint:

```text
observed pair      -> positive
unobserved pair    -> unknown, not automatically negative
score density      -> kept near observed pair density
```

This matters because held-out transfer would be impossible if every missing
verb-object pair were trained as a negative.

### Learnable TreeHeap Parts

```text
Theta_place:
  object leaf -> soft prefix/internal-node slot

Theta_compose:
  objects assigned to one slot -> prefix state

context read:
  verb/context -> prefix compatibility -> object probability bucket
```

This directly addresses SPR-047's compact-state blocker: passive random sums
are not enough; placement and compose must be learned.

### Synthetic First Corpus

Training uses only observations, not class labels:

```text
eat rice
eat noodle
eat apple
cook rice
cook noodle
cook apple

take amoxicillin
take ibuprofen
prescribe amoxicillin
prescribe ibuprofen

drink water
drink milk
pour water
pour milk
```

### Predict

If the hypothesis is right:

```text
structured corpus -> stable latent prefixes and held-out transfer
shuffled corpus   -> prefix structure collapses
```

More concretely:

```text
structured cluster purity > shuffled cluster purity
structured pairwise F1    > shuffled pairwise F1
structured heldout MRR    > shuffled heldout MRR
```

### Planned Metrics

Labels may be used only for audit, not training:

```text
echo exact
cluster purity / ARI / NMI
held-out transfer
structured-vs-shuffled gap
```

Current implementation reports cluster purity, pairwise F1, heldout top-k/MRR,
heldout beats-other-category, echo accuracy, and context cell accuracy.

### Execution

Script:

```text
ara/s1-echo/src/s1_encoder_minimal_observer_probe.py
```

Evidence target:

```text
ara/s1-echo/evidence/s1_encoder_minimal_observer_probe_overnight/
```

### Boundary

This is not yet an executed proof. It is the next review target before writing
the experiment. The main risk is that the proposed losses merely recreate a
flat embedding cluster rather than a TreeHeap-specific prefix state.

## P-S1-ANNEAL-SPACE01: Annealed FOLD/UNFOLD Token Space

Status: executed / supported controlled pilot
Claim: S1-ANNEAL-SPACE-C01
Design: `logic/annealed_fold_unfold_token_space.md`
Script: `src/s1_annealed_fold_unfold_token_space.py`
Evidence: `evidence/s1_annealed_fold_unfold_token_space/`

### Question

Can the token coordinate system be generated by TreeHeap itself, rather than
starting from a randomly placed trainable embedding table?

### Intervention

The observer converts token-context counts into probability distributions.
There is no learned token vector.  At each internal node, UNFOLD computes a
soft left/right assignment from Hellinger distance and temperature; FOLD
recomputes child prototypes from those responsibilities.  Cooling recursively
creates a route-probability coordinate.

### Controls

```text
structured observations
context-shuffled observations with equal per-token count
random routes over the structured observations
```

Labels are hidden from FOLD/UNFOLD and used only to audit whether routes recover
the controlled latent law.  Independent held-out observations test whether
leaf prototypes predict context rather than only partition train counts.

### Registered Gates

```text
purity gap vs shuffled >= 0.20
purity gap vs random route >= 0.20
pairwise-F1 gap vs shuffled >= 0.20
held-out NLL better than both controls
route stability better than shuffled
leaf utilization >= 0.75
normalized occupancy entropy >= 0.80
FOLD parent/children conservation max error <= 1e-6
```

Passing conservation without passing semantic/control gates is only numerical
closure.  It must not be reported as semantic token geometry.

### Result

Formal io task `446` ran 24 seeds (`19001..19024`) and produced 72 complete
arm records.  All values were finite and all nine preregistered gates passed.

```text
                         structured   shuffled   random_route
heldout context NLL          2.7745     8.6505         3.6886
cluster purity               1.0000     0.3991         0.3906
pairwise F1                  0.7438     0.0740         0.0850
route kNN top3               0.8902     0.1148         0.1105
leaf utilization             0.9948     0.9974         0.9714
occupancy entropy            0.9441     0.9760         0.9471
route stability              0.7094     0.2296         0.2368
```

Structured FOLD conservation max-abs mean was `1.02e-16`.  The important
control is that all arms occupied almost all leaves, while only the structured
arm recovered the latent law.  Purity `1.0` with pairwise-F1 `0.7438` means
every leaf was category-pure, but some categories were split across multiple
leaves; the pilot discovered separation but not a one-category/one-leaf code.

Decision:

```text
S1-ANNEAL-SPACE-C01 -> supported controlled pilot
```

The next gate is a real-corpus frequency-matched experiment with flat
clustering and SGNS/NCE baselines.  No WMT or generation claim follows from
this controlled result.

## P-S1-ANNEAL-SPACE-REAL01: Real-Corpus Annealed Token Space

Status: executed / supported real-corpus pilot with topology warning
Claim: S1-ANNEAL-SPACE-REAL-C01
Design: `logic/real_corpus_annealed_token_space.md`
Script: `src/s1_real_corpus_annealed_token_space.py`
Evidence: `evidence/s1_real_corpus_annealed_token_space/`

This is the real-data bridge for `S1-ANNEAL-SPACE-C01`.  It scans the English
side of WMT massive, forms token-context count matrices with the existing 32K
SentencePiece model, and reserves deterministic lines for held-out context
prediction.  No category label is available.

Matched controls are frequency-bin row permutation, random routes, flat
K-means with the same number of leaves, and an expected SGNS/NCE baseline.
The registered decision uses held-out NLL, bootstrap co-cluster stability,
SGNS neighbor overlap, leaf occupancy, and FOLD conservation.  Readable nearest
neighbors are evidence for inspection only and are not a pass condition.

### Result

io task `449` scanned 200,000 WMT massive English-side lines and produced
4,283,059 SentencePiece tokens, 6,599,588 train context pairs, and 735,369
deterministic held-out pairs.  Eight bootstrap seeds completed with finite
metrics.  All aggregate preregistered gates passed.

```text
held-out context NLL
  TreeHeap                 5.35895
  frequency shuffle       5.82061
  random route            5.46101
  flat K-means            5.36257
  expected SGNS           5.20325
  token empirical ref     5.20890
  global unigram ref      5.56978

co-cluster stability
  TreeHeap                 0.35096
  frequency shuffle       0.08583
  random route            0.03122
  flat K-means            0.59186

top-10 neighbor overlap with SGNS
  TreeHeap                 0.17148
  random route            0.02014
  flat K-means            0.12593
```

TreeHeap captures about `58.4%` of the held-out NLL improvement available
between the global reference and token-specific empirical reference, using a
five-component route coordinate.  Its NLL is statistically tied with flat
K-means under this pilot, while SGNS remains materially better.  TreeHeap is
less stable than flat K-means and seed `19105` partially collapses to
utilization `0.71875` and occupancy entropy `0.5093`.

Decision:

```text
S1-ANNEAL-SPACE-REAL-C01 -> supported real-corpus pilot
TreeHeap topology superiority             -> not supported
split/occupancy robustness                -> open
```

The next intervention should target the unstable bifurcation/occupancy rule,
not simply add more corpus or declare the current tree optimal.

## P-S1-PRIVATE-CODEC01: Private Codec Forest

Status: executed
Claim: S1-PRIVATE-CODEC-C01
Design: `logic/s1_private_codec_forest.md`
Script: `src/s1_private_codec_forest_probe.py`
Evidence: `evidence/s1_private_codec_forest_probe/`

### Question

Can scalar loss write information into a parameter TreeHeap forest, and can two
separate heads compose serially on a held-out intermediate state?

### Setup

Use a finite toy vocabulary:

```text
rice, noodle, apple, mango, amoxicillin, ibuprofen, stone, car
```

Train:

```text
Theta_food          -> rice / noodle / apple / mango
Theta_rice_apple    -> rice / apple / stone
Theta_noodle_mango  -> noodle / mango / car
Theta_fruit_filter  -> reusable fruit filter
```

Held-out compositions:

```text
fruit_filter(food()) -> apple / mango
fruit_filter(rice_apple()) -> apple
fruit_filter(noodle_mango()) -> mango
```

The direct held-out composition loss is not used during training. The
multi-source setup is important because a single `food -> apple/mango` target
can be faked by a constant output.

### Predict

If TreeHeap can serve as a private parameter codec:

```text
food head loss falls
filter head loss falls
held-out serial composition recovers apple/mango
constant-output and untrained baselines are worse
parameter TreeHeap arr[i] actually moves under gradient
```

### Result

```text
pilot_pass = true
heldout_serial_mean_ce = 0.2312
constant_baseline_mean_ce = 0.7140
untrained_composition_mean_ce = 2.0131
heldout_support_correct = true
source_food_ce = 1.3864
```

All pass checks are true:

```text
source_ce_low
heldout_composition_ce_low
heldout_support_correct
constant_baseline_worse
untrained_worse
theta_moved
```

Decision:

```text
S1-PRIVATE-CODEC-C01 -> supported pilot
```

### Boundary

This is a toy learning-mechanism proof, not natural-language semantics, WMT
translation, or unsupervised ontology discovery.

## P-S1-MASK-KERNEL01: Mask Kernel Structure Extraction

Status: executed / weak positive
Claim: S1-MASK-KERNEL-C01
Design: `logic/s1_mask_kernel_structure_extraction.md`
Script: `src/s1_mask_kernel_structure_extraction_probe.py`
Evidence: `evidence/s1_mask_kernel_structure_extraction_probe/`

### Question

Can a TreeHeap mask kernel convolve over a masked sentence state and output a
probability bucket of plausible fillers, rather than only echoing or memorizing
an observed token?

### Controlled Corpus

Examples:

```text
I ate rice
I ate noodles
I cooked rice
```

Held-out:

```text
I cooked [MASK] -> noodles
```

Gold classes such as `food`, `drink`, and `place` are hidden during training
and used only for top-k bucket-purity audit.

### Baselines

```text
pair memory
BoW MLP
flat sequence MLP
shuffled TreeHeap
```

### Predict

```text
TreeHeap held-out MRR > pair memory
TreeHeap held-out MRR > shuffled TreeHeap
TreeHeap bucket purity > shuffled TreeHeap
TreeHeap output has useful entropy, not a pure single-token collapse
```

If BoW/flat baselines match or beat TreeHeap, the result is only weak or mixed,
not a strong TreeHeap advantage.

### Result

```text
decision = weak positive / baseline-contested
pilot_pass = true

treeheap heldout MRR/top5/purity/entropy = 0.2833 / 1.0000 / 0.8667 / 0.6998
pair     heldout MRR/top5/purity         = 0.1200 / 0.0000 / 0.4000
bow      heldout MRR/top5/purity         = 0.2833 / 1.0000 / 0.8667
flat     heldout MRR/top5/purity         = 0.1976 / 0.5000 / 0.6000
shuffled heldout MRR/top5/purity         = 0.2532 / 0.6667 / 0.4667
```

Decision:

```text
S1-MASK-KERNEL-C01 -> weak positive / baseline-contested
```

Interpretation:

TreeHeap does produce useful probability buckets and beats pair memory and the
shuffled control. However, BoW MLP matches TreeHeap on this toy corpus, so the
result does not yet establish a TreeHeap-specific structural advantage. The
next dataset must require substructure/path/local-span information beyond a
single verb-context cue.

## P-S1-SEM-HUFF01: Semantic Huffman Tree Loss

Status: moved / superseded by S3
Former claim: S1-SEM-HUFF-C01
Replacement claim: `S3-SEM-HUFF-GEN-C01`
Replacement design: `../s3-generation/logic/semantic_huffman_generation.md`

### Reason

This hypothesis is not a good S1 echo task. Echo is only a regularizer for
preserving information. The semantic Huffman objective needs generation:

```text
TreeHeap code -> internal probability bucket -> route/collapse -> surface text
```

Future proofs should be registered under S3, not S1.
## P-S1-TH-BACKGROUND01: TreeHeap Background Landmarks

**Status:** completed / BG2 point estimate supported / annealing branch collapse open
**Claim:** `S1-TH-BACKGROUND-C01`
**Design:** `treeheap_background_landmarks.md`

### Question

Can a fixed TreeHeap landing map, built only from long-run corpus statistics and
without current-sentence context, preserve measurable lexical background
association?

### Construction

- Corpus: first 200,000 valid English-side lines from the existing WMT massive
  training file.
- Tokenizer: the existing 32K SentencePiece model.
- Targets/contexts: top 8,192 / 4,096 corpus pieces.
- Observation: symmetric context window 4; every tenth source line is held out.
- Tree: depth 10, deterministic power-iteration split direction, soft annealed
  FOLD/UNFOLD responsibilities, three Poisson bootstrap builds.
- Matched baseline: 64D SGNS trained from the same count matrix.
- External ruler: SimLex-999; its labels are never used to construct the tree.

### Smoke

Use 20,000 lines, 1,024 targets, 512 contexts, depth 6, two bootstrap builds,
four EM steps, three power steps, and 100 SGNS steps.  Smoke checks execution,
finite values, evidence writing, conservation, and route variation only; its
reduced SimLex coverage cannot decide the claim.

### Formal Gates

- SimLex covered pairs >= 300.
- TreeHeap SimLex Spearman >= 0.12.
- TreeHeap rho exceeds random route by >= 0.05 and frequency-only by >= 0.03.
- TreeHeap retains >= 35% of positive matched-SGNS rho.
- TreeHeap held-out NLL beats global unigram and random routes.
- TreeHeap bootstrap stability beats random-route stability.
- Mean leaf utilization and normalized occupancy entropy are each >= 0.75.
- FOLD conservation max absolute error <= 1e-5.

### Interpretation Boundary

`BG1` means corpus association only. `BG2` additionally means agreement with
human lexical-similarity ordering beyond controls. `BG3` additionally requires
useful SGNS retention and stable, non-collapsed landmarks. This experiment does
not test facts, QA, sentence generation, context-conditioned senses, or world
knowledge in the strong sense.

### Result

Task 452 is retained as failed implementation evidence because its forced hard
splits and published soft routes disagreed. Corrected task 456 reached BG2:
Tree/random/global held-out NLL `6.4483/6.6039/6.7758`; SimLex-999 rho over 345
pairs Tree/random/frequency/Hellinger `0.1797/0.0210/0.1236/0.0483`. A 5,000
sample post-hoc bootstrap kept Tree-minus-random positive at the 95% lower
bound (`0.0064`) but Tree-minus-frequency crossed zero (`-0.0979..0.2071`).
Roughly nine tenths of internal nodes required deterministic fallback splits,
so fixed background landmarks are supported more strongly than the soft
annealing branch mechanism. Evidence:
`evidence/s1_treeheap_background_landmarks/formal_r1_200k_seed19201/`.
## P-S1-TH-EMBED-FP01: Single-TH Embedding Fixed Point

**Status:** completed / mechanism supported / quality advantage not supported
**Claim:** `S1-TH-EMBED-FP-C01`
**Design:** `th_embedding_fixed_point.md`

Train one token embedding table and one shared TreeHeap from fixed real-corpus
positive/negative pairs. The same TreeHeap transforms each token repeatedly;
one contrastive loss updates both parameter bodies. Smoke must pass the
gradient, finite-loss, held-out ordering, path-prefix, utilization, and entropy
gates before the bounded `1/2/4/8` repeat ladder is submitted.

### Result and follow-up

Smoke task 458 passed. Formal tasks 460--463 completed without runtime faults.
Repeated falls increased route utilization and entropy but did not beat the
matched embedding-only held-out accuracy. A bounded follow-up is registered:
r8 seeds `19302/19303` for 1,000 steps, plus r2/r8 seed `19301` for 5,000
steps, all from scratch on the same immutable cache. These runs distinguish
seed variance from insufficient optimization; they do not change the model or
the evaluation contract.

Tasks 464--465 ran r8 robustness references at seeds `19302/19303`; they are
not pooled into the causal estimate. Their Tree-minus-baseline accuracy deltas
were `+0.0007/-0.0016`, compared with `-0.0040` for the fixed primary seed
`19301`, while all three margin deltas were negative. Tasks 466--467 kept seed
`19301` fixed and extended r2/r8 to 5,000 steps. Their accuracy deltas were
`-0.00365/-0.00100`; longer r8 narrowed but did not close the gap, while r2
worsened. Route prefix structure remained measurable, but utilization and
entropy fell with longer optimization. The exact tested objective is closed as
a mechanism-positive, quality-negative result. See
`evidence/s1_th_embedding_fixed_point/REPORT.zh.md`.

Read-only task 468 audited all routing levels in the fixed-seed r2/r8 1K/5K
checkpoints. Soft decisions did not saturate: minimum branch entropy remained
`0.9971` bits and saturated mass (`p<0.05` or `p>0.95`) was zero. Therefore the
fall in hard-leaf utilization is an argmax crowding symptom, not confident
route collapse. A successor should maximize hierarchical route information by
reducing per-token conditional branch entropy while retaining marginal branch
entropy; balancing hard occupancy alone is not the registered intervention.

## P-S1-TH-ROUTE-INFO01: Hierarchical Route Information

**Status:** completed / tested scalar objective rejected
**Claim:** `S1-TH-ROUTE-INFO-C01`
**Design:** `th_route_information_objective.md`

Keep seed `19301`, data, batches, model, pair-NCE loss, and evaluation fixed.
Add only `lambda * (H(B|X,N) - H(B|N))` to the TreeHeap arm. The existing
zero-weight Smoke is the control; weights `0.05` and `0.20` are the two bounded
interventions. A read-only route audit decides whether soft decisions sharpen.
No formal run is permitted until the Smoke weight is selected by the registered
route-entropy and pair-ordering gates.

Tasks 469--470 show that weights `0.05/0.20` are too small: minimum branch
entropy moved by less than `1e-5` bit. Both interventions fail the registered
`0.01`-bit route gate. The step-1 gradient ratio justifies one bounded scale
calibration at weights `256/1024`, with seed, batches, architecture, and gates
unchanged. These retries are not formal evidence unless one passes all gates.

## P-S1-BALANCED-CAPACITY01: Balanced Capacity Before Semantics

**Status:** completed / smoke supported
**Claim:** `S1-BALANCED-CAPACITY-C01`
**Design:** `balanced_capacity_semantic_tree.md`

Remove NCE and trainable embeddings. Build `P(context|token)` from held-in WMT
lines, recursively project each node onto two exact equal-capacity children,
and update child prototypes by FOLD means in Hellinger space. Compare with
balanced random and balanced frequency ordering under identical leaf capacity.
Held-out lines evaluate context NLL and semantic-neighbor prefix length. Seed
`19401` is fixed and used only for controls and audit sampling.

Task 475 is retained as a pre-compute configuration failure. Corrected task
476 passed every gate: exact four-token leaf capacity, utilization/entropy
`1.0/1.0`, semantic/random/frequency held-out NLL
`4.78872/4.85255/4.87903`, semantic/random/frequency held-out neighbor LCP
`2.02214/0.94531/1.28255`, random-pair LCP `1.03255`, and FOLD conservation
error `5.55e-17`. Evidence:
`evidence/s1_balanced_capacity_semantic_tree/smoke_50k_seed19401_r1/`.

## P-S1-BALANCED-CAPACITY02: Vocabulary-Scale Ladder

**Status:** completed / scale supported
**Claim:** `S1-BALANCED-CAPACITY-C01`
**Design:** `balanced_capacity_semantic_tree.md`

Run two deterministic scale points using the same construction and immutable
WMT source: `(200K lines, 512 targets, 1024 contexts, depth 7)` and `(500K
lines, 1024 targets, 2048 contexts, depth 8)`. Both preserve four token types
per leaf. Seed `19401` remains restricted to balanced-random controls and
random-pair audits. Each point must independently report all P01 metrics.
Scale is supported only if exact capacity/full use/conservation stay valid and
semantic held-out NLL plus neighbor LCP both beat balanced random and balanced
frequency controls. Runtime or memory failures stop the ladder; a quality-gate
failure is recorded without rewriting P01.

Tasks 477--478 completed. At 512 targets, semantic/random/frequency NLL was
`5.26116/5.33487/5.37730` and neighbor LCP was
`2.45964/1.01888/1.25065`. At 1024 targets the corresponding values were
`5.70540/5.78394/5.83967` and `2.79785/0.99219/1.27572`. Both runs retained
exact four-token leaf capacity, full use, entropy `1.0`, and conservation error
`5.55e-17`; all registered gates passed. Raw summaries retain the P01 label
from the initial script; task IDs and this preregistration map them to P02.
Evidence: `evidence/s1_balanced_capacity_semantic_tree/`.

## P-S1-BALANCED-CAPACITY03: Differentiable Capacity-Constrained Readout

**Status:** completed / discrete readout rejected
**Claim:** `S1-BALANCED-CAPACITY-TRAIN-C01`
**Design:** `differentiable_balanced_capacity.md`

Use fixed real-corpus Hellinger observations and deterministic balanced-tree
initialization. Train only shared leaf context distributions with held-in
context cross entropy. The intervention obtains token-to-leaf mass through
log-domain Sinkhorn; a matched row-softmax arm removes only the capacity
projection. No NCE, negative sampling, random token embedding, or held-out
gradient is permitted. Smoke uses WMT 100K, 256 targets, 512 contexts, depth
6, 200 Adam steps at learning rate `0.01`, temperature `0.20`, and 30
Sinkhorn iterations. Registered gates are defined in the design document.

Pre-formal task 479 exposed insufficient Sinkhorn convergence at temperature
`0.08`. No-gradient audits 480--481 showed that 120 sharp iterations still
missed the row-mass gate, while temperature `0.20` with 30 iterations reached
row/column errors `9.78e-6/9.54e-7`. The temperature amendment was registered
before any formal gradient run; quality gates were not changed.

Task 483 then passed finite-gradient, train-loss, parameter-motion, soft-mass,
exact-capacity, and topology gates, but failed both hard NLL gates. Soft/hard
held-out NLL was `4.78887/5.61469`; frozen/random was `4.77779/4.85159`.
The zero-sharpening objective is closed as a useful soft mixture but invalid
discrete readout.

## P-S1-BALANCED-CAPACITY04: Capacity-Safe Route Sharpening

**Status:** completed / registered weight range rejected
**Claim:** `S1-BALANCED-CAPACITY-SHARP-C01`
**Design:** `differentiable_balanced_capacity.md`

Repeat task 483 with route conditional-entropy weights
`0/0.05/0.20/1.00`. Sinkhorn capacity, corpus, initialization, optimizer,
steps, temperature, seed, controls, and held-out split remain fixed. The same
weight is also applied to the matched unconstrained arm. All four runs are
reported; held-out data must not be used to select a weight. Registered gates
require simultaneous route sharpness, exact capacity, small hard-soft NLL gap,
hard NLL advantage over random, and held-out topology advantage.

Tasks 484--487 completed. No weight passed: balanced normalized entropy was
`0.8730/0.8659/0.8539/0.8367`, top-1 mass
`0.1581/0.1644/0.1745/0.1846`, and hard-soft NLL gap
`0.8258/0.8221/0.8635/0.8729`. Exact balanced occupancy remained `4..4`.
The matched unconstrained arm collapsed as far as `0..189` tokens per leaf,
showing that entropy pressure is not itself an exclusion mechanism. Status:
completed / registered weight range rejected.

## P-S1-BALANCED-CAPACITY05: Gradient-Calibrated Sharpening

**Status:** completed / calibrated constant weights rejected
**Claim:** `S1-BALANCED-CAPACITY-CALSHARP-C01`
**Design:** `differentiable_balanced_capacity.md`

Task 488 measured held-in step-0 context/entropy gradient norms
`0.00305738/0.01181207`, hence equal-gradient weight `0.258835`. Run the
unchanged 100K/256/512/depth-6/200-step contract at entropy weights
`4/16/64`, approximately `15.5/61.8/247.3` equal-gradient units. All runs
complete regardless of non-monotonic quality. Held-out data is reported but
cannot select a weight or alter gates.

Tasks 489--491 completed. Normalized entropy remained
`0.8285/0.8259/0.8253`, top-1 mass `0.1869/0.1863/0.1856`, and hard-soft NLL
gap `0.9266/0.9344/0.8881`. Exact capacity held, but no registered quality or
sharpness conjunction passed. The constant-weight axis is closed.

## P-S1-BALANCED-CAPACITY06: Hard Protocol in the Forward Path

**Status:** completed / mechanism supported
**Claim:** `S1-BALANCED-CAPACITY-HARD-C01`
**Design:** `differentiable_balanced_capacity.md`

Compare soft Sinkhorn forward prediction with exact equal-capacity one-hot
forward prediction plus a straight-through Sinkhorn gradient. Both arms use a
deterministic `0.5 * semantic leaf + 0.5 * global background` initializer,
WMT 100K, 256 targets, 512 contexts, depth 6, 200 Adam steps, learning rate
`0.01`, temperature `0.20`, 30 Sinkhorn iterations, and zero route-entropy
weight. All gates and the required `0.10` hard-NLL advantage over the matched
soft-forward reference are registered in the design document.

Tasks 492--493 passed every gate. Soft-reference versus straight-through-hard
final hard NLL was `5.51873/4.77457`; the hard arm beat frozen/random
`4.77779/4.85159`, reduced train NLL by `0.05563`, retained exact `4..4`
capacity, and kept held-out neighbor LCP `2.30339` above both controls.
Evidence: `evidence/s1_balanced_capacity_hard_protocol/`.

## P-S1-BALANCED-CAPACITY07: Hard-Protocol Scale Ladder

**Status:** completed / scale supported through 1024 targets
**Claim:** `S1-BALANCED-CAPACITY-HARD-SCALE-C01`
**Design:** `differentiable_balanced_capacity.md`

Run the supported straight-through-hard protocol at `(200K lines, 512 targets,
1024 contexts, depth 7)` and `(500K, 1024, 2048, depth 8)`. Keep four tokens
per leaf, 200 steps, deterministic blend `0.50`, learning rate `0.01`,
temperature `0.20`, 30 Sinkhorn iterations, zero entropy weight, and seed
`19411` restricted to controls. Both runs complete unless runtime/evidence
integrity fails. No larger point is authorized by this registration.

Tasks 494--495 passed all gates. At 512 targets, train decrease/hard NLL/frozen
NLL/random NLL/neighbor LCP were
`0.07070/5.25649/5.26116/5.32978/2.48307`. At 1024 targets they were
`0.07902/5.70199/5.70540/5.77995/2.82096`. Both retained exact `4..4`
capacity, finite gradients, and topology above controls. Evidence:
`evidence/s1_balanced_capacity_hard_protocol_scale/`.

## P-S1-ROOT-UNFOLD-EMBED08: Unit Root to Derived Leaf Embedding

**Status:** completed / supported through 256 targets
**Claim:** `S1-ROOT-UNFOLD-EMBED-C01`
**Design:** `root_unfold_token_embedding.md`

Replace the directly optimized token-to-leaf assignment with a recursive
TreeHeap unfold. Every token begins with root mass `1`; shared internal-node
gates observe fixed real-corpus context statistics and split that mass through
widths `1 -> 2 -> 4 -> 8`. The final leaf probability vector is the derived
embedding. No trainable token lookup or direct token-leaf parameter is
allowed. Compare local argmax with exact-capacity hard selection under the
same initialization and context objective. The smoke uses WMT 50K, 128
targets, 256 contexts, depth 3, 160 steps, and seed `19501` only for controls.
All gates and the single authorized scale successor are defined in the design
document.

Tasks 497--498 passed all registered gates. At 128 targets / 8 leaves,
capacity-selected held-out NLL moved `4.38605 -> 4.36042`, versus global
`4.46868` and shuffled-input `4.59844`; neighbor LCP was `1.70833` versus
balanced-random `0.84115`. At 256 targets / 16 leaves, the corresponding
values were `4.89755 -> 4.87234`, global `5.02004`, shuffled `5.29377`, and
LCP `2.06120` versus `0.94010`. Exact occupancy was `16..16` at both points.
The local-argmax diagnostic independently used every leaf with occupancy
`10..24` and `12..21`, showing that recursive unfold created the branching
before capacity regularization. Evidence:
`evidence/s1_root_unfold_token_embedding/`.

## P-S1-ROOT-UNFOLD-DOWNSTREAM09: Earlier Embedding Dependencies

**Status:** completed / mixed
**Claim:** `S1-ROOT-UNFOLD-DOWNSTREAM-C01`
**Design:** `root_unfold_embedding_dependency_recheck.md`

Recheck two earlier probes that directly consumed random token coordinates.
The compact-route pair keeps its original WMT 20K, vocab 1024, dimension 64,
seed 42, and five-epoch route contract while changing only fixed-random versus
root-unfold token vectors. The fixed-point pair keeps one immutable 20K pair
cache, vocab 1024, dimension 32, depth 6, two falls, 300 steps, and seed 19301;
both TreeHeap and embedding-only arms receive the same initialization within
each comparison.

Tasks 501--504 completed. Compact root-unfold substitution reduced OOD route
exact from `0.98260` to `0.48199`, rejecting direct additive composition. In
the fixed-point probe, TreeHeap pair accuracy rose from random-init `0.62410`
to root-init `0.64350`, versus root embedding-only `0.62320`. However the
downstream route collapsed from `35/64` used leaves and LCP margin `0.14980`
to `1/64` and `0`, even though the input root coordinate used `31/32` leaves
with entropy `0.93336`. Pair information is supported; old composition and
hierarchical route repair are not. Evidence:
`evidence/s1_root_unfold_embedding_dependency_recheck/`.

### P-S1-ROOT-UNFOLD-BAYES01: Bayesian sequence-state composition

**Claim:** `S1-ROOT-UNFOLD-BAYES-C01`

**Design:** `root_unfold_bayesian_sequence_filter.md`

Compare additive accumulation, order-invariant Bayes products, and a
transitioned Bayesian filter on fixed real-WMT root-unfold token coordinates.
The first registered point is a 20K-line, 64-token, 8-leaf smoke with seed
`19601`. No scale successor is authorized until the smoke evidence is read.

**Result:** io tasks `506--507` completed. Static Bayes was order invariant
(`JS=1.16e-17`) as predicted. The transitioned filter also remained nearly
order invariant (`JS=2.63e-7`) and its NLL `3.448724` did not beat unigram,
additive, or static Bayes. The transition Dobrushin coefficient was only
`0.007850`, versus `0.430068` for token route probabilities, locating the loss
of order in the soft outer-product transition. Claim rejected for this
estimator; no scale run.

### P-S1-HPE-H01: Hierarchical Phrase Embedding

**Claim:** `S1-HPE-C01`

**Design:** `hierarchical_phrase_embedding_h01.md`

Test shared left/right TreeHeap phrase composition under whole-sentence prefix
pressure. A 12-root/4-modifier smoke precedes a registered 24-root/8-modifier,
five-seed formal run. Exact root-modifier pairs are held out deterministically;
additive, commutative Bayes, GRU, and shuffled-coordinate controls share the
same split and optimization budget.

**Pre-execution correction:** superseded without a GPU run. The intended
mechanism is progressive BPE installation through one inherited TreeHeap, not
a separate phrase composer after a fixed embedding.

### P-S1-BPE-FALL-B01: Progressive BPE TreeHeap fall

**Claim:** `S1-BPE-FALL-C01`

**Design:** `progressive_bpe_treeheap_fall_b01.md`

Train one shared unfold background in curriculum order: base units,
reduplication, compounds, short phrases, and long phrases. Compare replay,
new-stage-only, and all-at-once training while measuring old-route drift,
child affinity, path branching, reconstruction NLL, conservation, and decoded
examples. Smoke precedes a 24-root/8-modifier, five-seed formal run.

**Result:** tasks `508--513` completed. At 632 units, five-seed mean final NLL
was replay/new-only/all-at-once `3.139444/3.369956/3.137172`. Replay reduced
accumulated old-route drift in `5/5` seeds; merged-to-child JS and LCP beat
random controls in `5/5` seeds. The strict claim remains mixed because final
leaf use was only `20/22/25/23/21` of 32, below the 75% gate in four seeds.
Evidence: `evidence/s1_progressive_bpe_treeheap_fall_b01/`.

### P-S1-NIO-BPE-FALL-B02: Full NIO progressive BPE fall

**Claim:** `S1-NIO-BPE-FALL-C01`

**Design:** `nio_progressive_bpe_treeheap_fall_b02.md`

Transfer B01 from controlled labels to released NIO context statistics. Scan
the non-overlapping NioText, NioClean-ZHEN, and broad NioQA releases in full,
install atomic/repeated/short/long BPE pieces through one inherited TreeHeap,
and compare progressive replay, new-only, and all-at-once training. A 20K-row
per-source smoke validates the data and segmentation pipeline before the full
15,045,122-row run.

**Smoke:** io task `514` passed all mechanical gates. Test NLL replay/new-only/
all-at-once was `4.557741/5.517087/4.609256`; all 16 leaves were used and
replay reduced old-route drift. Parent affinity failed both JS and LCP
controls, so this remains an open full-corpus question rather than a positive
claim. Full execution was authorized by the registered contract.

**Full result:** io task `515` scanned all 15,045,122 records twice and passed
every mechanical gate. At 2,758 active units and 64 leaves, held-out NLL was
replay/new-only/all-at-once `5.143084/6.232678/5.175296`; replay drift was
`0.420100` versus new-only `1.493376`, and replay used 61/64 leaves. The
overall claim remains mixed/unsupported because largest-leaf share was
`10.33%` (gate `<=10%`) and child JS was worse than random
(`0.4760/0.4087`), although child LCP beat random (`2.0306/1.4507`). Evidence:
`evidence/s1_nio_progressive_bpe_treeheap_fall_b02/formal_full_seed19901/`.

### P-S1-SELF-VIEW-A01: Self-supervised independent corpus views

**Claim:** `S1-SELF-VIEW-C01`

**Design:** `self_supervised_treeheap_views_a01.md`

Split NIO records deterministically into A/B/C views without lexical labels.
Compare own-view reconstruction, A-to-B/B-to-A cross prediction, and cross
prediction plus Tree-Wasserstein stability. C remains sealed from gradients;
the corrected implementation also prevents C from selecting optimizer rows.

**Smoke result:** io task `518`, 20K records per source, seed `20001`. All 950
selected units were active in all views and every mechanical gate passed.
Sealed-C NLL own/cross/stable was `4.612935/4.612799/4.599779`; A-B TreeW
cross/stable was `0.036422/0.010580`; stable unshuffled/shuffled NLL was
`4.604628/6.187698`; all 16 leaves were used with largest share `13.79%`.
All registered smoke gates passed. Mean route distance to sealed C did not
improve (`0.038880` stable versus `0.035434` cross), so this supports a
single-seed unlabeled optimization mechanism, not view-invariant semantic
geometry. Evidence: `evidence/s1_self_supervised_treeheap_views_a01/`.

### P-S1-HASH-ECHO-APP-A01: Same-language hash echo

**Claim:** `S1-HASH-ECHO-APP-C01`

**Design:** `same_language_hash_echo_a01.md`

Freeze the supported self-supervised TreeHeap background, train a shared
linear READ from A/B routes to token identity, and test exact same-language
echo on sealed C routes. Compare with nearest A/B route centroids, shuffled C,
and the information ceiling of a hard leaf ID.

**Smoke result:** io task `520`, seed `20001`, 950 units. Mechanical gates
passed, but the full claim failed. Linear READ C top-1/top-5/top-10 was
`0.3021/0.6368/0.7747`; centroid codebook was
`0.5905/0.8484/0.9158`; shuffled top-1 was `0.0021`; hard-leaf identity
ceiling was `0.01684`. The full probability route carries substantial token
identity, but one linear decoder does not invert it reliably. Evidence:
`evidence/s1_same_language_hash_echo_a01/`.

### P-S1-SEM-NEIGHBOR-A01: Unlabeled semantic-neighborhood READ

**Claim:** `S1-SEM-NEIGHBOR-C01`

**Design:** `semantic_neighborhood_read_a01.md`

Freeze lexical supervision and exact echo. Build candidate coordinates from
A/B only, forbid the query token itself, and evaluate retrieved alternatives
by substitution NLL on sealed view C. Compare TreeHeap-16 with raw context,
PCA-16, fixed random projection-16, frequency-neighbor, and global-frequency
controls.

**Smoke result:** io task `522`, seed `20001`, 20K records per source and 950
A/B/C-active units. All mechanical gates passed. TreeHeap top-1/best-10 NLL
was `4.715166/4.599917`, versus raw `4.559613/4.550393`, PCA-16
`4.647513/4.571578`, random-16 `4.649524/4.568349`, frequency-neighbor
`6.596421/4.993672`, and global-frequency `6.124697/5.286404`. TreeHeap A/B
top-10 neighbor Jaccard was `0.728951`, hub share `0.0042`, and unique share
`0.6895`. Functional neighborhoods are measurable, but the TreeHeap-specific
claim is unsupported because TreeHeap lost to random-16 and exceeded the raw
context allowance. Evidence: `evidence/s1_semantic_neighborhood_read_a01/`.

### P-S1-SEM-NEIGHBOR-SCALE-A02: Semantic-neighborhood data scale

**Design:** `semantic_neighborhood_scale_a02.md`

Hold the 16-leaf model, target budget, optimization budget, seed, A/B/C split,
and sealed-C evaluation fixed while increasing each NIO source from 20K to
100K and 500K records.

**Result:** io tasks `523--524` completed. TreeHeap-minus-random top-1 NLL
narrowed `+0.065642 -> +0.059217 -> +0.052193`, and A/B top-10 neighbor
Jaccard improved `0.728951 -> 0.829706 -> 0.854533`. TreeHeap-minus-raw did
not close: `+0.155553 -> +0.168199 -> +0.160817`; TreeHeap top-1 NLL was
`4.715166/4.703524/4.711487`. More data stabilizes the route but is not a
sufficient repair for its compressed prediction quality. Target identity was
not strictly frozen because the fixed selection rule yielded 950/935/945
parent-closed units; this is a scale trend, not a per-token paired estimate.
Evidence: `evidence/s1_semantic_neighborhood_scale_a02/`.

### P-S1-SEM-CONTEXT-RANK-A03: Context-field rank audit

**Design:** `semantic_context_rank_a03.md`

Before another capacity training sweep, reconstruct the fixed 500K A/B/C
context field and calculate the exact linear spectra of probability and
square-root probability coordinates. No TreeHeap parameters are trained.

**Result:** io task `526`, 945 fixed active units. Numerical affine rank was
`944` in both spaces. Probability/sqrt effective rank was `73.622/25.840`.
Moving from 15 to 16 dimensions increased explained energy only
`0.792/0.340` percentage points. At 16/32/64/128/256 dimensions, probability
explained energy was `55.42/64.68/74.92/86.53/96.23%`; square-root explained
energy was `75.31/79.46/84.44/90.00/95.68%`. A/B principal directions
reproduced sealed-C curves closely. Removing normalization alone is not a
sufficient capacity repair; 32/64/128 are distinct theoretically justified
operating points. Evidence: `evidence/s1_semantic_context_rank_a03/`.
# P-S1-RECURSIVE-NONLINEAR-READ-A04

Compare a linear 16-coordinate READ, a parameter-matched flat MLP and an
ordered recursive sum/difference/product READ on the same frozen TreeHeap
route. Decoder fitting uses A/B only and excludes a deterministic 20% of token
rows; sealed C and unseen rows are evaluation-only. See
`recursive_nonlinear_read_a04.md`. Task `528` completed operationally; both
claim gates were unsupported because nonlinear gains remained on training rows
and reversed on unseen-token C evaluation.

## P-S1-RECURSIVE-NONLINEAR-READ-A04-R1

Material-audited 500K/source successor with saved context matrices, background
checkpoint/reload, frozen-route receipt, common step-0 output, matched arm
parameter counts, fixed learning curves, recursive ablations and reload audit.
Task `530` completed all mechanical gates. Nonlinear and recursive final
unseen-C claims were unsupported; product and route-order ablations confirmed
that the recursive computation was active but specialized to training rows.
See `recursive_nonlinear_read_a04_r1.md`.
## P-S1-RESOLUTION-CAPACITY-A05 (completed)

Run the locked 945-token, 500K-per-source pipeline at `16/32/64/128` leaves.
Each background receives 240 updates and each frozen direct READ receives
1,000 updates; quality cannot stop an arm. Record stored bytes, affine and
effective rank, deterministic reconstruction of every internal level from
leaves, fixed-step train A/B and sealed unseen-C curves, conservation,
checkpoint reload and frozen-background hashes. This distinguishes actual
state capacity from merely materializing redundant recursive computations.
Design: `treeheap_resolution_capacity_a05.md`; script:
`../src/s1_treeheap_resolution_capacity_a05.py`. Task `534` completed all
mechanical gates. Final unseen-C NLL decreased
`4.872615 -> 4.868270 -> 4.838967 -> 4.832660`; exact route ranks increased
`15 -> 31 -> 63 -> 127`, while deterministic level reconstruction stayed
below `2.4e-7`. Both resolution claims and the level-redundancy audit passed.
Evidence: `../evidence/s1_treeheap_resolution_capacity_a05/formal_500k_seed20001/`.

## P-S1-EMBED-ENCDEC-CONTRACT-A06 (architecture boundary)

Record token installation, ordered sequence encoding, and task decoding as
three separate jobs with separate parameters and losses. Rename the historical
TreeHeap `decoder_logits` by role as the background reconstruction head. A05
is evidence about installer-coordinate capacity only. The next experimental
gate must compare frozen TreeHeap-installed coordinates against matched random
and conventional learned embeddings under one fixed sequence encoder/decoder;
it is not yet preregistered for execution. Design:
`embedding_encoder_decoder_contract_a06.md`.

## P-S1-SPECTRAL-CONTEXT-EMBED-A07 (completed)

Build a normalized graph from the locked A05 A/B token-context field and use
low-frequency graph Fourier coefficients as deterministic token embeddings.
At dimensions `16/32/64`, compare fixed-budget direct READ against PCA and
seeded random orthonormal projections using the same split, standardization,
step-0 marginal and sealed-C evaluation. Token-ID FFT is explicitly excluded.
Design: `spectral_context_embedding_a07.md`; script:
`../src/s1_spectral_context_embedding_a07.py`. Tasks `535--536` completed.
GFT-low strongly beat random projection at every dimension, but failed the PCA
gate at the fixed final step. Evidence:
`../evidence/s1_spectral_context_embedding_a07/formal_d16_32_64_seed20001/`.

## P-S1-FREQUENCY-SEEDED-FALL-A08 (completed exploratory sweep)

Test an online embedding field in which tokens are installed by descending
frequency, high-frequency context counts seed root history, later tokens choose
children from posterior similarity to existing node distributions, and only
reached sufficient statistics are updated. First compare descending, fixed
random and ascending insertion on a known Zipf-mixture toy; then lock numeric
gates and test A-build/B-stability/C-sealed evaluation on the 945-token corpus.
Design: `frequency_seeded_falling_embedding_a08.md`.

Io tasks `537--539` completed. The 500K/source night build ran 60 arms over
945 active tokens in `2018.35` seconds with finite outputs throughout.
Descending-frequency order reduced early-seed route drift in every one of 12
matched leaves/candidate comparisons, but its mean paired sealed-C NLL was
`+0.2346` worse than random and its mean utilization was `0.0564` lower. Best
single-arm NLL was `5.042139` for `l16_hard-u8_random_s21001`. Result:
frequency-first is a useful stability control, but is not supported as the
default predictive installer. This was a surface scan, not a confirmatory
winner selection; selected successors require a fresh sealed split. Evidence:
`../evidence/s1_frequency_seeded_falling_embedding_a08/`.

## P-S1-DEPTH-SCHEDULED-FALL-A09 (designed)

Hold hard reached-node updates fixed while making JS temperature and capacity
pressure continuous functions of TreeHeap depth. Compare uniform, two
coarse-spread/fine-specialize schedules and a reversed-depth negative control.
Measure sealed-C NLL, route stability, utilization and per-depth mass
imbalance. The immediate question is whether A08's history stability can be
retained without allowing high-frequency seeds to freeze a poor topology.
Design: `depth_scheduled_falling_embedding_a09.md`.

Tasks `540--541` completed. The 500K/source formal surface ran 48 finite arms.
The reversed-depth control replicated as the best aggregate installer:
NLL/utilization `5.161707/0.746094` versus uniform
`5.266609/0.609375`, at the cost of seed drift `0.065390` versus `0.035811`.
The best individual arm was `l32_reverse-c16f2_random_s21003`, NLL
`4.992763`. At 64 leaves under descending order, utilization still fell to
`0.328125`; deeper balance pressure cannot populate a subtree lost at a coarse
split. This is embedding-installer evidence only, not FOLD/READ evidence.
Evidence: `../evidence/s1_depth_scheduled_falling_embedding_a09/`.

## P-S1-DEPTH-FEATURE-AUDIT-A10 (completed)

Reconstruct the selected A09 arm
`l32_reverse-c16f2_random_s21003` under the frozen data, order and seed
contract. Export each internal node's child masses, prototype JS, signed
context differences, log-odds dimensions, representative tokens and hashes.
Tasks `542--543` passed the smoke and exactly reproduced the formal A09
metrics. The tree has numerical discriminants, but its strongest hierarchy is
currently language/script and surface-form driven rather than demonstrated
semantic taxonomy. Evidence:
`../evidence/s1_depth_feature_audit_a10/formal_500k_best_arm/`; design and
interpretation: `depth_feature_audit_a10.md`.
## P-S1-TRAINABLE-ROUTER-A17: Trainable-router usability gate

Start from the sealed A14 1M/D5 probability-residual checkpoint, replace hard
routing during optimization with a differentiable soft binary router, and run
a fixed 200-step budget. Freeze the final step, export an ordinary TreeHeap
checkpoint, and compare it with its exact A14 initializer under the zero-train
A16 Bayesian READ. Acceptance is a preregistered usability gate: finite and
nonzero gradients, changed but noncollapsed hard routes, exact reload, causal
path information, and no material regression from the original D5 leaf. This
does not search for or claim an optimal F. Design:
`trainable_router_usability_gate_a17.md`.

Tasks `606--607` recorded one export-interface failure and its exact-contract
repair. Mechanical trainability passed, but the A16 handoff gate failed: D5
NLL/top-1 changed from `4.711246/0.1464` to `4.781607/0.1289`. Direct
probability reconstruction is therefore not accepted as the router's
application training objective. The next registered bridge must send READ loss
through the differentiable field into the router.
## P-S1-READ-COUPLED-ROUTER-A18: Serial READ-gradient gate

Following A17's surrogate-objective failure, backpropagate Bayesian masked-token
READ NLL through the soft probability field into the TreeHeap router. Use a
fixed 200-step budget and an untouched 10,000-example WMT gate region. Compare
the final hard checkpoint with the exact A14 initializer under A16. This is the
first router/READ serial-gradient gate and contains no trainable Decoder or
extremum search. Design: `read_coupled_router_gate_a18.md`.

Task `608` passed every mechanical subgate and reduced training-region READ NLL
by `0.233944`, but failed unseen hard handoff: D5 NLL/top-1 regressed from
`4.775107/0.1398` to `4.899335/0.1213`. No further optimizer or Decoder work is
authorized until a no-training soft/hard audit distinguishes generalization
failure from discretization failure.

Task `609` completed that no-training audit. A18 soft unseen NLL was `4.758578`
versus A14 soft `4.955857` and A14 hard `4.775107`, while hardening the A18
router worsened it to `4.899335`. The serial READ gradient generalizes in the
continuous field; abrupt single-path thresholding is the localized failure.
The next stage is a soft-router usability gate, with hard/sparse routing moved
to a later optimization contract.
