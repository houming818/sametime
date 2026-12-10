# NIO Progressive BPE TreeHeap Fall B02 Evidence

## Smoke

Io task `514`, seed `19901`:

- 20,000 rows from each of NioText, NioClean-ZHEN, and NioQA;
- 100,000 text fields and about 15.82M full-BPE tokens;
- 512 requested targets, 950 after recursive parent closure;
- 16 leaves, 40 optimizer steps per curriculum stage;
- exact input counts, finite gradients, mass conservation, non-empty stage
  evidence, and stagewise held-in improvement all passed.

Test NLL replay/new-only/all-at-once:
`4.557741/5.517087/4.609256`.

The smoke supports execution of the full data contract. It does not support
the complete claim because parent affinity and the largest-leaf gate failed.
Large count tensors remain on `io`; the repository keeps receipts, selection,
progress, commands, and summaries.

## Full Run

Io task `515`, seed `19901`, completed in `17,668.90` seconds:

- exact input: 15,045,122 records and 27,117,268 text fields;
- pass-1 full-BPE tokens: 2,586,155,439;
- 2,048 requested targets, 2,758 after parent closure;
- 21,034,812,128 train and 105,997,746 held-out context pairs;
- 64 leaves and 120 optimizer steps per curriculum stage;
- all mechanical gates passed.

Final test NLL replay/new-only/all-at-once:
`5.143084/6.232678/5.175296`.

Replay used 61/64 leaves and had old-route drift `0.420100`, versus
`1.493376` for new-only. The full claim is not supported: largest-leaf share
was `10.33%` against the registered `10%` ceiling, and child/random JS was
`0.4760/0.4087`. Child/random path-prefix LCP did pass at
`2.0306/1.4507`. Large `context_counts.pt` and `stage_frequency.npz` caches
remain on `io`; their derived count hashes are recorded in `summary.json`.
