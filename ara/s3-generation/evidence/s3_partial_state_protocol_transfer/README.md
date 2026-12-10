# S3-TREEHEAP-PARTIAL-STATE-PROTOCOL-C09

Decision: **partial-state transfer advantage not supported**

Gates: `{"P0": true, "P1": true, "P2": false, "P3": false, "P4": false}`

Stage-B fresh-Decoder NLL at step 4000:

```text
PB ordered partial state   4.5252
SP shuffled prefix         4.4119
PF post-FOLD leakage       3.4888
```

PB passed full-state compatibility and source-dependence checks, but it did
not retain its temporary step-1000 advantage. Wrong-sample and encoder-reset
damage were `+3.2770/+3.6597` NLL. Mirror damage was approximately zero, but
the mirror intervention is non-identifying for the permutation-equivariant
recursive READ used here; this is recorded as a failed registered gate, not as
proof that address information is absent.

Host: `io`; Torch `2.12.0+cu130`; one seed (`9501`); 100,000 training rows;
Stage A 5,000 updates per arm; Stage B 4,000 updates per arm.

See `summary.json`, `data_manifest.json`, per-arm traces, examples and
checkpoints. The interpretation is maintained in
`../../logic/partial_state_protocol_transfer.md` and its Chinese version.
