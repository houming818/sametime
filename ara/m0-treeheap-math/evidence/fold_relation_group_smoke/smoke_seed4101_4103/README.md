# FOLD relation group smoke evidence

- Date: 2026-10-16 Asia/Shanghai
- Taskd training task: `678`
- Evidence packaging task: `679`
- Device: RTX 3090 under the existing 270 W limit
- Seeds: `4101`, `4102`, `4103`
- Updates: 2,500 per arm
- Scope: exact S3 recursive relation mechanism smoke only

`summary.json` contains the complete configuration, group table, per-step
traces, per-seed evaluations, intervention results and model-state hashes.
`SHA256SUMS` was verified after retrieval.

The result does not establish natural-language quality or justify adding a
separate relation pass. The matched MLP slightly exceeded the explicit
bilinear arm on deep balanced recursion, while both failed rebracketing
transfer.
