# Local mirror of the running A01 experiment

Task: io nio-taskd 696. Code/preregistration commit: 2ad5883.

Remote root:
`/home/nio/log/holds/SameTime/ara/s1-echo/evidence/s1_joint_falling_qk_shared_tree_a01/full_corpus_72h_seed20261020`

The current files are a partial non-model mirror, not a completed experiment.
Task 695 failed on a missing plotting dependency before creating the run root.
Its separate taskd log is retained as infrastructure failure evidence.

Task 696 has passed real-corpus smoke and full-corpus preparation. It is now
running matched 10K-step controls with batch 4096, and will reset the main model for 72 wall-clock
hours. Initial and 24 three-hour checkpoint files remain on io. Large corpus
shards, sparse input arrays, and model checkpoints are excluded from this
local mirror. Data audits and receipts identify their hashes and locations.

Runtime extras were installed into the isolated code snapshot's `runtime/`
directory with no changes to host Torch/CUDA: matplotlib 3.10.9, scipy 1.15.3,
contourpy 1.3.2, cycler 0.12.1, fonttools 4.65.0, kiwisolver 1.5.1,
pillow 12.3.0, pyparsing 3.3.3, python-dateutil 2.9.0.post0, six 1.17.0,
packaging 26.3. This directory is supplied through PYTHONPATH.

No 72-hour or language-generation result is claimed by the smoke files.

Full preparation: 6,932,891 normalized unique English records; A/B/valid/test
2,771,794 / 2,774,001 / 693,217 / 693,879. Registered units: 649,545.
B target events covered: 52,263,090 of 70,625,266 (74.0006%). The other
events do not silently acquire input statistics from B or evaluation records.
Full source SHA-256 matches the preregistered release. All four staged Python
source hashes match local implementation commit 2ad5883.

Heartbeat automation `qk` checks every 30 minutes, remaining quiet during
unchanged normal operation. Formal 72-hour timing starts after the controls;
there is no claimed three-hour formal checkpoint at the time of this mirror.
