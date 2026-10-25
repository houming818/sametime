# Local non-model archive of the completed A01 experiment

Task: io nio-taskd 696. Code/preregistration commit: 2ad5883.

Remote root:
`/home/nio/log/holds/SameTime/ara/s1-echo/evidence/s1_joint_falling_qk_shared_tree_a01/full_corpus_72h_seed20261020`

Task 696 is complete. This archive contains non-model evidence; model and
corpus payloads remain on io. Final per-event NPZ files are retained locally
but not staged in Git (each exceeds 100 MB); SHA256SUMS identifies them.
Task 695 failed on a missing plotting dependency before creating the run root.
Its separate taskd log is retained as infrastructure failure evidence.

Task 696 has passed real-corpus smoke and full-corpus preparation. Matched
10K-step controls completed, and the main model was reset for 72 wall-clock
hours at 2026-10-21 01:20:57 Asia/Shanghai. The initial checkpoint and 24 scheduled
three-hour checkpoints are retained on io as they are produced. At 24h there
are nine receipts: the initial checkpoint and eight timed checkpoints. Large corpus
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
unchanged normal operation. The initial formal checkpoint was remotely
SHA-256 checked against its receipt. The 3h checkpoint was saved at October 21
04:20:57 and independently SHA-256 checked: 18,897,717 bytes, exact reload.
At 3h, validation NLL/PPL/top1/top5 = 6.0241352 / 413.2841 / 0.1116943 /
0.2622070. Shallow READ NLL did not uniformly improve; no quality early stop.
The 6h checkpoint was saved at October 21 07:20:57 and remotely SHA-256
verified: 4a7d361efd6d7ebd40e390d7b002bd51a695a7fa893e809906f4de1e825dbf33.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 6h, validation NLL/PPL/top1/top5 = 6.0048639 / 405.3958 / 0.1119385 /
0.2637939. Depths 0-6 worsened relative to 3h, while depths 7-8 improved.
This remains context prediction, not sentence generation or all-scale success.
The 9h checkpoint was saved at October 21 10:20:57 and remotely SHA-256
verified: c95f58275bf2f560cb5285419b306113dfbef491b1611fcce628fe93a80b6cbe.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 9h, validation NLL/PPL/top1/top5 = 5.9962446 / 401.9166 / 0.1126709 /
0.2641602. Depths 0-4 worsened relative to 6h, while depths 5-8 improved.
The smaller recent NLL increments do not establish saturation or trigger a stop.
The 12h checkpoint was saved at October 21 13:20:57 and remotely SHA-256
verified: a1590167a285be6e306d1fd90eeb3abc28720e0f023c57c2f23f4b109b5706a5.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 12h, validation NLL/PPL/top1/top5 = 5.9894364 / 399.1896 / 0.1129150 /
0.2641602. Depths 0,7,8 improved relative to 9h; depths 1-6 worsened.
Root remains worse than the formal initial point. No quality early stop.
The 15h checkpoint was saved at October 21 16:20:57 and remotely SHA-256
verified: 3cc9e6c8f88a76fdc12996f5e678e1d5273392a978707f938083d3463cd3a118.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 15h, validation NLL/PPL/top1/top5 = 5.9826037 / 396.4713 / 0.1118164 /
0.2658691. Top1 fell while NLL and top5 improved relative to 12h.
Depths 1,2,6,7,8 improved; depths 0,3,4,5 worsened. No quality early stop.
The 18h checkpoint was saved at October 21 19:20:57 and remotely SHA-256
verified: 90f10b103955180f562601ae2738387e4c921b7849143fa907dce78d6aca4ce6.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 18h, validation NLL/PPL/top1/top5 = 5.9776008 / 394.4928 / 0.1120605 /
0.2651367. Top5 fell while NLL and top1 improved relative to 15h.
Depths 0-5 worsened; depths 6-8 improved. No quality early stop.
Interpretation correction: depth-0 READ is a shared unconditional background,
not an input-dependent sentence root. Its NLL cannot diagnose sentence loss.
The 21h checkpoint was saved at October 21 22:20:57 and remotely SHA-256
verified: 8ead86512404e86d932f1b70928c34070c4d5388f69611a1222e0dd50cc929ec.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 21h, validation NLL/PPL/top1/top5 = 5.9744933 / 393.2688 / 0.1118164 /
0.2652588. Top1 fell while NLL and top5 improved relative to 18h.
Depths 0-4 worsened; depths 5-8 improved. No quality early stop.
The later energy hypothesis has not changed the registered training contract.
The 24h checkpoint was saved at October 22 01:20:57 and remotely SHA-256
verified: c836a0b835ffe8512efecc0a4c488c6c3a64086799589fc160b39628a942d9a7.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 24h, validation NLL/PPL/top1/top5 = 5.9703368 / 391.6376 / 0.1115723 /
0.2655029. Top1 fell while NLL and top5 improved relative to 21h.
Depths 0-6 worsened; depths 7-8 improved. No quality early stop.
The 27h checkpoint was saved at October 22 04:20:57 and remotely SHA-256
verified: 5a61dd609099f6d0e4dc10f39c967c1ef3cafec2e9d2bb1ddb376169a1dc928e.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 27h, validation NLL/PPL/top1/top5 = 5.9664495 / 390.1181 / 0.1140137 /
0.2664795. NLL, top1 and top5 improved relative to 24h.
Depths 2-3 worsened; the other depths improved. No quality early stop.
The 30h checkpoint was saved at October 22 07:20:57 and remotely SHA-256
verified: 7f9fe5e0980b636bc030d333187ccfda219dfaa71403621d2d751426cf1375ad.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 30h, validation NLL/PPL/top1/top5 = 5.9654735 / 389.7375 / 0.1131592 /
0.2650146. NLL improved slightly while top1 and top5 fell relative to 27h.
Only depths 6 and 8 improved; other depths worsened. No quality early stop.
The 33h checkpoint was saved at October 22 10:20:57 and remotely SHA-256
verified: 45854eba9a62851e9be4c8b642a1b16f9bfb1616d72c1a5219c5f9157e482780.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 33h, validation NLL/PPL/top1/top5 = 5.9627116 / 388.6626 / 0.1130371 /
0.2664795. NLL and top5 improved while top1 fell slightly relative to 30h.
Only depth 8 improved; depths 0-7 worsened. No quality early stop.
The IDEA-005 recursive child-state proposal has not changed this run.
The 36h checkpoint was saved at October 22 13:20:57 and remotely SHA-256
verified: 24a6059b799761284f8b5719aec6f1b2524559e6ba9645accea08d37659b5a0a.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 36h, validation NLL/PPL/top1/top5 = 5.9630396 / 388.7901 / 0.1135254 /
0.2663574. NLL/PPL and top5 regressed slightly while top1 improved relative to 33h.
Depths 0,1,6 improved; other depths worsened. No quality early stop.
Half of the 72h training budget is complete, not the whole experiment.
The 39h checkpoint was saved at October 22 16:20:57 and remotely SHA-256
verified: 8892843ad5d0abbdb0c612fb5ad5ebef5bea0363aec33ea6020f7df7b5d321ac.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 39h, validation NLL/PPL/top1/top5 = 5.9629316 / 388.7481 / 0.1148682 /
0.2663574. NLL was nearly unchanged, top1 improved and top5 was unchanged from 36h.
NLL remains slightly above 33h. No monotonicity or saturation claim.
Depths 0,1,4,6,8 improved; other depths worsened. No quality early stop.
The 42h checkpoint was saved at October 22 19:20:57 and remotely SHA-256
verified: c29273f1352c645a5f5f68b0161453306ad1b4053568f315a7abc3126b438ce6.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 42h, validation NLL/PPL/top1/top5 = 5.9601721 / 387.6768 / 0.1140137 /
0.2683105. NLL and top5 improved while top1 fell relative to 39h.
Only depth 8 improved; depths 0-7 worsened. No quality early stop.
The 45h checkpoint was saved at October 22 22:20:57 and remotely SHA-256
verified: 79a468196d2b7a5197051391c256533e3e06a0d93919010cdced0d3c77d799f1.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 45h, validation NLL/PPL/top1/top5 = 5.9602249 / 387.6973 / 0.1125488 /
0.2673340. NLL was nearly unchanged; top1 and top5 fell relative to 42h.
All depth NLLs rose slightly. No quality early stop or saturation claim.
The 48h checkpoint was saved at October 23 01:20:57 and remotely SHA-256
verified: 47d3c790222ab4c266c6fb225c0de684535f988d6ce9c2ed118a86af10e50c74.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 48h, validation NLL/PPL/top1/top5 = 5.9607178 / 387.8885 / 0.1119385 /
0.2681885. NLL/PPL and top1 regressed slightly while top5 improved from 45h.
All depth NLLs rose. No quality early stop or saturation claim.
Two thirds of the registered training budget is complete.
The 51h checkpoint was saved at October 23 04:20:57 and remotely SHA-256
verified: b626d51ae13a1edbcdb48830e8c41863f059d35008ae0aa0871682da3000d2b2.
It is 18,897,717 bytes; prediction reload error is zero and optimizer restored.
At 51h, validation NLL/PPL/top1/top5 = 5.9585680 / 387.0555 / 0.1131592 /
0.2680664. NLL and top1 improved while top5 fell slightly relative to 48h.
Depths 7-8 improved; depths 0-6 worsened. No quality early stop.
There are eighteen receipts, for the initial checkpoint and seventeen timed checkpoints.
Final archive (2026-10-25): task 696 completed with exit 0 on October 24 01:33:29
Asia/Shanghai. Formal training reached 259200.049918 seconds, step 2828354,
11584937984 repeated events, cursor 34795094, and 221 completed B passes.
The initial plus all 24 scheduled checkpoints exist; all 25 remote hashes
match their receipts, with zero prediction reload difference and restored optimizers.
Final checkpoint SHA-256:
d20a72a3cdb82534eff50ec42054b67869adffcc60d3796f58ac8a0984adeb81.
All 118 final non-model manifest entries passed local SHA-256 checks.
81 JSON files and 11351 JSONL records parsed. Task 695 failure evidence remains.
No large checkpoints, corpus shards, bin, npy, or sqlite payloads were fetched.

Fixed 8192-event validation NLL at 72h: 5.955280127 (PPL 385.784964).
The 48h-to-72h NLL improvement was only 0.005437698, with nonmonotonic steps.
Full valid: 13058872 covered events, NLL 5.956606092, PPL 386.296841,
top1 0.115348401, top5 0.267447755.
Full test: 13069801 covered events, NLL 5.955501081, PPL 385.870215,
top1 0.115485232, top5 0.267470331.
Coverage remains approximately 74 percent; these are not all raw events.
Formal audit took 259950.910069 seconds including final evaluation.
The stage file remains formal_72h and periodic progress lags the final receipt
by 23 steps; use summary and the 72h receipt for authoritative endpoint progress.
The 72h result is context prediction, not translation or sentence generation.
Only the 10K controls are budget-matched; no 72h cross-arm superiority claim.
No new tasks were launched. The qk monitor is retired after this archive.

At 10K matched updates, QK/frozen-QK/JS/hash validation NLL was
6.1430605 / 6.2071200 / 6.3723969 / 6.3601933. The QK vs frozen-QK gain
was 0.0640595, with record-bootstrap 95% interval [0.0549928, 0.0729121].
Context top-1/top-5 did not improve over frozen QK. This is a single-seed
context-prediction comparison, not language-generation evidence.
