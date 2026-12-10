#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime

python3 ara/s1-echo/src/s1_depth_feature_audit_a10.py \
  --evidence-dir ara/s1-echo/evidence/s1_depth_feature_audit_a10/formal_500k_best_arm \
  --target-ids-json ara/s1-echo/evidence/s1_semantic_context_rank_a03/formal_500k_seed20001/target_ids.json \
  --max-rows-per-source 500000 \
  --leaves 32 \
  --seed 21003 \
  --seed-tokens 64 \
  --split-iters 4 \
  --alpha 0.05 \
  --top-k 8 \
  --metric-tolerance 1e-10
