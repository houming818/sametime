#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime

python3 ara/s1-echo/src/s1_depth_scheduled_falling_embedding_a09.py \
  --evidence-dir ara/s1-echo/evidence/s1_depth_scheduled_falling_embedding_a09/formal_500k_depth_surface \
  --target-ids-json ara/s1-echo/evidence/s1_semantic_context_rank_a03/formal_500k_seed20001/target_ids.json \
  --max-rows-per-source 500000 \
  --leaves 16,32,64 \
  --seeds 21001,21002,21003 \
  --seed-tokens 64 \
  --split-iters 4 \
  --alpha 0.05
