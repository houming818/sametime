#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime

OUT=ara/s1-echo/evidence/s1_trainable_router_gate_a17/smoke_seed20261004
BASE=ara/s1-echo/evidence/s1_probability_residual_corpus_scale_a14/formal
mkdir -p "$OUT"

python3 ara/s1-echo/src/s1_trainable_router_gate_a17.py \
  --checkpoint "$BASE/runs/train_1000000_depth_5/embedding_checkpoint.pt" \
  --counts "$BASE/counts/train_1000000/context_counts.pt" \
  --out "$OUT/train" \
  --steps 200 \
  --lr 0.02 \
  --temperature 0.08 \
  --balance-weight 0.01 \
  --seed 20261004 \
  --device cuda

python3 ara/s1-echo/src/s1_multiresolution_bayesian_read_a16.py \
  --candidate "A14-1M-D5=$BASE/runs/train_1000000_depth_5/embedding_checkpoint.pt::$BASE/counts/train_1000000/context_counts.pt" \
  --candidate "A17-trained-D5=$OUT/train/embedding_checkpoint.pt::$BASE/counts/train_1000000/context_counts.pt" \
  --data /home/nio/datasets/wmt_massive/train.massive.zh-en.tsv \
  --spm-model /home/nio/datasets/wmt_massive/sp_bpe_massive.model \
  --out "$OUT/read" \
  --start-valid-line 1100000 \
  --scan-valid-lines 30000 \
  --examples 10000 \
  --window 4 \
  --shuffle-seeds 20261001,20261002,20261003 \
  --batch 512 \
  --device cuda

sha256sum "$OUT/train/summary.json" "$OUT/read/summary.json" > "$OUT/SHA256SUMS"
