#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime
python3 ara/s3-generation/src/s3_treeheap_butterfly_bilingual_full.py \
  --mode full \
  --data /home/nio/datasets/nio_clean_zhen_s098_14m_v1/train.zh-en.tsv \
  --eval-data /home/nio/datasets/wmt_massive/train.massive.zh-en.tsv \
  --spm-model /home/nio/datasets/wmt_massive/sp_bpe_massive.model \
  --dreams ara/s3-generation/dreams_product_v1_core.tsv \
  --evidence-dir ara/s3-generation/evidence/s3_stone2_high_confidence_c02/formal_seed14201 \
  --init-checkpoint ara/s3-generation/evidence/s3_stone1_butterfly_product_v1/product_bi_seed9301/checkpoint_best.pt \
  --run-claim S3-STONE2-HIGH-CONFIDENCE-C02 \
  --identity-replay-ratio 0.2 \
  --wake-lines 100000,300000,1000000,2000000,3000000,5000000,7000000,7304358 \
  --seed 14201 \
  --lr 0.0002 \
  --epochs 4 \
  --max-lines 7304358 \
  --time-budget-hours 36 \
  --block-lines 50000 \
  --save-blocks 5 \
  --eval-pairs 2000 \
  --eval-scan 3000000 \
  --dream-max-output 128 \
  --full-initial-eval \
  --notify
