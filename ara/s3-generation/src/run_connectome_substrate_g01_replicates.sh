#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/home/nio/opt/pyarrow20${PYTHONPATH:+:$PYTHONPATH}"
graph_root=/home/nio/datasets/flyem-male-cns-v1.0/g01-top4095
evidence_root=ara/s3-generation/evidence/s3_connectome_substrate_comparison_g01

nvidia-smi \
  --query-gpu=name,power.limit,temperature.gpu,memory.total,memory.used \
  --format=csv,noheader

run_case() {
  local data_seed=$1
  local interface_seed=$2
  local name=$3
  python3 ara/s3-generation/src/s3_connectome_substrate_comparison_g01.py run \
    --graph-dir "$graph_root" \
    --out "$evidence_root/$name" \
    --samples 2048 \
    --presence-samples 2048 \
    --repeat-probe-samples 256 \
    --feature-dim 128 \
    --embedding-dim 64 \
    --head-epochs 80 \
    --device cuda \
    --seed "$data_seed" \
    --interface-seed "$interface_seed"
}

for data_seed in 13102 13103 13104; do
  run_case \
    "$data_seed" \
    13102 \
    "robust_data_seed_${data_seed}_interface_13102"
done

for interface_seed in 13103 13104 13105; do
  run_case \
    13101 \
    "$interface_seed" \
    "robust_data_seed_13101_interface_${interface_seed}"
done

nvidia-smi \
  --query-gpu=name,power.limit,temperature.gpu,memory.total,memory.used \
  --format=csv,noheader
