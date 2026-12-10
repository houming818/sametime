#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime
root="ara/s3-generation/evidence/s3_dense_capacity_envelope_a02/smoke_seed20261014"
mkdir -p "$root"

nvidia-smi --query-gpu=timestamp,name,power.limit,temperature.gpu,memory.used,memory.total --format=csv >"$root/gpu_before.csv"

for dim in 1024 1536 2048 2560 3072 3584 4096; do
  case_dir="$root/dim_${dim}"
  python3 ara/s3-generation/src/s3_dense_capacity_envelope_a02.py \
    --output "$case_dir" \
    --dim "$dim" \
    --hidden "$dim" \
    --batch-size 1 \
    --steps 2 \
    2>&1 | tee "$case_dir.console.log"

  status="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$case_dir/summary.json")"
  if [[ "$status" != "pass" ]]; then
    break
  fi
done

nvidia-smi --query-gpu=timestamp,name,power.limit,temperature.gpu,memory.used,memory.total --format=csv >"$root/gpu_after.csv"
sha256sum "$root"/dim_*/summary.json >"$root/SHA256SUMS"
