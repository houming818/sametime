#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime
family="$1"
python3 ara/data-quality/src/nonparallel_quality_pilot.py \
  --family "$family" \
  --rows 2000 \
  --max-scan 100000 \
  --output "ara/data-quality/evidence/nonparallel_quality_ladders/${family}_smoke_seed15101"

