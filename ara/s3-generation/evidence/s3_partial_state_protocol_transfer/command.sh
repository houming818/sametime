#!/usr/bin/env bash
set -euo pipefail

cd /home/nio/log/holds/SameTime
script=ara/s3-generation/src/s3_partial_state_protocol_transfer.py

python3 "$script" --action prepare
python3 "$script" --action smoke
for arm in PB SP PF; do
  python3 "$script" --action stage-a --arm "$arm"
done
for arm in PB SP PF; do
  python3 "$script" --action stage-b --arm "$arm"
done
python3 "$script" --action summarize --notify
