#!/usr/bin/env bash
set -euo pipefail
out=/home/nio/log/holds/SameTime/ara/s3-generation/evidence/s3_qk_falling_embedding_transfer/formal_25k_seed20261017
mkdir -p "$out"
cp qk_falling_embedding_transfer_a01.md "$out/preregistration.md"
python3 -u s3_qk_falling_embedding_transfer.py --steps 25000 --background-rows 200000 --contexts 512 --evidence-dir "$out" > >(tee "$out/stdout.log") 2> >(tee "$out/stderr.log" >&2)
