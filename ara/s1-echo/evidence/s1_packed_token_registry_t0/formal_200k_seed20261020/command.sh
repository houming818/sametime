#!/usr/bin/env bash
set -euo pipefail
out=/home/nio/log/holds/SameTime/ara/s1-echo/evidence/s1_packed_token_registry_t0/formal_200k_seed20261020
test ! -e "$out"
archive_logs() {
    if test -d "$out"; then
        cp packed_token_registry_t0.md "$out/preregistration.md"
        cp run_packed_token_registry_t0.sh "$out/command.sh"
        cp stdout.log stderr.log "$out/" 2>/dev/null || true
    fi
}
trap archive_logs EXIT
python3 -m unittest test_packed_token_registry_t0 -v
python3 -u s1_packed_token_registry_t0.py --out "$out" > >(tee stdout.log) 2> >(tee stderr.log >&2)
