#!/usr/bin/env bash
set -euo pipefail
out=/home/nio/log/holds/SameTime/ara/s1-echo/evidence/s1_joint_falling_qk_shared_tree_a01/full_corpus_72h_seed20261020
test ! -e "$out"
python3 -m unittest test_joint_falling_qk -v
archive_logs() {
    if test -d "$out"; then
        cp joint_falling_qk_shared_tree_a01.zh.md "$out/preregistration.zh.md"
        cp run_joint_falling_qk_a01.sh "$out/command.sh"
        cp stdout.log stderr.log "$out/" 2>/dev/null || true
    fi
}
trap archive_logs EXIT
python3 -u s1_joint_falling_qk_run.py --out "$out" > >(tee stdout.log) 2> >(tee stderr.log >&2)
