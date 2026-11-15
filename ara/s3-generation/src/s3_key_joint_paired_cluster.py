"""Record-cluster paired bootstrap for the medium-gate test split.

Cen-01 asked for this reanalysis in
bridge/handoffs/2026-11-15-cen01-flash01-key-joint.md item 1: the original
paired interval in s3_key_joint_medium_gate.py resamples individual tokens,
but the two tokens of one record are not independent, so the interval must be
recomputed by resampling the 512 source records instead.

Reads stored evidence only. No GPU, no model, no training, and no original
file is modified. Output goes to a new evidence directory.

Writer: Flash-01, 2026-11-15
"""
import argparse
import json
import random
from pathlib import Path

RESAMPLES = 2000
SEED = 20261115
TOKENS_PER_RECORD = 2


def differences(a, b):
    return [1.0 if x and not y else -1.0 if y and not x else 0.0
            for x, y in zip(a, b)]


def bootstrap(diffs, units, group_size, resamples, seed):
    """Resample `units` independent units, each carrying `group_size` tokens."""
    rng = random.Random(seed)
    total_tokens = units * group_size
    point = sum(diffs) / total_tokens
    means = []
    for _ in range(resamples):
        acc = 0.0
        for _ in range(units):
            unit = rng.randrange(units)
            for k in range(group_size):
                acc += diffs[unit * group_size + k]
        means.append(acc / total_tokens)
    means.sort()
    return {
        "point_estimate": point,
        "ci95": [means[int(0.025 * (resamples - 1))],
                 means[int(0.975 * (resamples - 1))]],
        "units": units,
        "group_size": group_size,
        "tokens": total_tokens,
        "resamples": resamples,
        "seed": seed,
        "excludes_zero": means[int(0.025 * (resamples - 1))] > 0
                         or means[int(0.975 * (resamples - 1))] < 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    arms = summary["arms"]
    reference = arms["identity"]["splits"]["test"]["correct"]
    if len(reference) != 1024:
        raise ValueError(f"expected 1024 test tokens, got {len(reference)}")

    result = {
        "kind": "paired_reanalysis_of_stored_medium_gate_evidence",
        "source_summary": str(args.summary),
        "source_status": summary["status"],
        "reference_arm": "identity",
        "split": "test",
        "method": "cluster bootstrap over source records; tokens 2i and 2i+1 "
                  "belong to record i because evaluate() flattens [512, 2]",
        "document_level_clustering": "unverified: select_pairs has no document "
                                     "id, so records from one source document "
                                     "cannot be grouped",
        "token_level": {},
        "record_cluster_level": {},
        "capacity_matched_pair": {},
        "notes": [
            "original token-level intervals in summary.json are kept unchanged",
            "single seed, one token per side, ceiling-level accuracy",
            "non-uniform attention is not evidence that selection is useful",
        ],
    }

    for arm in arms:
        if arm == "identity":
            continue
        other = arms[arm]["splits"]["test"]["correct"]
        if len(other) != len(reference):
            raise ValueError(f"{arm} correct length mismatch")
        diffs = differences(other, reference)
        result["token_level"][arm] = bootstrap(
            diffs, len(diffs), 1, RESAMPLES, SEED)
        result["record_cluster_level"][arm] = bootstrap(
            diffs, len(diffs) // TOKENS_PER_RECORD, TOKENS_PER_RECORD,
            RESAMPLES, SEED)

    left = arms["uniform_keys"]["splits"]["test"]["correct"]
    right = arms["qk_quadratic"]["splits"]["test"]["correct"]
    pair_diffs = differences(left, right)
    result["capacity_matched_pair"] = {
        "arms": ["uniform_keys", "qk_quadratic"],
        "trainable_parameters": [arms["uniform_keys"]["trainable_parameters"],
                                 arms["qk_quadratic"]["trainable_parameters"]],
        "same_key_init_and_reader": True,
        "differs_only_in_weighting": "equal weights vs input-dependent score",
        "token_level": bootstrap(pair_diffs, len(pair_diffs), 1,
                                 RESAMPLES, SEED),
        "record_cluster_level": bootstrap(
            pair_diffs, len(pair_diffs) // TOKENS_PER_RECORD,
            TOKENS_PER_RECORD, RESAMPLES, SEED),
    }

    cross = differences(arms["qk_keys"]["splits"]["test"]["correct"], right)
    result["capacity_mismatched_pair"] = {
        "arms": ["qk_keys", "qk_quadratic"],
        "trainable_parameters": [arms["qk_keys"]["trainable_parameters"],
                                 arms["qk_quadratic"]["trainable_parameters"]],
        "warning": "parameter counts differ, so a difference cannot be "
                   "attributed to the score formula alone",
        "record_cluster_level": bootstrap(
            cross, len(cross) // TOKENS_PER_RECORD, TOKENS_PER_RECORD,
            RESAMPLES, SEED),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "paired_cluster.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "record_cluster_vs_identity": {
            arm: {"point": round(v["point_estimate"], 7),
                  "ci95": [round(x, 7) for x in v["ci95"]],
                  "excludes_zero": v["excludes_zero"]}
            for arm, v in result["record_cluster_level"].items()},
        "capacity_matched_pair": {
            level: {"point": round(v["point_estimate"], 7),
                    "ci95": [round(x, 7) for x in v["ci95"]],
                    "excludes_zero": v["excludes_zero"]}
            for level, v in result["capacity_matched_pair"].items()
            if isinstance(v, dict) and "point_estimate" in v},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
