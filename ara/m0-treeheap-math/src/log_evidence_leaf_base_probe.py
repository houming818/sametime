#!/usr/bin/env python3
"""Probe a centered log-evidence induction base for TreeHeap leaves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CLAIM = "M0-BASE-C01"


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / np.sum(values, axis=-1, keepdims=True)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.sum(x, axis=-1, keepdims=True)


def center(x: np.ndarray) -> np.ndarray:
    return x - np.mean(x, axis=-1, keepdims=True)


def encode_probability(probability: np.ndarray, prior: np.ndarray) -> np.ndarray:
    if np.any(probability <= 0.0) or np.any(prior <= 0.0):
        raise ValueError("log-evidence coordinates require strictly positive probability")
    return center(np.log(probability) - np.log(prior))


def decode_evidence(evidence: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return softmax(np.log(prior) + evidence)


def max_abs(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=13201)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.25)
    parser.add_argument(
        "--evidence-dir",
        default="ara/m0-treeheap-math/evidence/log_evidence_leaf_base_probe",
    )
    args = parser.parse_args()

    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    k = args.candidates

    prior = rng.dirichlet(np.full(k, 2.0)).astype(np.float64)
    probabilities = rng.dirichlet(np.full(k, 0.7), size=(args.samples, 3)).astype(np.float64)
    p1, p2, p3 = probabilities[:, 0], probabilities[:, 1], probabilities[:, 2]
    h1 = encode_probability(p1, prior)
    h2 = encode_probability(p2, prior)
    h3 = encode_probability(p3, prior)

    decoded = decode_evidence(h1, prior)
    combined = h1 + h2
    expected_product = normalize(p1 * p2 / prior)
    decoded_product = decode_evidence(combined, prior)

    zero = np.zeros_like(h1)
    identity_error = max_abs((h1 + zero) - h1)
    inverse_error = max_abs(h1 + (-h1))
    associativity_error = max_abs(((h1 + h2) + h3) - (h1 + (h2 + h3)))

    permutation = rng.permutation(k)
    permuted_encoded = encode_probability(p1[:, permutation], prior[permutation])
    permutation_encode_error = max_abs(permuted_encoded - h1[:, permutation])
    permutation_decode_error = max_abs(
        decode_evidence(h1[:, permutation], prior[permutation]) - decoded[:, permutation]
    )

    zero_rejected = False
    try:
        invalid = p1[0].copy()
        invalid[0] = 0.0
        encode_probability(invalid, prior)
    except ValueError:
        zero_rejected = True

    # WRITE is a token-indexed evidence table and READ is the fixed analytical
    # decoder. No learned readout can hide a broken coordinate contract.
    table = rng.normal(0.0, 0.01, size=(k, k)).astype(np.float64)
    targets = np.arange(k)
    eye = np.eye(k, dtype=np.float64)
    trace = []
    initial_nll = None
    for step in range(args.steps + 1):
        evidence = center(table)
        prediction = decode_evidence(evidence, prior)
        nll = float(-np.mean(np.log(prediction[targets, targets])))
        accuracy = float(np.mean(np.argmax(prediction, axis=1) == targets))
        if initial_nll is None:
            initial_nll = nll
        if step % 100 == 0 or step == args.steps:
            trace.append({"step": step, "nll": nll, "top1_accuracy": accuracy})
        if step < args.steps:
            gradient = prediction - eye
            table -= args.learning_rate * center(gradient)

    learned_center_error = max_abs(np.sum(center(table), axis=-1))
    finite = bool(
        np.isfinite(prior).all()
        and np.isfinite(h1).all()
        and np.isfinite(decoded_product).all()
        and np.isfinite(table).all()
    )
    metrics = {
        "decode_max_abs_error": max_abs(decoded - p1),
        "closure_center_sum_max_abs": max_abs(np.sum(combined, axis=-1)),
        "identity_max_abs_error": identity_error,
        "inverse_max_abs_error": inverse_error,
        "associativity_max_abs_error": associativity_error,
        "probability_product_max_abs_error": max_abs(decoded_product - expected_product),
        "permutation_encode_max_abs_error": permutation_encode_error,
        "permutation_decode_max_abs_error": permutation_decode_error,
        "zero_probability_rejected": zero_rejected,
        "learned_initial_nll": initial_nll,
        "learned_final_nll": nll,
        "learned_final_top1_accuracy": accuracy,
        "learned_min_target_probability": float(np.min(prediction[targets, targets])),
        "learned_center_sum_max_abs": learned_center_error,
    }
    gates = {
        "E0_finite": finite,
        "E1_decode_exact": metrics["decode_max_abs_error"] <= 1e-10,
        "E2_additive_closure": metrics["closure_center_sum_max_abs"] <= 1e-10,
        "E3_identity": identity_error <= 1e-12,
        "E4_inverse": inverse_error <= 1e-12,
        "E5_associativity": associativity_error <= 1e-12,
        "E6_probability_product": metrics["probability_product_max_abs_error"] <= 1e-10,
        "E7_permutation_equivariance": max(permutation_encode_error, permutation_decode_error) <= 1e-10,
        "E8_zero_boundary_rejected": zero_rejected,
        "E9_leaf_table_learns_echo": accuracy == 1.0 and nll < 0.05,
    }
    summary = {
        "claim": CLAIM,
        "seed": args.seed,
        "config": {
            "candidates": k,
            "samples": args.samples,
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "dtype": "float64",
            "device": "cpu",
        },
        "definition": {
            "state": "center(log(p) - log(prior))",
            "compose": "eta_left + eta_right",
            "decode": "softmax(log(prior) + eta)",
            "probability_compose": "normalize(p_left * p_right / prior)",
        },
        "metrics": metrics,
        "gates": gates,
        "pilot_pass": all(gates.values()),
        "boundary": (
            "Synthetic induction-base evidence only; no language semantics, conditional-independence, "
            "current-embedding, recursive-FOLD, compression, or generation claim."
        ),
    }

    write_json(output / "summary.json", summary)
    with (output / "trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in trace:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    readme = f"""# Log-evidence leaf-base probe

- Claim: `{CLAIM}`
- Seed: `{args.seed}`
- Device: CPU, NumPy float64
- Candidates: `{k}`
- Random probability samples: `{args.samples}`
- Learned table steps: `{args.steps}`
- Pilot pass: `{summary['pilot_pass']}`

## Metrics

```json
{json.dumps(metrics, ensure_ascii=False, indent=2)}
```

## Boundary

This is a synthetic induction-base probe. It does not show that current
TreeHeap embeddings are log evidence, that words are atomic meanings, or that
recursive FOLD preserves this state space.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["pilot_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
