#!/usr/bin/env python3
"""Reconstruct one A09 arm and expose the discriminant at every tree node."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import torch

from s1_depth_scheduled_falling_embedding_a09 import DepthScheduledTree, SCHEDULES
from s1_frequency_seeded_falling_embedding_a08 import EPS, js, ordered_indices
from s1_nio_progressive_bpe_treeheap_fall_b02 import build_expansions, write_json
from s1_recursive_nonlinear_read_a04_r1 import sha256_file, tensor_hash
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views


EXPECTED = {
    "rows": 945,
    "target_ids_sha256": "f01e8fd8e9f531cff7496994bb399fe1610772b8106115fcb2253010c5702007",
    "sealed_c_nll": 4.992762973593261,
    "leaf_utilization": 0.90625,
}


def decode_piece(sp: spm.SentencePieceProcessor, token_id: int) -> str:
    piece = sp.id_to_piece(int(token_id))
    return piece.replace("\u2581", "_")


def route_node_probabilities(tree: DepthScheduledTree, probabilities: torch.Tensor) -> torch.Tensor:
    """Return probability of reaching every node for every token."""
    output = torch.zeros((len(probabilities), tree.nodes), dtype=torch.float64)
    output[:, 0] = 1.0
    for node in range(tree.first_leaf):
        reach = output[:, node]
        active = torch.where(reach > 0)[0]
        for row in active.tolist():
            branch = tree.branch_probability(probabilities[row], node)
            output[row, 2 * node + 1] += reach[row] * branch[0]
            output[row, 2 * node + 2] += reach[row] * branch[1]
    return output


def top_items(values: torch.Tensor, labels: list[str], count: int, largest: bool) -> list[dict]:
    count = min(count, len(values))
    indices = torch.topk(values, count, largest=largest).indices.tolist()
    return [{"label": labels[i], "index": i, "value": float(values[i])} for i in indices]


def representative_tokens(
    tree: DepthScheduledTree,
    probabilities: torch.Tensor,
    reach: torch.Tensor,
    labels: list[str],
    node: int,
    count: int,
) -> tuple[list[dict], list[dict]]:
    preference = torch.zeros(len(probabilities), dtype=torch.float64)
    for row in torch.where(reach[:, node] > 0)[0].tolist():
        branch = tree.branch_probability(probabilities[row], node)
        preference[row] = branch[0] - branch[1]
    signed = reach[:, node] * preference
    left = top_items(signed, labels, count, largest=True)
    right_raw = top_items(signed, labels, count, largest=False)
    right = [{**item, "value": -item["value"]} for item in right_raw]
    return left, right


def node_audit(
    tree: DepthScheduledTree,
    probabilities: torch.Tensor,
    reach: torch.Tensor,
    labels: list[str],
    top_k: int,
) -> list[dict]:
    output = []
    for node in range(tree.first_leaf):
        left, right = 2 * node + 1, 2 * node + 2
        ql, qr = tree.prototype(left), tree.prototype(right)
        delta = ql - qr
        log_odds = (ql + EPS).log() - (qr + EPS).log()
        reps_left, reps_right = representative_tokens(
            tree, probabilities, reach, labels, node, top_k
        )
        output.append({
            "node": node,
            "depth": int(math.floor(math.log2(node + 1))),
            "left": left,
            "right": right,
            "left_mass": float(tree.mass[left]),
            "right_mass": float(tree.mass[right]),
            "child_js": float(js(ql, qr)),
            "prototype_delta_l1": float(delta.abs().sum()),
            "top_left_context_delta": top_items(delta, labels, top_k, largest=True),
            "top_right_context_delta": [
                {**item, "value": -item["value"]}
                for item in top_items(delta, labels, top_k, largest=False)
            ],
            "top_abs_log_odds": top_items(log_odds.abs(), labels, top_k, largest=True),
            "representative_left_tokens": reps_left,
            "representative_right_tokens": reps_right,
            "left_prototype_sha256": tensor_hash(ql),
            "right_prototype_sha256": tensor_hash(qr),
        })
    return output


def markdown_report(result: dict) -> str:
    lines = [
        "# A10 Depth Feature Audit",
        "",
        f"- reconstruction valid: `{result['reconstruction']['valid']}`",
        f"- rows: `{result['rows']}`",
        f"- sealed-C NLL: `{result['metrics']['sealed_c_nll']:.12f}`",
        f"- leaf utilization: `{result['metrics']['leaf_utilization']:.6f}`",
        f"- tree SHA-256: `{result['tree_sha256']}`",
        "",
    ]
    for node in result["nodes"]:
        left_context = ", ".join(item["label"] for item in node["top_left_context_delta"][:5])
        right_context = ", ".join(item["label"] for item in node["top_right_context_delta"][:5])
        left_tokens = ", ".join(item["label"] for item in node["representative_left_tokens"][:5])
        right_tokens = ", ".join(item["label"] for item in node["representative_right_tokens"][:5])
        lines.extend([
            f"## Node {node['node']} (depth {node['depth']})",
            "",
            f"- child JS: `{node['child_js']:.8f}`",
            f"- mass: `{node['left_mass']:.3f}` / `{node['right_mass']:.3f}`",
            f"- left contexts: {left_context}",
            f"- right contexts: {right_context}",
            f"- left representative tokens: {left_tokens}",
            f"- right representative tokens: {right_tokens}",
            "",
        ])
    return "\n".join(lines)


def run(args) -> dict:
    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_ids = [int(x) for x in json.load(handle)["target_ids"]]
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, _ = build_expansions(sp)
    counts_raw, receipt = scan_views(
        SimpleNamespace(max_rows_per_source=args.max_rows_per_source, window=args.window),
        sp,
        stages,
        expansions,
        target_ids,
    )
    probabilities, masses = [], []
    for value in counts_raw:
        _, probability, mass = distributions(value, args.alpha, "cpu")
        probabilities.append(probability.double())
        masses.append(mass.double())
    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    rows = torch.where(active)[0]
    active_target_ids = [target_ids[int(i)] for i in rows]
    labels = [decode_piece(sp, token_id) for token_id in active_target_ids]
    p_a, p_b, p_c = [value[rows][:, rows] for value in probabilities]
    for value in (p_a, p_b, p_c):
        value /= value.sum(1, keepdim=True)
    count_a = counts_raw[0][rows][:, rows].double() + args.alpha
    frequency = masses[0][rows]
    order = ordered_indices(frequency, "random", args.seed)
    tree = DepthScheduledTree(
        p_a,
        count_a,
        order,
        args.leaves,
        args.alpha,
        1.0,
        0.0,
        "hard",
        args.seed_tokens,
        args.split_iters,
        schedule=SCHEDULES["reverse-c16f2"],
    )
    tree.finish()

    route_a, route_b = tree.route(p_a), tree.route(p_b)
    route = 0.5 * (route_a + route_b)
    prediction = (route @ tree.leaf_prototypes()).clamp_min(EPS)
    prediction /= prediction.sum(1, keepdim=True)
    occupancy = torch.bincount(route.argmax(1), minlength=args.leaves).double()
    metrics = {
        "sealed_c_nll": float(-(p_c * prediction.log()).sum(1).mean()),
        "leaf_utilization": float((occupancy > 0).double().mean()),
        "leaf_used": int((occupancy > 0).sum()),
        "ab_route_js": float(js(route_a, route_b).mean()),
        "seed_route_drift": float(js(tree.initial_seed_routes, tree.route(p_a[tree.seed])).mean()),
    }
    target_hash = hashlib.sha256(
        json.dumps(active_target_ids, separators=(",", ":")).encode()
    ).hexdigest()
    formal = args.max_rows_per_source == 500_000
    checks = {
        "rows": (len(rows) == EXPECTED["rows"]) if formal else None,
        "target_ids_sha256": (target_hash == EXPECTED["target_ids_sha256"]) if formal else None,
        "sealed_c_nll": (
            abs(metrics["sealed_c_nll"] - EXPECTED["sealed_c_nll"]) <= args.metric_tolerance
        ) if formal else None,
        "leaf_utilization": (
            abs(metrics["leaf_utilization"] - EXPECTED["leaf_utilization"]) <= args.metric_tolerance
        ) if formal else None,
    }
    reach = route_node_probabilities(tree, p_a)
    combined_hash = hashlib.sha256(
        (tensor_hash(tree.stats) + tensor_hash(tree.mass) + tensor_hash(route_a)).encode()
    ).hexdigest()
    return {
        "rows": len(rows),
        "view_receipt": receipt,
        "target_ids_sha256": target_hash,
        "metrics": metrics,
        "tree_sha256": combined_hash,
        "stats_sha256": tensor_hash(tree.stats),
        "mass_sha256": tensor_hash(tree.mass),
        "route_a_sha256": tensor_hash(route_a),
        "reconstruction": {
            "formal_contract_applies": formal,
            "checks": checks,
            "valid": all(value is True for value in checks.values()) if formal else True,
            "expected": EXPECTED,
        },
        "nodes": node_audit(tree, p_a, reach, labels, args.top_k),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--target-ids-json", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--max-rows-per-source", type=int, default=20_000)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--seed", type=int, default=21003)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--metric-tolerance", type=float, default=1e-10)
    args = parser.parse_args()

    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    result = run(args)
    result["config"] = vars(args)
    result["source_sha256"] = sha256_file(Path(__file__).resolve())
    result["elapsed_seconds"] = time.time() - started
    write_json(evidence / "summary.json", result)
    (evidence / "node_report.md").write_text(markdown_report(result), encoding="utf-8")
    print(json.dumps({
        "rows": result["rows"],
        "metrics": result["metrics"],
        "tree_sha256": result["tree_sha256"],
        "reconstruction": result["reconstruction"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
