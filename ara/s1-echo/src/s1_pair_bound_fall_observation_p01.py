#!/usr/bin/env python3
"""Observe real-corpus ordered token pairs falling as single TreeHeap objects."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import sentencepiece as spm
import torch

from s1_nio_progressive_bpe_treeheap_fall_b02 import SOURCES, iter_source
from s1_probability_residual_tree_mc_a11 import (
    SearchState,
    deterministic_initial,
    nll_for_assignment,
    probability,
    propose,
    route,
    utilization_entropy,
)


EPS = 1e-12


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stable_bucket(parts: Sequence[int], buckets: int, salt: str) -> int:
    payload = salt.encode("ascii") + b":" + b",".join(str(int(x)).encode("ascii") for x in parts)
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % buckets


def parse_sources(values: Sequence[str]) -> Dict[str, str]:
    if not values:
        return dict(SOURCES)
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"invalid source {value!r}; expected name=/absolute/path")
        result[name] = path
    return result


def records(sources: Dict[str, str], max_rows: int) -> Iterable[Tuple[int, str, int, str]]:
    for source_index, (name, path) in enumerate(sources.items()):
        for line_index, texts in iter_source(name, path, max_rows):
            for text_index, text in enumerate(texts):
                yield source_index, name, line_index * 4 + text_index, text


def is_test_record(source_index: int, record_index: int, test_mod: int) -> bool:
    return ((record_index * 17 + source_index * 37) % test_mod) == 0


def first_pass(args, sp, sources: Dict[str, str]) -> Tuple[List[Tuple[int, int]], List[int], dict]:
    token_frequency: Counter[int] = Counter()
    pair_frequency: Counter[Tuple[int, int]] = Counter()
    rows = defaultdict(int)
    texts = defaultdict(int)
    tokens = defaultdict(int)
    started = time.time()
    for source_index, name, record_index, text in records(sources, args.max_rows_per_source):
        rows[name] = max(rows[name], record_index // 4 + 1)
        texts[name] += 1
        ids = [int(x) for x in sp.encode(text, out_type=int) if int(x) >= args.min_token_id]
        tokens[name] += len(ids)
        if is_test_record(source_index, record_index, args.test_mod):
            continue
        token_frequency.update(ids)
        pair_frequency.update(zip(ids[:-1], ids[1:]))
    selected_pairs = [
        pair for pair, count in pair_frequency.most_common(args.pair_budget)
        if count >= args.min_pair_count
    ]
    selected_contexts = [token for token, _ in token_frequency.most_common(args.context_budget)]
    receipt = {
        "rows": dict(rows),
        "texts": dict(texts),
        "tokens": dict(tokens),
        "candidate_pairs": len(pair_frequency),
        "selected_pairs": len(selected_pairs),
        "selected_contexts": len(selected_contexts),
        "selected_pair_train_occurrences": int(sum(pair_frequency[p] for p in selected_pairs)),
        "elapsed_seconds": time.time() - started,
    }
    return selected_pairs, selected_contexts, receipt


def second_pass(args, sp, sources, pairs, contexts):
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    context_index = {token: index for index, token in enumerate(contexts)}
    pair_train = np.zeros((len(pairs), len(contexts)), dtype=np.int64)
    pair_test = np.zeros_like(pair_train)
    member_tokens = sorted({token for pair in pairs for token in pair})
    member_index = {token: index for index, token in enumerate(member_tokens)}
    token_train = np.zeros((len(member_tokens), len(contexts)), dtype=np.int64)
    token_test = np.zeros_like(token_train)
    pair_occurrences = np.zeros((2, len(pairs)), dtype=np.int64)
    started = time.time()

    for source_index, _name, record_index, text in records(sources, args.max_rows_per_source):
        ids = [int(x) for x in sp.encode(text, out_type=int) if int(x) >= args.min_token_id]
        target_pair = pair_test if is_test_record(source_index, record_index, args.test_mod) else pair_train
        target_token = token_test if is_test_record(source_index, record_index, args.test_mod) else token_train
        split = 1 if target_pair is pair_test else 0
        for position, token in enumerate(ids):
            row = member_index.get(token)
            if row is None:
                continue
            lo = max(0, position - args.window)
            hi = min(len(ids), position + args.window + 1)
            for context_position in range(lo, hi):
                if context_position == position:
                    continue
                column = context_index.get(ids[context_position])
                if column is not None:
                    target_token[row, column] += 1
        for position, pair in enumerate(zip(ids[:-1], ids[1:])):
            row = pair_index.get(pair)
            if row is None:
                continue
            pair_occurrences[split, row] += 1
            lo = max(0, position - args.window)
            hi = min(len(ids), position + 2 + args.window)
            for context_position in range(lo, hi):
                if context_position == position or context_position == position + 1:
                    continue
                column = context_index.get(ids[context_position])
                if column is not None:
                    target_pair[row, column] += 1
    receipt = {
        "pair_context_train": int(pair_train.sum()),
        "pair_context_test": int(pair_test.sum()),
        "pair_occurrences_train": int(pair_occurrences[0].sum()),
        "pair_occurrences_test": int(pair_occurrences[1].sum()),
        "member_tokens": len(member_tokens),
        "elapsed_seconds": time.time() - started,
    }
    return (
        torch.from_numpy(pair_train),
        torch.from_numpy(pair_test),
        torch.from_numpy(token_train),
        torch.from_numpy(token_test),
        member_tokens,
        pair_occurrences,
        receipt,
    )


def frequency_assignment(mass: torch.Tensor, leaves: int) -> torch.Tensor:
    order = torch.argsort(mass)
    result = torch.empty_like(order)
    result[order] = torch.arange(len(order), device=mass.device) * leaves // max(1, len(order))
    return result.clamp_max(leaves - 1)


def hashed_assignment(pairs: Sequence[Tuple[int, int]], leaves: int, mode: str, device) -> torch.Tensor:
    rows = []
    for left, right in pairs:
        parts = (left, right) if mode == "pair" else ((left,) if mode == "left" else (right,))
        rows.append(stable_bucket(parts, leaves, mode))
    return torch.tensor(rows, dtype=torch.long, device=device)


def normalized_mutual_information(a: torch.Tensor, b: torch.Tensor, weights: torch.Tensor) -> float:
    a = a.detach().cpu().long()
    b = b.detach().cpu().long()
    weights = weights.detach().cpu().double()
    total = weights.sum().clamp_min(EPS)
    joint = defaultdict(float)
    pa = defaultdict(float)
    pb = defaultdict(float)
    for ai, bi, weight in zip(a.tolist(), b.tolist(), weights.tolist()):
        joint[(ai, bi)] += weight
        pa[ai] += weight
        pb[bi] += weight
    mi = 0.0
    for (ai, bi), weight in joint.items():
        p = weight / float(total)
        mi += p * math.log(p / ((pa[ai] / float(total)) * (pb[bi] / float(total))))
    ha = -sum((v / float(total)) * math.log(v / float(total)) for v in pa.values() if v > 0)
    hb = -sum((v / float(total)) * math.log(v / float(total)) for v in pb.values() if v > 0)
    return mi / max(EPS, math.sqrt(ha * hb))


def pair_text(sp, pair: Tuple[int, int]) -> str:
    return sp.id_to_piece(pair[0]) + " " + sp.id_to_piece(pair[1])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--max-rows-per-source", type=int, default=5000)
    parser.add_argument("--pair-budget", type=int, default=1024)
    parser.add_argument("--context-budget", type=int, default=512)
    parser.add_argument("--min-pair-count", type=int, default=5)
    parser.add_argument("--min-token-id", type=int, default=4)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--test-mod", type=int, default=20)
    parser.add_argument("--fit-ratio", type=float, default=0.8)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = Path(args.evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    sources = parse_sources(args.source)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    pairs, contexts, pass1 = first_pass(args, sp, sources)
    if len(pairs) < 2**args.depth:
        raise RuntimeError(f"only {len(pairs)} selected pairs for {2**args.depth} leaves")
    pair_train, pair_test, token_train, _token_test, member_tokens, occurrences, pass2 = second_pass(
        args, sp, sources, pairs, contexts
    )

    nonzero = (pair_train.sum(1) > 0) & (pair_test.sum(1) > 0)
    keep = nonzero.nonzero(as_tuple=False).flatten()
    pairs = [pairs[int(index)] for index in keep]
    pair_train = pair_train[keep]
    pair_test = pair_test[keep]
    occurrences = occurrences[:, keep.numpy()]
    device = torch.device(args.device)
    original_train = pair_train.to(torch.float64)
    sealed_test = pair_test.to(device=device, dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    fit = torch.binomial(original_train, torch.full_like(original_train, args.fit_ratio), generator=generator).to(device)
    dev = (original_train - fit.cpu()).to(device)
    x = probability(fit, args.alpha).sqrt()
    weights = fit.sum(1).clamp_min(1.0)
    leaves = 2**args.depth

    axes, thresholds = deterministic_initial(x, weights, args.depth)
    initial_assignment, _ = route(x, axes, thresholds, args.depth)
    initial_dev = nll_for_assignment(fit, dev, initial_assignment, leaves, args.alpha)
    initial = SearchState(axes, thresholds, initial_dev)
    current = copy.deepcopy(initial)
    best = copy.deepcopy(initial)
    rng = random.Random(args.seed + 1)
    trace = []
    accepted = 0
    for iteration in range(args.iterations):
        proposal_axes, proposal_thresholds, meta = propose(current, x, weights, args.depth, rng)
        assignment, _ = route(x, proposal_axes, proposal_thresholds, args.depth)
        value = nll_for_assignment(fit, dev, assignment, leaves, args.alpha)
        temperature = args.temperature * (0.985**iteration)
        improvement = current.dev_nll - value
        take = improvement >= 0 or rng.random() < math.exp(improvement / max(temperature, 1e-6))
        if take:
            current = SearchState(proposal_axes, proposal_thresholds, value)
            accepted += 1
        if value < best.dev_nll:
            best = SearchState(proposal_axes.clone(), proposal_thresholds.clone(), value)
        trace.append({"iteration": iteration, "proposal": meta, "dev_nll": value,
                      "accepted": take, "best_dev_nll": best.dev_nll})

    best_assignment, visited = route(x, best.axes, best.thresholds, args.depth)
    control_assignments = {
        "random": torch.randint(leaves, (len(pairs),), generator=torch.Generator().manual_seed(args.seed + 2)).to(device),
        "pair_hash": hashed_assignment(pairs, leaves, "pair", device),
        "frequency": frequency_assignment(weights, leaves),
        "left_only": hashed_assignment(pairs, leaves, "left", device),
        "right_only": hashed_assignment(pairs, leaves, "right", device),
    }
    test_nll = {"initial": nll_for_assignment(fit, sealed_test, initial_assignment, leaves, args.alpha),
                "searched": nll_for_assignment(fit, sealed_test, best_assignment, leaves, args.alpha)}
    test_nll.update({name: nll_for_assignment(fit, sealed_test, assignment, leaves, args.alpha)
                     for name, assignment in control_assignments.items()})

    member_row = {token: index for index, token in enumerate(member_tokens)}
    token_probability = probability(token_train.to(device=device, dtype=torch.float64), args.alpha)
    composed = torch.stack([
        ((token_probability[member_row[left]] + token_probability[member_row[right]]) * 0.5).sqrt()
        for left, right in pairs
    ])
    composed_assignment, _ = route(composed, best.axes, best.thresholds, args.depth)
    composition_agreement = float((composed_assignment == best_assignment).double().mean().item())

    utilization, occupancy_entropy = utilization_entropy(best_assignment, weights, leaves)
    left_ids = torch.tensor([left for left, _ in pairs], device=device)
    right_ids = torch.tensor([right for _, right in pairs], device=device)
    frequency_buckets = frequency_assignment(weights, min(8, leaves))
    dependence = {
        "left_token_nmi": normalized_mutual_information(best_assignment, left_ids, weights),
        "right_token_nmi": normalized_mutual_information(best_assignment, right_ids, weights),
        "frequency_bucket_nmi": normalized_mutual_information(best_assignment, frequency_buckets, weights),
    }

    pair_to_index = {pair: index for index, pair in enumerate(pairs)}
    reverse_rows = [(index, pair_to_index[(right, left)]) for index, (left, right) in enumerate(pairs)
                    if left != right and (right, left) in pair_to_index and index < pair_to_index[(right, left)]]
    reverse_different = None
    reverse_mean_lcp = None
    if reverse_rows:
        different = []
        lcps = []
        visited_cpu = visited.detach().cpu()
        assignment_cpu = best_assignment.detach().cpu()
        for first, second in reverse_rows:
            different.append(int(assignment_cpu[first] != assignment_cpu[second]))
            lcps.append(sum(int(a == b) for a, b in zip(visited_cpu[first].tolist(), visited_cpu[second].tolist())))
        reverse_different = float(np.mean(different))
        reverse_mean_lcp = float(np.mean(lcps))

    leaf_examples = {}
    mass_cpu = weights.detach().cpu()
    assignment_cpu = best_assignment.detach().cpu()
    fit_cpu = fit.detach().cpu()
    for leaf in range(leaves):
        rows = (assignment_cpu == leaf).nonzero(as_tuple=False).flatten().tolist()
        rows.sort(key=lambda index: float(mass_cpu[index]), reverse=True)
        context_mass = fit_cpu[rows].sum(0) if rows else torch.zeros(len(contexts), dtype=torch.float64)
        top_contexts = torch.argsort(context_mass, descending=True)[:8].tolist() if rows else []
        leaf_examples[str(leaf)] = {
            "pair_count": len(rows),
            "mass": float(mass_cpu[rows].sum()) if rows else 0.0,
            "pairs": [{"ids": list(pairs[index]), "text": pair_text(sp, pairs[index]),
                       "fit_contexts": float(mass_cpu[index])} for index in rows[:8]],
            "contexts": [{"id": contexts[index], "piece": sp.id_to_piece(contexts[index]),
                          "count": float(context_mass[index])} for index in top_contexts],
        }

    finite = all(math.isfinite(value) for value in test_nll.values())
    gates = {
        "finite": finite,
        "pairs_ge_256": len(pairs) >= 256,
        "leaf_utilization_ge_0_50": utilization >= 0.5,
        "dev_improves": best.dev_nll < initial_dev,
        "sealed_beats_all_controls": test_nll["searched"] < min(test_nll[name] for name in control_assignments),
    }
    summary = {
        "claim": "S1-PAIR-FALL-P01-C01",
        "boundary": "Ordered adjacent pairs fall as directly observed joint context fields; no recursive binder, READ, decoder, or generation claim.",
        "config": vars(args),
        "sources": sources,
        "shape": {"pairs": len(pairs), "contexts": len(contexts), "leaves": leaves},
        "receipts": {"pass1": pass1, "pass2": pass2},
        "search": {"initial_dev_nll": initial_dev, "best_dev_nll": best.dev_nll,
                   "dev_gain": initial_dev - best.dev_nll, "accepted": accepted},
        "sealed_test_nll": test_nll,
        "structure": {"leaf_utilization": utilization, "occupancy_entropy": occupancy_entropy,
                      "assignment_sha256": hashlib.sha256(best_assignment.detach().cpu().numpy().tobytes()).hexdigest()},
        "dependence": dependence,
        "composition_audit": {"unigram_mean_route_agreement": composition_agreement},
        "reverse_pair_audit": {"pairs": len(reverse_rows), "different_leaf_rate": reverse_different,
                               "mean_common_path_nodes": reverse_mean_lcp},
        "gates": gates,
        "claim_supported": all(gates.values()),
    }
    write_json(out / "summary.json", summary)
    write_json(out / "leaf_examples.json", leaf_examples)
    write_json(out / "pairs.json", [{"ids": list(pair), "text": pair_text(sp, pair),
                                      "leaf": int(best_assignment[index].item()),
                                      "train_occurrences": int(occurrences[0, index]),
                                      "test_occurrences": int(occurrences[1, index])}
                                     for index, pair in enumerate(pairs)])
    (out / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    files = [out / "summary.json", out / "leaf_examples.json", out / "pairs.json", out / "trace.jsonl"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(path)}  {path.name}\n" for path in files), encoding="ascii")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
