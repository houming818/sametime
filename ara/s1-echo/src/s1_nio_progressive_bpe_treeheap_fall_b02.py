#!/usr/bin/env python3
"""Full-corpus progressive BPE installation over released NIO data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import sentencepiece as spm
import torch

from s1_progressive_bpe_treeheap_fall_b01 import SharedTreeHeap, js_rows, lcp


STAGE_NAMES = ["atomic", "repeat", "merge2", "short", "long"]
EXPECTED_ROWS = {"mono": 2_972_976, "parallel": 7_304_358, "qa": 4_767_788}
DATASET_ROOT_SHA256 = "75caafdc24058eb96a957fd680b41789843eb3726e4febb4a110b7c96b38be29"
SOURCES = {
    "mono": "/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl",
    "parallel": "/home/nio/datasets/nio/releases/NioClean-ZHEN-S098-7M-v2/pairs.tsv",
    "qa": "/home/nio/datasets/nio/releases/NioQA-ZH-S090-v1/data.jsonl",
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def piece_stage(piece: str) -> int:
    surface = piece.lstrip("▁")
    if len(surface) <= 1:
        return 0
    if len(surface) % 2 == 0 and surface[: len(surface) // 2] == surface[len(surface) // 2 :]:
        return 1
    if len(surface) <= 2:
        return 2
    if len(surface) <= 4:
        return 3
    return 4


def segment_surface(surface: str, allowed: Dict[str, int]) -> Optional[List[int]]:
    best: List[Optional[List[int]]] = [None] * (len(surface) + 1)
    best[0] = []
    for end in range(1, len(surface) + 1):
        candidate = None
        for start in range(end):
            if best[start] is None:
                continue
            token_id = allowed.get(surface[start:end])
            if token_id is None:
                continue
            path = [*best[start], token_id]
            if candidate is None or len(path) < len(candidate):
                candidate = path
        best[end] = candidate
    return best[-1]


def build_expansions(sp: spm.SentencePieceProcessor) -> Tuple[np.ndarray, List[List[List[int]]], Dict[str, object]]:
    vocab = sp.vocab_size()
    pieces = [sp.id_to_piece(i) for i in range(vocab)]
    stages = np.array([piece_stage(piece) if i >= 4 else 0 for i, piece in enumerate(pieces)], dtype=np.int8)
    expansions: List[List[List[int]]] = [[[i] for i in range(vocab)] for _ in range(5)]
    fallback = [0] * 5
    for stage in range(4):
        allowed = {pieces[i]: i for i in range(4, vocab) if stages[i] <= stage}
        for token_id in range(4, vocab):
            if stages[token_id] <= stage:
                continue
            result = segment_surface(pieces[token_id], allowed)
            if not result:
                fallback[stage] += 1
                result = [token_id]
            expansions[stage][token_id] = result
    audit = {
        "vocab_size": vocab,
        "piece_stage_counts": {STAGE_NAMES[s]: int((stages[4:] == s).sum()) for s in range(5)},
        "segmentation_fallbacks": {STAGE_NAMES[s]: fallback[s] for s in range(5)},
    }
    return stages, expansions, audit


def expand(ids: Sequence[int], table: Sequence[Sequence[int]]) -> List[int]:
    result: List[int] = []
    for token_id in ids:
        if token_id >= 4:
            result.extend(table[token_id])
    return result


def iter_source(name: str, path: str, max_rows: int) -> Iterable[Tuple[int, List[str]]]:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line_index, line in enumerate(handle):
            if max_rows and line_index >= max_rows:
                break
            if name == "parallel":
                fields = line.rstrip("\r\n").split("\t")
                texts = fields[:2] if len(fields) >= 2 else []
            else:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = {}
                texts = [row.get("text", "")] if name == "mono" else [row.get("prompt", ""), row.get("response", "")]
            yield line_index, [str(text) for text in texts if str(text).strip()]


def append_progress(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def scan_frequency(args, sp, expansions, evidence: Path) -> Tuple[np.ndarray, dict]:
    cache = evidence / "stage_frequency.npz"
    receipt_path = evidence / "pass1_receipt.json"
    if cache.exists() and receipt_path.exists():
        return np.load(cache)["frequency"], json.loads(receipt_path.read_text(encoding="utf-8"))
    frequency = np.zeros((5, sp.vocab_size()), dtype=np.uint64)
    rows, texts, tokens = {}, {}, {}
    progress = evidence / "progress.jsonl"
    started = time.time()
    for source_index, (name, path) in enumerate(SOURCES.items()):
        row_count = text_count = token_count = 0
        for line_index, record_texts in iter_source(name, path, args.max_rows_per_source):
            row_count += 1
            text_count += len(record_texts)
            for text in record_texts:
                ids = sp.encode(text, out_type=int)
                token_count += len(ids)
                for stage in range(5):
                    sequence = expand(ids, expansions[stage])
                    if sequence:
                        frequency[stage] += np.bincount(sequence, minlength=sp.vocab_size()).astype(np.uint64)
            if row_count % args.progress_every == 0:
                append_progress(progress, {"pass": 1, "source": name, "rows": row_count,
                                           "texts": text_count, "tokens": token_count,
                                           "elapsed_seconds": time.time() - started})
        rows[name], texts[name], tokens[name] = row_count, text_count, token_count
    expected = {name: min(total, args.max_rows_per_source) if args.max_rows_per_source else total
                for name, total in EXPECTED_ROWS.items()}
    receipt = {"rows": rows, "texts": texts, "full_bpe_tokens": tokens,
               "expected_rows": expected, "exact_rows": rows == expected,
               "elapsed_seconds": time.time() - started}
    np.savez_compressed(cache, frequency=frequency)
    write_json(receipt_path, receipt)
    return frequency, receipt


def select_targets(frequency: np.ndarray, stages: np.ndarray, expansions, budget: int) -> Tuple[List[int], Dict[int, List[int]], dict]:
    quotas = [0.14, 0.04, 0.34, 0.28, 0.20]
    selected = set()
    for stage, ratio in enumerate(quotas):
        count = max(1, int(round(budget * ratio)))
        candidates = np.where((stages == stage) & (frequency[stage] > 0))[0]
        order = candidates[np.argsort(frequency[stage, candidates])[::-1]]
        selected.update(int(x) for x in order[:count])
    if len(selected) < budget:
        candidates = [i for i in range(4, len(stages)) if i not in selected and frequency[stages[i], i] > 0]
        candidates.sort(key=lambda i: int(frequency[stages[i], i]), reverse=True)
        selected.update(candidates[: budget - len(selected)])
    parents: Dict[int, List[int]] = {}
    frontier = list(selected)
    while frontier:
        token_id = frontier.pop()
        stage = int(stages[token_id])
        if stage == 0:
            continue
        components = [int(x) for x in expansions[stage - 1][token_id] if x >= 4]
        parents[token_id] = components
        for component in components:
            if component not in selected and frequency[int(stages[component]), component] > 0:
                selected.add(component)
                frontier.append(component)
    target_ids = sorted(selected, key=lambda i: (int(stages[i]), -int(frequency[int(stages[i]), i]), i))
    audit = {"requested_budget": budget, "selected_with_parent_closure": len(target_ids),
             "stage_counts": {STAGE_NAMES[s]: sum(int(stages[i]) == s for i in target_ids) for s in range(5)},
             "binary_parent_links": sum(len(parents.get(i, [])) == 2 for i in target_ids)}
    return target_ids, parents, audit


class PairAccumulator:
    def __init__(self, size: int, flush_pairs: int = 1_000_000):
        self.size = size
        self.flush_pairs = flush_pairs
        self.train = np.zeros(size * size, dtype=np.uint64)
        self.test = np.zeros(size * size, dtype=np.uint64)
        self.buffers = {False: [], True: []}
        self.buffered = {False: 0, True: 0}

    def add(self, flat: np.ndarray, is_test: bool) -> None:
        if len(flat) == 0:
            return
        self.buffers[is_test].append(flat.astype(np.int64, copy=False))
        self.buffered[is_test] += len(flat)
        if self.buffered[is_test] >= self.flush_pairs:
            self.flush(is_test)

    def flush(self, is_test: bool) -> None:
        if not self.buffers[is_test]:
            return
        merged = np.concatenate(self.buffers[is_test])
        values, counts = np.unique(merged, return_counts=True)
        target = self.test if is_test else self.train
        target[values] += counts.astype(np.uint64)
        self.buffers[is_test].clear()
        self.buffered[is_test] = 0

    def finish(self) -> Tuple[np.ndarray, np.ndarray]:
        self.flush(False)
        self.flush(True)
        return self.train.reshape(self.size, self.size), self.test.reshape(self.size, self.size)


def scan_contexts(args, sp, stages, expansions, target_ids, evidence: Path) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    cache = evidence / "context_counts.pt"
    receipt_path = evidence / "pass2_receipt.json"
    if cache.exists() and receipt_path.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        return payload["train"], payload["test"], json.loads(receipt_path.read_text(encoding="utf-8"))
    size = len(target_ids)
    row_map = np.full(sp.vocab_size(), -1, dtype=np.int32)
    row_map[np.array(target_ids)] = np.arange(size, dtype=np.int32)
    row_stage = stages[np.array(target_ids)]
    accumulator = PairAccumulator(size)
    rows, texts = {}, {}
    train_records = test_records = 0
    started = time.time()
    progress = evidence / "progress.jsonl"
    for source_index, (name, path) in enumerate(SOURCES.items()):
        row_count = text_count = 0
        for line_index, record_texts in iter_source(name, path, args.max_rows_per_source):
            row_count += 1
            text_count += len(record_texts)
            is_test = ((line_index * 17 + source_index * 37) % args.test_mod) == 0
            if is_test:
                test_records += 1
            else:
                train_records += 1
            for text in record_texts:
                full_ids = sp.encode(text, out_type=int)
                for stage in range(5):
                    sequence = expand(full_ids, expansions[stage])
                    if len(sequence) < 2:
                        continue
                    arr = np.asarray(sequence, dtype=np.int32)
                    mapped = row_map[arr]
                    for distance in range(1, args.window + 1):
                        if distance >= len(arr):
                            break
                        for centers, contexts in ((mapped[:-distance], mapped[distance:]),
                                                  (mapped[distance:], mapped[:-distance])):
                            valid = (centers >= 0) & (contexts >= 0)
                            if not np.any(valid):
                                continue
                            center_rows = centers[valid]
                            valid_stage = row_stage[center_rows] == stage
                            if np.any(valid_stage):
                                flat = center_rows[valid_stage].astype(np.int64) * size + contexts[valid][valid_stage]
                                accumulator.add(flat, is_test)
            if row_count % args.progress_every == 0:
                append_progress(progress, {"pass": 2, "source": name, "rows": row_count,
                                           "texts": text_count, "train_pairs_buffered": accumulator.buffered[False],
                                           "test_pairs_buffered": accumulator.buffered[True],
                                           "elapsed_seconds": time.time() - started})
        rows[name], texts[name] = row_count, text_count
    train_np, test_np = accumulator.finish()
    train = torch.from_numpy(train_np.astype(np.int64, copy=False))
    test = torch.from_numpy(test_np.astype(np.int64, copy=False))
    stage_pairs = {}
    for stage in range(5):
        mask = torch.tensor(row_stage == stage)
        stage_pairs[STAGE_NAMES[stage]] = {"train": int(train[mask].sum()), "test": int(test[mask].sum())}
    receipt = {"rows": rows, "texts": texts, "train_records": train_records,
               "test_records": test_records, "train_pairs": int(train.sum()),
               "test_pairs": int(test.sum()), "stage_pairs": stage_pairs,
               "elapsed_seconds": time.time() - started}
    torch.save({"train": train, "test": test}, cache)
    write_json(receipt_path, receipt)
    return train, test, receipt


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def distributions(counts: torch.Tensor, alpha: float, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    data = counts.to(device=device, dtype=torch.float32) + alpha
    probability = data / data.sum(1, keepdim=True)
    return probability.sqrt(), probability


def weighted_nll(model, observation, target_counts, rows) -> float:
    with torch.no_grad():
        rows_cpu = rows.detach().cpu()
        route, _levels, _error = model.route(observation[rows_cpu.to(observation.device)])
        prediction = (route @ model.decoder_logits.softmax(1)).clamp_min(1e-9)
        counts = target_counts[rows_cpu].to(prediction.device, torch.float32)
        return float((-(counts * prediction.log()).sum() / counts.sum().clamp_min(1.0)).cpu())


def train_block(model, observation, target_probability, row_mass, rows, steps, args) -> Tuple[List[dict], bool]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rows = rows.to(args.device)
    trace, finite = [], True
    for step in range(steps + 1):
        route, _levels, conservation = model.route(observation[rows])
        prediction = (route @ model.decoder_logits.softmax(1)).clamp_min(1e-9)
        per_row = -(target_probability[rows] * prediction.log()).sum(1)
        weights = row_mass[rows]
        nll = (per_row * weights).sum() / weights.sum().clamp_min(1.0)
        balance = (route.mean(0) * model.leaves - 1.0).square().mean()
        objective = nll + args.balance_weight * balance
        if step == 0 or step == steps or step % max(1, steps // 4) == 0:
            trace.append({"step": step, "nll": float(nll.detach().cpu()),
                          "balance": float(balance.detach().cpu()),
                          "conservation": float(conservation.detach().cpu())})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        finite = all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                     for parameter in model.parameters())
        if not finite:
            break
        optimizer.step()
    return trace, finite


@torch.no_grad()
def model_audit(model, observation, train_counts, test_counts, active_rows, target_ids,
                stages, parents, pieces, seed) -> dict:
    active_rows = active_rows.to(observation.device)
    route, _levels, conservation = model.route(observation[active_rows])
    leaf = route.argmax(1).cpu()
    occupancy = torch.bincount(leaf, minlength=model.leaves).float()
    used = occupancy[occupancy > 0]
    p = used / used.sum()
    active_list = active_rows.cpu().tolist()
    row_lookup = {target_ids[int(row)]: local for local, row in enumerate(active_list)}
    child_js, random_js, child_lcp, random_lcp = [], [], [], []
    rng = np.random.default_rng(seed + 901)
    masses = train_counts.sum(1).cpu().numpy()
    for local, row in enumerate(active_list):
        token_id = target_ids[row]
        component_ids = parents.get(token_id, [])
        if len(component_ids) != 2 or any(component not in row_lookup for component in component_ids):
            continue
        child_local = [row_lookup[x] for x in component_ids]
        for child in child_local:
            child_js.append(float(js_rows(route[local:local+1], route[child:child+1]).cpu()))
            child_lcp.append(lcp(int(leaf[local]), int(leaf[child]), model.depth))
        candidates = [i for i, other_row in enumerate(active_list)
                      if i != local and i not in child_local]
        candidates.sort(key=lambda i: abs(math.log1p(masses[active_list[i]]) - math.log1p(masses[row])))
        pool = candidates[: min(32, len(candidates))]
        random_local = int(rng.choice(pool))
        random_js.append(float(js_rows(route[local:local+1], route[random_local:random_local+1]).cpu()))
        random_lcp.append(lcp(int(leaf[local]), int(leaf[random_local]), model.depth))
    prediction = route @ model.decoder_logits.softmax(1)
    sample_rows = torch.topk(train_counts[active_rows.cpu()].sum(1), min(8, len(active_rows))).indices
    samples = []
    for sample_local in sample_rows.tolist():
        top = prediction[sample_local].topk(5)
        samples.append({"piece": pieces[target_ids[int(active_list[sample_local])]],
                        "leaf": int(leaf[sample_local]),
                        "top_contexts": [[pieces[target_ids[int(index)]], float(value)]
                                         for value, index in zip(top.values.cpu(), top.indices.cpu())]})
    return {"active_units": len(active_rows), "train_nll": weighted_nll(model, observation, train_counts, active_rows),
            "test_nll": weighted_nll(model, observation, test_counts, active_rows),
            "conservation_max_abs": float(conservation.cpu()), "leaf_used": int((occupancy > 0).sum()),
            "leaf_utilization": float((occupancy > 0).float().mean()),
            "largest_leaf_fraction": float(occupancy.max() / occupancy.sum()),
            "occupancy_entropy": float((-(p * p.log()).sum() / math.log(model.leaves)).cpu()) if len(used) > 1 else 0.0,
            "child_js": float(np.mean(child_js)) if child_js else None,
            "random_js": float(np.mean(random_js)) if random_js else None,
            "child_lcp": float(np.mean(child_lcp)) if child_lcp else None,
            "random_lcp": float(np.mean(random_lcp)) if random_lcp else None,
            "binary_links_evaluated": len(random_js), "samples": samples,
            "finite": bool(torch.isfinite(route).all() and torch.isfinite(prediction).all())}


def train_arm(name, train_counts, test_counts, target_ids, stages, parents, pieces, args, mode) -> dict:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    observation, target_probability = distributions(train_counts, args.alpha, args.device)
    row_mass = train_counts.sum(1).to(args.device, torch.float32).clamp_min(1.0)
    model = SharedTreeHeap(train_counts.shape[1], args.leaves, args.temperature).to(args.device)
    target_stages = torch.tensor([int(stages[token_id]) for token_id in target_ids])
    results, old_rows, old_route, finite = [], None, None, True
    if mode == "all":
        rows = torch.arange(len(target_ids))
        trace, finite = train_block(model, observation, target_probability, row_mass, rows, args.steps * 5, args)
        final = model_audit(model, observation, train_counts, test_counts, rows, target_ids,
                            stages, parents, pieces, args.seed)
        return {"trace": trace, "final": final, "finite": finite and final["finite"]}
    for stage in range(5):
        active = torch.where(target_stages <= stage)[0]
        training = active if mode == "replay" else torch.where(target_stages == stage)[0]
        trace, stage_finite = train_block(model, observation, target_probability, row_mass, training, args.steps, args)
        after = model_audit(model, observation, train_counts, test_counts, active, target_ids,
                            stages, parents, pieces, args.seed + stage)
        drift = None
        if old_rows is not None:
            with torch.no_grad():
                new_route = model.route(observation[old_rows.to(args.device)])[0].cpu()
            drift = float(js_rows(old_route, new_route).mean())
        with torch.no_grad():
            old_route = model.route(observation[active.to(args.device)])[0].cpu()
        old_rows = active
        finite = finite and stage_finite and after["finite"]
        results.append({"stage": STAGE_NAMES[stage], "trained_units": len(training),
                        "trace": trace, "after": after, "old_route_js_drift": drift,
                        "finite_gradients": stage_finite})
    return {"stages": results, "final": results[-1]["after"], "finite": finite}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--max-rows-per-source", type=int, default=20_000)
    parser.add_argument("--target-budget", type=int, default=512)
    parser.add_argument("--leaves", type=int, default=16)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--test-mod", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--balance-weight", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--progress-every", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=19901)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, expansion_audit = build_expansions(sp)
    frequency, pass1 = scan_frequency(args, sp, expansions, evidence)
    target_ids, parents, selection = select_targets(frequency, stages, expansions, args.target_budget)
    pieces = [sp.id_to_piece(i) for i in range(sp.vocab_size())]
    write_json(evidence / "selection.json", {**selection, "targets": [
        {"id": i, "piece": pieces[i], "stage": STAGE_NAMES[int(stages[i])],
         "parents": [pieces[x] for x in parents.get(i, [])]} for i in target_ids]})
    train_counts, test_counts, pass2 = scan_contexts(args, sp, stages, expansions, target_ids, evidence)
    arms = {
        "progressive_replay": train_arm("progressive_replay", train_counts, test_counts, target_ids, stages, parents, pieces, args, "replay"),
        "progressive_new_only": train_arm("progressive_new_only", train_counts, test_counts, target_ids, stages, parents, pieces, args, "new"),
        "all_at_once": train_arm("all_at_once", train_counts, test_counts, target_ids, stages, parents, pieces, args, "all"),
    }
    replay, new_only, all_once = arms["progressive_replay"], arms["progressive_new_only"], arms["all_at_once"]
    mechanical = {
        "exact_input_rows": bool(pass1["exact_rows"]),
        "finite": all(arm["finite"] for arm in arms.values()),
        "conservation_lt_1e_6": max(stage["after"]["conservation_max_abs"] for stage in replay["stages"]) < 1e-6,
        "nonempty_stage_pairs": all(value["train"] > 0 and value["test"] > 0 for value in pass2["stage_pairs"].values()),
        "each_replay_stage_train_nll_decreases": all(stage["trace"][-1]["nll"] < stage["trace"][0]["nll"] for stage in replay["stages"]),
    }
    replay_drift = sum(stage["old_route_js_drift"] or 0 for stage in replay["stages"])
    new_drift = sum(stage["old_route_js_drift"] or 0 for stage in new_only["stages"])
    claim = {
        "replay_test_nll_within_0_05_all": replay["final"]["test_nll"] <= all_once["final"]["test_nll"] + 0.05,
        "replay_test_nll_beats_new_by_0_05": replay["final"]["test_nll"] + 0.05 <= new_only["final"]["test_nll"],
        "replay_drift_below_new_only": replay_drift < new_drift,
        "child_js_below_random": replay["final"]["child_js"] is not None and replay["final"]["child_js"] < replay["final"]["random_js"],
        "child_lcp_above_random": replay["final"]["child_lcp"] is not None and replay["final"]["child_lcp"] > replay["final"]["random_lcp"],
        "leaf_utilization_ge_0_75": replay["final"]["leaf_utilization"] >= 0.75,
        "largest_leaf_le_0_10": replay["final"]["largest_leaf_fraction"] <= 0.10,
    }
    summary = {"claim": "S1-NIO-BPE-FALL-C01", "experiment": "P-S1-NIO-BPE-FALL-B02",
               "config": vars(args), "input": {"dataset_root_sha256": DATASET_ROOT_SHA256,
               "tokenizer": args.spm_model, "tokenizer_sha256": sha256_file(args.spm_model),
               "sources": SOURCES}, "expansion_audit": expansion_audit, "pass1": pass1,
               "selection": selection, "pass2": pass2,
               "counts_sha256": {"train": tensor_sha256(train_counts), "test": tensor_sha256(test_counts)},
               "arms": arms, "mechanical_gates": mechanical, "claim_gates": claim,
               "operational": all(mechanical.values()), "claim_supported": all(claim.values()),
               "elapsed_seconds": time.time() - started}
    write_json(evidence / "summary.json", summary)
    (evidence / "command.txt").write_text(" ".join(__import__("sys").argv) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
