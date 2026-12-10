#!/usr/bin/env python3
"""Grow a shared relation background by fixed-rule pair falls, then audit syntax."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import spacy
import torch

from s1_frequency_seeded_falling_embedding_a08 import FallingTree, js
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256


EPS = 1e-12


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_bucket(parts: Sequence[str], buckets: int, salt: str) -> int:
    payload = salt + "\x1f" + "\x1f".join(parts)
    return int.from_bytes(hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest(), "big") % buckets


def iter_texts(path: str, want_test: bool, limit: int, test_mod: int, max_chars: int) -> Iterable[str]:
    emitted = 0
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line_index, line in enumerate(handle):
            if (line_index % test_mod == 0) != want_test:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            yield text[:max_chars]
            emitted += 1
            if emitted >= limit:
                break


def surface_tokens(doc) -> List[str]:
    return [token.text.strip() for token in doc if token.text.strip() and not token.is_space]


def select_vocabulary(args, tokenizer) -> Tuple[List[str], List[str], dict]:
    frequency: Counter[str] = Counter()
    records = token_count = 0
    for text in iter_texts(args.corpus, False, args.build_records, args.test_mod, args.max_chars):
        tokens = surface_tokens(tokenizer.make_doc(text))
        frequency.update(tokens)
        records += 1
        token_count += len(tokens)
    contexts = [token for token, _ in frequency.most_common(args.context_budget)]
    targets = [token for token, _ in frequency.most_common(args.target_budget)]
    return targets, contexts, {
        "records": records,
        "tokens": token_count,
        "unique_tokens": len(frequency),
        "top_tokens": frequency.most_common(20),
    }


def build_unigram_fields(args, tokenizer, targets, contexts):
    target_index = {token: index for index, token in enumerate(targets)}
    context_index = {token: index for index, token in enumerate(contexts)}
    counts = np.zeros((len(targets), len(contexts)), dtype=np.float64)
    global_counts = np.zeros(len(contexts), dtype=np.float64)
    frequency = np.zeros(len(targets), dtype=np.int64)
    for text in iter_texts(args.corpus, False, args.build_records, args.test_mod, args.max_chars):
        tokens = surface_tokens(tokenizer.make_doc(text))
        for token in tokens:
            column = context_index.get(token)
            if column is not None:
                global_counts[column] += 1
        for position, token in enumerate(tokens):
            row = target_index.get(token)
            if row is None:
                continue
            frequency[row] += 1
            lo = max(0, position - args.context_window)
            hi = min(len(tokens), position + args.context_window + 1)
            for context_position in range(lo, hi):
                if context_position == position:
                    continue
                column = context_index.get(tokens[context_position])
                if column is not None:
                    counts[row, column] += 1
    alpha = args.alpha
    unigram = (counts + alpha) / (counts.sum(1, keepdims=True) + alpha * len(contexts))
    global_probability = (global_counts + alpha) / (global_counts.sum() + alpha * len(contexts))
    return target_index, context_index, torch.from_numpy(unigram), torch.from_numpy(global_probability), frequency


def relation_state(tokens: Sequence[str], first: int, second: int, target_index, context_index,
                   unigram: torch.Tensor, global_probability: torch.Tensor, args) -> Tuple[torch.Tensor, float]:
    local = torch.zeros(len(context_index), dtype=torch.float64)
    lo = max(0, first - args.context_window)
    hi = min(len(tokens), second + args.context_window + 1)
    for position in range(lo, hi):
        if position == first or position == second:
            continue
        column = context_index.get(tokens[position])
        if column is not None:
            local[column] += 1.0
    local_mass = float(local.sum().item())
    local_probability = (local + args.alpha) / (local.sum() + args.alpha * len(context_index))
    left = unigram[target_index[tokens[first]]]
    right = unigram[target_index[tokens[second]]]
    score = (local_probability.clamp_min(EPS).log() + global_probability.clamp_min(EPS).log()
             - left.clamp_min(EPS).log() - right.clamp_min(EPS).log())
    score -= score.mean()
    score = score.clamp(-args.residual_clip, args.residual_clip)
    state = torch.cat((score.clamp_min(0), (-score).clamp_min(0))) + args.channel_alpha
    state /= state.sum().clamp_min(EPS)
    return state, max(1.0, local_mass)


def build_pair_states(args, tokenizer, target_index, context_index, unigram, global_probability):
    states: List[torch.Tensor] = []
    masses: List[float] = []
    identities: List[Tuple[str, str]] = []
    pair_types = Counter()
    for text in iter_texts(args.corpus, False, args.build_records, args.test_mod, args.max_chars):
        tokens = surface_tokens(tokenizer.make_doc(text))
        for first in range(len(tokens)):
            if tokens[first] not in target_index:
                continue
            for distance in range(1, args.pair_distance + 1):
                second = first + distance
                if second >= len(tokens) or tokens[second] not in target_index:
                    continue
                state, mass = relation_state(tokens, first, second, target_index, context_index,
                                             unigram, global_probability, args)
                states.append(state.float())
                masses.append(mass)
                identity = (tokens[first], tokens[second])
                identities.append(identity)
                pair_types[identity] += 1
                if len(states) >= args.max_build_pairs:
                    return torch.stack(states), torch.tensor(masses), identities, pair_types
    return torch.stack(states), torch.tensor(masses), identities, pair_types


def dependency_label(doc, first: int, second: int) -> str | None:
    left, right = doc[first], doc[second]
    if left.head.i == second:
        return "L:" + left.dep_.split(":", 1)[0]
    if right.head.i == first:
        return "R:" + right.dep_.split(":", 1)[0]
    return None


def build_eval_states(args, nlp, target_index, context_index, unigram, global_probability,
                      train_pair_types):
    states: List[torch.Tensor] = []
    identities: List[Tuple[str, str]] = []
    labels: List[str | None] = []
    unseen: List[bool] = []
    distances: List[int] = []
    records = 0
    for text in iter_texts(args.corpus, True, args.eval_records, args.test_mod, args.max_chars):
        doc = nlp(text)
        tokens = surface_tokens(doc)
        # Filtering in surface_tokens preserves all non-space spaCy token indices.
        if len(tokens) != len(doc):
            continue
        records += 1
        for first in range(len(tokens)):
            if tokens[first] not in target_index:
                continue
            for distance in range(1, args.pair_distance + 1):
                second = first + distance
                if second >= len(tokens) or tokens[second] not in target_index:
                    continue
                state, _mass = relation_state(tokens, first, second, target_index, context_index,
                                              unigram, global_probability, args)
                identity = (tokens[first], tokens[second])
                states.append(state.float())
                identities.append(identity)
                labels.append(dependency_label(doc, first, second))
                unseen.append(identity not in train_pair_types)
                distances.append(distance)
                if len(states) >= args.max_eval_pairs:
                    return torch.stack(states), identities, labels, torch.tensor(unseen), torch.tensor(distances), records
    return torch.stack(states), identities, labels, torch.tensor(unseen), torch.tensor(distances), records


def nmi(assignments: torch.Tensor, labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    joint = Counter(zip(assignments.detach().cpu().tolist(), labels))
    pa = Counter(assignments.detach().cpu().tolist())
    pb = Counter(labels)
    total = float(len(labels))
    mutual = sum((count / total) * math.log((count * total) / (pa[a] * pb[b]))
                 for (a, b), count in joint.items())
    ha = -sum((count / total) * math.log(count / total) for count in pa.values())
    hb = -sum((count / total) * math.log(count / total) for count in pb.values())
    return mutual / max(EPS, math.sqrt(ha * hb))


def purity(assignments: torch.Tensor, labels: Sequence[str]) -> float:
    grouped: Dict[int, Counter[str]] = defaultdict(Counter)
    for leaf, label in zip(assignments.detach().cpu().tolist(), labels):
        grouped[int(leaf)][label] += 1
    return sum(max(group.values()) for group in grouped.values()) / max(1, len(labels))


def syntax_metrics(assignments, labels, eligible, min_label_count):
    counts = Counter(label for label, keep in zip(labels, eligible.tolist()) if keep and label is not None)
    accepted = {label for label, count in counts.items() if count >= min_label_count}
    rows = [index for index, (label, keep) in enumerate(zip(labels, eligible.tolist()))
            if keep and label in accepted]
    selected_labels = [labels[index] for index in rows]
    selected_assignment = assignments[rows]
    return {
        "rows": len(rows),
        "labels": dict(sorted(Counter(selected_labels).items())),
        "nmi": nmi(selected_assignment, selected_labels),
        "purity": purity(selected_assignment, selected_labels),
    }, rows


def reconstruction_ce(states, routes, prototypes) -> float:
    prediction = (routes @ prototypes).clamp_min(EPS)
    prediction /= prediction.sum(1, keepdim=True)
    return float((-(states.double() * prediction.log()).sum(1)).mean().item())


def route_controls(identities, frequencies, leaves, seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "random": torch.randint(leaves, (len(identities),), generator=generator),
        "pair_hash": torch.tensor([stable_bucket(pair, leaves, "pair") for pair in identities]),
        "left_hash": torch.tensor([stable_bucket((pair[0],), leaves, "left") for pair in identities]),
        "right_hash": torch.tensor([stable_bucket((pair[1],), leaves, "right") for pair in identities]),
        "frequency": torch.tensor(frequencies).clamp_max(leaves - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--build-records", type=int, default=500)
    parser.add_argument("--eval-records", type=int, default=100)
    parser.add_argument("--test-mod", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--target-budget", type=int, default=512)
    parser.add_argument("--context-budget", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=3)
    parser.add_argument("--pair-distance", type=int, default=3)
    parser.add_argument("--max-build-pairs", type=int, default=20000)
    parser.add_argument("--max-eval-pairs", type=int, default=10000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--residual-clip", type=float, default=8.0)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--min-label-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260926)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()
    out = Path(args.evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load(args.spacy_model)

    targets, contexts, vocabulary_receipt = select_vocabulary(args, nlp)
    target_index, context_index, unigram, global_probability, target_frequency = build_unigram_fields(
        args, nlp, targets, contexts
    )
    train_states, train_masses, train_identities, train_pair_types = build_pair_states(
        args, nlp, target_index, context_index, unigram, global_probability
    )
    eval_states, eval_identities, eval_labels, eval_unseen, eval_distances, parsed_records = build_eval_states(
        args, nlp, target_index, context_index, unigram, global_probability, train_pair_types
    )
    if len(train_states) < 2 * args.leaves or len(eval_states) == 0:
        raise RuntimeError("insufficient train/eval pair states")

    counts = train_states.double() * train_masses.double()[:, None]
    order = torch.arange(len(train_states))
    tree = FallingTree(train_states, counts, order, args.leaves, args.channel_alpha,
                       args.beta, 0.0, "hard", args.seed_tokens, args.split_iters)
    initial_routes = tree.route(eval_states.double())
    initial_prototypes = tree.leaf_prototypes().clone()
    initial_root = tree.prototype(0).clone()
    initial_hard = initial_routes.argmax(1)
    tree.finish()
    final_routes = tree.route(eval_states.double())
    final_routes_repeat = tree.route(eval_states.double())
    final_prototypes = tree.leaf_prototypes()
    final_hard = final_routes.argmax(1)

    label_eligible = torch.tensor([label is not None for label in eval_labels])
    initial_syntax, syntax_rows = syntax_metrics(initial_hard, eval_labels, label_eligible, args.min_label_count)
    final_syntax, _ = syntax_metrics(final_hard, eval_labels, label_eligible, args.min_label_count)
    unseen_syntax, unseen_rows = syntax_metrics(final_hard, eval_labels, label_eligible & eval_unseen,
                                                args.min_label_count)
    pair_frequency = Counter(train_identities)
    rank = {pair: index * args.leaves // max(1, len(eval_identities)) for index, pair in enumerate(
        sorted(eval_identities, key=lambda pair: pair_frequency[pair]))}
    controls = route_controls(eval_identities, [rank[pair] for pair in eval_identities], args.leaves, args.seed + 1)
    control_metrics = {}
    selected_labels = [eval_labels[index] for index in syntax_rows]
    for name, assignment in controls.items():
        selected = assignment[syntax_rows]
        control_metrics[name] = {"nmi": nmi(selected, selected_labels), "purity": purity(selected, selected_labels)}

    occupancy = torch.bincount(final_hard, minlength=args.leaves).double()
    used = occupancy[occupancy > 0]
    occupancy_entropy = float((-(used / used.sum()) * (used / used.sum()).log()).sum() / math.log(args.leaves))
    route_change = float((initial_hard != final_hard).double().mean().item())
    root_drift = float(js(initial_root, tree.prototype(0)).item())
    prototype_drift = float(js(initial_prototypes, final_prototypes).mean().item())

    leaf_examples = {}
    for leaf in range(args.leaves):
        rows = [index for index in syntax_rows if int(final_hard[index]) == leaf]
        label_counts = Counter(eval_labels[index] for index in rows)
        leaf_examples[str(leaf)] = {
            "pair_count": int((final_hard == leaf).sum()),
            "syntax_pair_count": len(rows),
            "labels": label_counts.most_common(8),
            "examples": [{"pair": list(eval_identities[index]), "label": eval_labels[index],
                          "distance": int(eval_distances[index])} for index in rows[:12]],
        }

    finite = bool(torch.isfinite(final_routes).all() and torch.isfinite(final_prototypes).all())
    mechanism_gates = {
        "finite": finite,
        "all_requested_updates": len(train_states) == args.max_build_pairs,
        "leaf_utilization_ge_0_50": float((occupancy > 0).double().mean()) >= 0.5,
        "frozen_reread_exact": bool(torch.equal(final_routes, final_routes_repeat)),
    }
    strongest_control_nmi = max(value["nmi"] for value in control_metrics.values()) if control_metrics else 0.0
    relation_gates = {
        "enough_labeled_rows": final_syntax["rows"] >= 100,
        "final_nmi_gt_initial": final_syntax["nmi"] > initial_syntax["nmi"],
        "final_nmi_gt_all_controls": final_syntax["nmi"] > strongest_control_nmi,
    }
    summary = {
        "claim": "S1-PAIR-RELATION-BACKGROUND-P03-C01",
        "boundary": "Fixed-rule online relation-background formation; dependency labels are sealed audit only. No decoder or generation claim.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "corpus_size_bytes": Path(args.corpus).stat().st_size,
            "spacy_version": spacy.__version__,
            "spacy_model": args.spacy_model,
            "vocabulary": vocabulary_receipt,
            "targets": len(targets),
            "contexts": len(contexts),
            "build_pair_occurrences": len(train_states),
            "build_pair_types": len(train_pair_types),
            "eval_pair_occurrences": len(eval_states),
            "eval_parsed_records": parsed_records,
        },
        "background": {
            "initial_reconstruction_ce": reconstruction_ce(eval_states, initial_routes, initial_prototypes),
            "final_reconstruction_ce": reconstruction_ce(eval_states, final_routes, final_prototypes),
            "root_js_drift": root_drift,
            "mean_leaf_prototype_js_drift": prototype_drift,
            "hard_route_change_rate": route_change,
            "leaf_used": int((occupancy > 0).sum()),
            "leaf_utilization": float((occupancy > 0).double().mean()),
            "occupancy_entropy": occupancy_entropy,
            "root_mass": float(tree.mass[0]),
        },
        "syntax_audit": {
            "initial": initial_syntax,
            "final": final_syntax,
            "unseen_exact_pair_final": unseen_syntax,
            "controls": control_metrics,
        },
        "gates": {"mechanism": mechanism_gates, "relation": relation_gates},
        "mechanism_supported": all(mechanism_gates.values()),
        "relation_supported": all(relation_gates.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "leaf_examples.json", leaf_examples)
    write_json(out / "target_vocabulary.json", {"targets": targets, "contexts": contexts})
    files = [out / "summary.json", out / "leaf_examples.json", out / "target_vocabulary.json"]
    (out / "SHA256SUMS").write_text("".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
