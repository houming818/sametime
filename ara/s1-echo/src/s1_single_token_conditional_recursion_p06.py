#!/usr/bin/env python3
"""Audit 2->3 conditional structure from a stream of individually falling tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import spacy

from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, surface_tokens, write_json


CLAIM = "S1-SINGLE-TOKEN-CONDITIONAL-RECURSION-P06-C01"


def split_for_line(line_index: int, modulo: int) -> str:
    residue = line_index % modulo
    if residue == 0:
        return "test"
    if residue == 1:
        return "dev"
    return "train"


def collect_documents(args, tokenizer):
    limits = {"train": args.train_records, "dev": args.dev_records, "test": args.test_records}
    documents = {name: [] for name in limits}
    identities = {name: [] for name in limits}
    with open(args.corpus, "r", encoding="utf-8", errors="replace") as handle:
        for line_index, line in enumerate(handle):
            split = split_for_line(line_index, args.split_mod)
            if len(documents[split]) >= limits[split]:
                if all(len(documents[name]) >= limits[name] for name in limits):
                    break
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            tokens = surface_tokens(tokenizer.make_doc(text[:args.max_chars]))
            if not tokens:
                continue
            documents[split].append(tokens)
            identities[split].append(line_index)
    if any(len(documents[name]) < limits[name] for name in limits):
        raise RuntimeError({name: len(documents[name]) for name in limits})
    receipts = {}
    for name in limits:
        payload = json.dumps(identities[name], separators=(",", ":")).encode("ascii")
        receipts[name] = {
            "documents": len(documents[name]),
            "source_line_sha256": hashlib.sha256(payload).hexdigest(),
            "tokens": sum(len(row) for row in documents[name]),
        }
    return documents, receipts


def select_vocabulary(train_documents: Sequence[Sequence[str]], budget: int):
    frequency = Counter(token for document in train_documents for token in document)
    tokens = [token for token, _count in frequency.most_common(budget)]
    return tokens, {token: index for index, token in enumerate(tokens)}, frequency


def encoded_runs(document: Sequence[str], token_index: Dict[str, int]) -> Iterable[List[int]]:
    run = []
    for token in document:
        token_id = token_index.get(token)
        if token_id is None:
            if run:
                yield run
                run = []
            continue
        run.append(token_id)
    if run:
        yield run


def build_counts(documents, token_index, vocab_size):
    unigram = np.zeros(vocab_size, dtype=np.int64)
    bigram = Counter()
    bigram_context = Counter()
    trigram = Counter()
    trigram_context = Counter()
    events = 0
    for document in documents:
        for run in encoded_runs(document, token_index):
            history = deque(maxlen=2)
            for current in run:
                unigram[current] += 1
                if len(history) >= 1:
                    previous = history[-1]
                    bigram[(previous, current)] += 1
                    bigram_context[previous] += 1
                if len(history) == 2:
                    first, second = history[0], history[1]
                    trigram[(first, second, current)] += 1
                    trigram_context[(first, second)] += 1
                    events += 1
                history.append(current)
    return {
        "unigram": unigram,
        "bigram": bigram,
        "bigram_context": bigram_context,
        "trigram": trigram,
        "trigram_context": trigram_context,
        "trigram_events": events,
    }


def collect_events(documents, token_index, max_events: int):
    events = []
    document_ids = []
    for document_id, document in enumerate(documents):
        for run in encoded_runs(document, token_index):
            history = deque(maxlen=2)
            for current in run:
                if len(history) == 2:
                    events.append((history[0], history[1], current))
                    document_ids.append(document_id)
                    if len(events) >= max_events:
                        return events, document_ids
                history.append(current)
    return events, document_ids


class BackoffModel:
    def __init__(self, counts, alpha: float):
        self.counts = counts
        self.alpha = alpha
        self.vocab = len(counts["unigram"])
        total = int(counts["unigram"].sum())
        self.p1 = (counts["unigram"].astype(np.float64) + alpha) / (
            total + alpha * self.vocab
        )
        self.bigram_rows = defaultdict(list)
        for (left, right), count in counts["bigram"].items():
            self.bigram_rows[left].append((right, count))
        self.trigram_rows = defaultdict(list)
        for (first, second, current), count in counts["trigram"].items():
            self.trigram_rows[(first, second)].append((current, count))

    def p2(self, b: int, c: int, tau2: float) -> float:
        context = self.counts["bigram_context"][b]
        if context == 0:
            return float(self.p1[c])
        weight = context / (context + tau2)
        mle = self.counts["bigram"][(b, c)] / context
        return weight * mle + (1.0 - weight) * float(self.p1[c])

    def p3(self, a: int, b: int, c: int, tau2: float, tau3: float) -> float:
        backoff = self.p2(b, c, tau2)
        context = self.counts["trigram_context"][(a, b)]
        if context == 0:
            return backoff
        weight = context / (context + tau3)
        mle = self.counts["trigram"][(a, b, c)] / context
        return weight * mle + (1.0 - weight) * backoff

    def vector2(self, b: int, tau2: float) -> np.ndarray:
        context = self.counts["bigram_context"][b]
        if context == 0:
            return self.p1.copy()
        weight = context / (context + tau2)
        output = (1.0 - weight) * self.p1.copy()
        for right, count in self.bigram_rows[b]:
            output[right] += weight * count / context
        return output

    def vector3(self, a: int, b: int, tau2: float, tau3: float) -> np.ndarray:
        output = self.vector2(b, tau2)
        context = self.counts["trigram_context"][(a, b)]
        if context == 0:
            return output
        weight = context / (context + tau3)
        output *= 1.0 - weight
        for current, count in self.trigram_rows[(a, b)]:
            output[current] += weight * count / context
        return output


def event_losses(model, events, tau2, tau3, shuffled_first=None):
    losses = {"unigram": [], "bigram": [], "trigram": [], "shuffled_first": []}
    for index, (a, b, c) in enumerate(events):
        losses["unigram"].append(-math.log(max(float(model.p1[c]), 1e-300)))
        losses["bigram"].append(-math.log(max(model.p2(b, c, tau2), 1e-300)))
        losses["trigram"].append(-math.log(max(model.p3(a, b, c, tau2, tau3), 1e-300)))
        if shuffled_first is not None:
            losses["shuffled_first"].append(-math.log(max(
                model.p3(shuffled_first[index], b, c, tau2, tau3), 1e-300,
            )))
    return {name: np.asarray(values, dtype=np.float64) for name, values in losses.items() if values}


def tune_tau(model, events, grid):
    tau2_rows = []
    for tau2 in grid:
        losses = [-math.log(max(model.p2(b, c, tau2), 1e-300)) for _a, b, c in events]
        tau2_rows.append({"tau": tau2, "nll": statistics.fmean(losses)})
    best2 = min(tau2_rows, key=lambda row: row["nll"])["tau"]
    tau3_rows = []
    for tau3 in grid:
        losses = [-math.log(max(model.p3(a, b, c, best2, tau3), 1e-300)) for a, b, c in events]
        tau3_rows.append({"tau": tau3, "nll": statistics.fmean(losses)})
    best3 = min(tau3_rows, key=lambda row: row["nll"])["tau"]
    return float(best2), float(best3), {"tau2": tau2_rows, "tau3": tau3_rows}


def bootstrap_gain(bigram_losses, trigram_losses, samples, seed):
    gain = bigram_losses - trigram_losses
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        rows = rng.integers(0, len(gain), len(gain))
        means[index] = gain[rows].mean()
    return {
        "mean": float(gain.mean()),
        "p2_5": float(np.quantile(means, 0.025)),
        "p50": float(np.quantile(means, 0.5)),
        "p97_5": float(np.quantile(means, 0.975)),
        "samples": samples,
    }


def accuracy_audit(model, events, tau2, tau3, limit):
    selected = events[:limit]
    bigram_correct = trigram_correct = 0
    corrections = []
    regressions = []
    for a, b, c in selected:
        pred2 = int(model.vector2(b, tau2).argmax())
        pred3 = int(model.vector3(a, b, tau2, tau3).argmax())
        bigram_correct += int(pred2 == c)
        trigram_correct += int(pred3 == c)
        if pred2 != c and pred3 == c and len(corrections) < 30:
            corrections.append((a, b, c, pred2, pred3))
        if pred2 == c and pred3 != c and len(regressions) < 30:
            regressions.append((a, b, c, pred2, pred3))
    return {
        "events": len(selected),
        "bigram_top1": bigram_correct / max(1, len(selected)),
        "trigram_top1": trigram_correct / max(1, len(selected)),
        "corrections": corrections,
        "regressions": regressions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--train-records", type=int, default=1200)
    parser.add_argument("--dev-records", type=int, default=160)
    parser.add_argument("--test-records", type=int, default=160)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-dev-events", type=int, default=30000)
    parser.add_argument("--max-test-events", type=int, default=30000)
    parser.add_argument("--accuracy-events", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--tau-grid", default="0.1,0.3,1,3,10,30,100")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260928)
    args = parser.parse_args()

    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load(args.spacy_model)
    documents, split_receipts = collect_documents(args, nlp)
    vocabulary, token_index, train_frequency = select_vocabulary(
        documents["train"], args.vocab_size,
    )
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    dev_events, _dev_documents = collect_events(
        documents["dev"], token_index, args.max_dev_events,
    )
    test_events, test_document_ids = collect_events(
        documents["test"], token_index, args.max_test_events,
    )
    if len(test_events) < 1000 or len(dev_events) < 500:
        raise RuntimeError(f"insufficient events dev={len(dev_events)} test={len(test_events)}")
    model = BackoffModel(counts, args.alpha)
    grid = [float(value) for value in args.tau_grid.split(",")]
    tau2, tau3, tuning = tune_tau(model, dev_events, grid)

    rng = random.Random(args.seed + 17)
    shuffled_first = [event[0] for event in test_events]
    rng.shuffle(shuffled_first)
    losses = event_losses(model, test_events, tau2, tau3, shuffled_first)
    nll = {name: float(values.mean()) for name, values in losses.items()}
    perplexity = {name: float(math.exp(min(50.0, value))) for name, value in nll.items()}
    bootstrap = bootstrap_gain(losses["bigram"], losses["trigram"], args.bootstrap, args.seed + 29)
    accuracy = accuracy_audit(model, test_events, tau2, tau3, args.accuracy_events)
    seen_history = np.asarray([
        counts["trigram_context"][(a, b)] > 0 for a, b, _c in test_events
    ], dtype=bool)
    seen_exact = np.asarray([
        counts["trigram"][(a, b, c)] > 0 for a, b, c in test_events
    ], dtype=bool)

    def partition(mask):
        if not mask.any():
            return {"events": 0}
        return {
            "events": int(mask.sum()),
            "bigram_nll": float(losses["bigram"][mask].mean()),
            "trigram_nll": float(losses["trigram"][mask].mean()),
            "gain": float((losses["bigram"][mask] - losses["trigram"][mask]).mean()),
        }

    gain23 = nll["bigram"] - nll["trigram"]
    aligned_vs_shuffle = nll["shuffled_first"] - nll["trigram"]
    gates = {
        "P0_contract": bool(
            len(test_events) >= 1000
            and len(set(split_receipts[name]["source_line_sha256"] for name in split_receipts)) == 3
            and all(math.isfinite(value) for value in nll.values())
        ),
        "P1_bigram_gain_ge_0_01": nll["unigram"] - nll["bigram"] >= 0.01,
        "P2_trigram_gain_ge_0_01": gain23 >= 0.01,
        "P3_aligned_beats_shuffled_ge_0_005": aligned_vs_shuffle >= 0.005,
        "P4_bootstrap_positive": bootstrap["p2_5"] > 0.0,
        "P5_top1_not_lower": accuracy["trigram_top1"] >= accuracy["bigram_top1"],
    }
    names = vocabulary
    samples = {
        "corrections": [
            {"context": [names[a], names[b]], "gold": names[c],
             "bigram": names[p2], "trigram": names[p3]}
            for a, b, c, p2, p3 in accuracy["corrections"]
        ],
        "regressions": [
            {"context": [names[a], names[b]], "gold": names[c],
             "bigram": names[p2], "trigram": names[p3]}
            for a, b, c, p2, p3 in accuracy["regressions"]
        ],
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "boundary": "Tokens fall individually; explicit n-gram count tensors are an existence ruler, not the final TreeHeap storage.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": split_receipts,
            "vocabulary_size": len(vocabulary),
            "top_train_tokens": train_frequency.most_common(20),
            "train_trigram_events": counts["trigram_events"],
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "test_document_ids_sha256": hashlib.sha256(json.dumps(
                test_document_ids, separators=(",", ":"),
            ).encode("ascii")).hexdigest(),
        },
        "selected": {"tau2": tau2, "tau3": tau3},
        "tuning": tuning,
        "test": {
            "nll": nll,
            "perplexity": perplexity,
            "unigram_to_bigram_gain": nll["unigram"] - nll["bigram"],
            "bigram_to_trigram_gain": gain23,
            "aligned_trigram_vs_shuffled_gain": aligned_vs_shuffle,
            "bootstrap_bigram_minus_trigram": bootstrap,
            "accuracy": {key: value for key, value in accuracy.items()
                         if key not in ("corrections", "regressions")},
            "partitions": {
                "seen_history": partition(seen_history),
                "unseen_history": partition(~seen_history),
                "seen_exact_trigram": partition(seen_exact),
                "unseen_exact_trigram": partition(~seen_exact),
            },
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "samples.json", samples)
    write_json(output / "vocabulary.json", {"tokens": vocabulary})
    files = [output / "summary.json", output / "samples.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
