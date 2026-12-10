"""Post-hoc depth and uncertainty audit for fixed TreeHeap landmarks."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import sentencepiece as spm
import torch

from s1_treeheap_background_landmarks import (
    average_ranks,
    build_counts,
    global_nll,
    iter_english,
    leaf_nll,
    pearson,
)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    return pearson(average_ranks(a), average_ranks(b))


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def interval(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": sum(values) / len(values),
        "p2_5": percentile(values, 0.025),
        "p50": percentile(values, 0.5),
        "p97_5": percentile(values, 0.975),
    }


def corpus_frequency(
    data: str,
    sp: spm.SentencePieceProcessor,
    target_ids: Sequence[int],
    max_lines: int,
    max_sentence_tokens: int,
) -> torch.Tensor:
    counts: Counter[int] = Counter()
    for _index, _raw, text in iter_english(data, max_lines):
        counts.update([i for i in sp.encode(text, out_type=int) if i >= 4][:max_sentence_tokens])
    return torch.tensor([max(1, counts[token]) for token in target_ids], dtype=torch.float64)


def scores_for_rows(
    rows: Sequence[Dict[str, object]], route: torch.Tensor, frequency: torch.Tensor
) -> Dict[str, List[float]]:
    human, tree, freq = [], [], []
    for row in rows:
        i, j = int(row["i"]), int(row["j"])
        human.append(float(row["human"]))
        tree.append(-float(torch.linalg.vector_norm(route[i] - route[j]).item()))
        freq.append(-abs(float(frequency[i].log().item() - frequency[j].log().item())))
    return {"human": human, "tree": tree, "frequency": freq}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-lines", type=int, default=200_000)
    ap.add_argument("--max-sentence-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=19201)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--with-depth-nll", action="store_true")
    args = ap.parse_args()

    evidence = Path(args.evidence_dir)
    state = torch.load(evidence / "landmarks.pt", map_location="cpu", weights_only=False)
    rows = json.loads((evidence / "simlex_rows.json").read_text(encoding="utf-8"))
    route = state["route"].to(torch.float64)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    frequency = corpus_frequency(
        args.data, sp, state["target_ids"], args.max_lines, args.max_sentence_tokens
    )

    generator = torch.Generator(device="cpu").manual_seed(args.seed + 100_000)
    random_route = torch.randint(
        0, 2, route.shape, generator=generator, dtype=torch.int64
    ).to(torch.float64)
    depth_curve = []
    for depth in range(1, route.shape[1] + 1):
        tree_scores = scores_for_rows(rows, route[:, :depth], frequency)
        random_scores = scores_for_rows(rows, random_route[:, :depth], frequency)["tree"]
        human = tree_scores["human"]
        depth_curve.append(
            {
                "depth": depth,
                "tree_rho": spearman(human, tree_scores["tree"]),
                "random_rho": spearman(human, random_scores),
                "frequency_rho": spearman(human, tree_scores["frequency"]),
            }
        )

    full = scores_for_rows(rows, route, frequency)
    random_full = scores_for_rows(rows, random_route, frequency)["tree"]
    rng = random.Random(args.seed + 700_000)
    tree_rho, delta_random, delta_frequency = [], [], []
    for _ in range(args.bootstrap):
        chosen = [rng.randrange(len(rows)) for _ in rows]
        human = [full["human"][i] for i in chosen]
        tr = spearman(human, [full["tree"][i] for i in chosen])
        rr = spearman(human, [random_full[i] for i in chosen])
        fr = spearman(human, [full["frequency"][i] for i in chosen])
        tree_rho.append(tr)
        delta_random.append(tr - rr)
        delta_frequency.append(tr - fr)

    result = {
        "pairs": len(rows),
        "depth_curve": depth_curve,
        "bootstrap_samples": args.bootstrap,
        "bootstrap": {
            "tree_rho": interval(tree_rho),
            "tree_minus_random": interval(delta_random),
            "tree_minus_frequency": interval(delta_frequency),
        },
    }
    if args.with_depth_nll:
        count_cfg = SimpleNamespace(
            data=args.data,
            max_scan_lines=args.max_lines,
            max_sentence_tokens=args.max_sentence_tokens,
            window=4,
            test_mod=10,
        )
        train, test, count_stats = build_counts(
            count_cfg, sp, state["target_ids"], state["context_ids"]
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train, test = train.to(device), test.to(device)
        full_leaf = state["leaf"].to(torch.long).to(device)
        depth_nll = []
        for depth in range(1, route.shape[1] + 1):
            leaf = full_leaf >> (route.shape[1] - depth)
            depth_nll.append(
                {
                    "depth": depth,
                    "tree_nll": leaf_nll(train, test, leaf, 2**depth, 0.05),
                }
            )
        selected = min(depth_nll, key=lambda row: row["tree_nll"])
        result["heldout_depth_selection"] = {
            "count_stats": count_stats,
            "global_nll": global_nll(train, test, 0.05),
            "curve": depth_nll,
            "selected_depth": selected["depth"],
            "selected_nll": selected["tree_nll"],
            "selected_simlex_rho": depth_curve[selected["depth"] - 1]["tree_rho"],
        }
    (evidence / "landmark_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
