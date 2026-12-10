"""Audit SimLex-999 coverage by real-corpus SentencePiece frequency rank."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

import sentencepiece as spm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--simlex", required=True)
    ap.add_argument("--max-lines", type=int, default=200_000)
    args = ap.parse_args()
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    counts: Counter[int] = Counter()
    with open(args.data, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= args.max_lines:
                break
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 2:
                counts.update(token for token in sp.encode(fields[1], out_type=int) if token >= 4)
    ranked = [token for token, _ in counts.most_common()]
    rank = {token: index + 1 for index, token in enumerate(ranked)}
    rows = []
    with open(args.simlex, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ids1 = [token for token in sp.encode(row["word1"], out_type=int) if token >= 4]
            ids2 = [token for token in sp.encode(row["word2"], out_type=int) if token >= 4]
            rows.append(
                {
                    "word1": row["word1"],
                    "word2": row["word2"],
                    "pos": row["POS"],
                    "score": float(row["SimLex999"]),
                    "id1": ids1[0] if len(ids1) == 1 else None,
                    "id2": ids2[0] if len(ids2) == 1 else None,
                    "rank1": rank.get(ids1[0]) if len(ids1) == 1 else None,
                    "rank2": rank.get(ids2[0]) if len(ids2) == 1 else None,
                }
            )
    coverage = {}
    for limit in (512, 1024, 2048, 4096, 8192, 16000, 32000):
        covered = [
            row for row in rows
            if row["rank1"] is not None
            and row["rank2"] is not None
            and row["rank1"] <= limit
            and row["rank2"] <= limit
        ]
        coverage[str(limit)] = {
            "pairs": len(covered),
            "fraction": len(covered) / len(rows),
            "by_pos": {
                pos: sum(row["pos"] == pos for row in covered) for pos in ("N", "V", "A")
            },
        }
    print(json.dumps({"pairs": len(rows), "coverage": coverage}, indent=2))


if __name__ == "__main__":
    main()
