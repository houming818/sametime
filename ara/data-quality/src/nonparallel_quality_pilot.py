#!/usr/bin/env python3
"""Task-specific shadow scoring for mono, QA and medical corpus families."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path("/home/nio/datasets/pretrain/Chinese-Train-Datasets")
CJK = re.compile(r"[\u3400-\u9fff]")
URL = re.compile(r"(?:https?://|www\.|(?:QQ|微信|电话)\s*[:：]?\s*\d+)", re.I)
MOJIBAKE = ("�", "锟斤拷", "Ã", "Â", "æ", "å")


def json_lines(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def news_rows() -> Iterator[tuple[str, str, str, str]]:
    news = ROOT / "new2016zh/news2016zh_train.json"
    for index, row in enumerate(json_lines(news), 1):
        text = str(row.get("content", "")).strip()
        if len(text) >= 80:
            pivot = min(max(32, len(text) // 3), 384)
            yield "news2016zh", str(index), text[:pivot], text[pivot : pivot + 512]


def wiki_rows() -> Iterator[tuple[str, str, str, str]]:
    for path in sorted((ROOT / "wiki_zh").glob("**/wiki_*")):
        if not path.is_file():
            continue
        for index, row in enumerate(json_lines(path), 1):
            text = str(row.get("text", "")).strip()
            if len(text) >= 80:
                pivot = min(max(32, len(text) // 3), 384)
                yield "wiki_zh", f"{path.parent.name}/{path.name}:{index}", text[:pivot], text[pivot : pivot + 512]


def baike_rows() -> Iterator[tuple[str, str, str, str]]:
    baike = ROOT / "baike2018qa/baike_qa_train.json"
    for index, row in enumerate(json_lines(baike), 1):
        left = "\n".join(filter(None, (str(row.get("title", "")).strip(), str(row.get("desc", "")).strip())))
        right = str(row.get("answer", "")).strip()
        if left and right:
            yield "baike2018qa", str(index), left, right



def belle_rows() -> Iterator[tuple[str, str, str, str]]:
    for name in ("Belle_open_source_1M.json", "train_2M_CN.json"):
        path = ROOT / "belle_zh" / name
        for index, row in enumerate(json_lines(path), 1):
            left = "\n".join(filter(None, (str(row.get("instruction", "")).strip(), str(row.get("input", "")).strip())))
            right = str(row.get("output", "")).strip()
            if left and right:
                yield "belle_zh", f"{name}:{index}", left, right



def webtext_rows() -> Iterator[tuple[str, str, str, str]]:
    webtext = ROOT / "webtext2019zh/webtext_zh_train.json"
    for index, row in enumerate(json_lines(webtext), 1):
        left = "\n".join(filter(None, (str(row.get("title", "")).strip(), str(row.get("desc", "")).strip())))
        right = str(row.get("content", "")).strip()
        if left and right:
            yield "webtext2019zh", str(index), left, right


def medical_rows() -> Iterator[tuple[str, str, str, str]]:
    base = ROOT / "Chinese-medical-dialogue-data/Data"
    for path in sorted(base.glob("**/*.csv")):
        with path.open("r", encoding="gb18030", errors="strict", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle), 2):
                left = "\n".join(filter(None, (str(row.get("title", "")).strip(), str(row.get("ask", "")).strip())))
                right = str(row.get("answer", "")).strip()
                if left and right:
                    yield "medical", f"{path.parent.name}/{path.name}:{index}", left, right


def family_sources(family: str):
    return {
        "mono": (("news2016zh", news_rows()), ("wiki_zh", wiki_rows())),
        "qa": (
            ("baike2018qa", baike_rows()),
            ("belle_zh", belle_rows()),
            ("webtext2019zh", webtext_rows()),
        ),
        "medical": (("medical", medical_rows()),),
    }[family]


def balanced_sample(sources, wanted: int, max_scan: int, seed: int):
    rng = random.Random(seed)
    reservoirs: dict[str, list] = {}
    seen = Counter()
    source_count = len(sources)
    base_quota, remainder = divmod(wanted, source_count)
    scan_quota = max_scan // source_count if max_scan else 0
    scanned = 0
    for source_index, (source, rows) in enumerate(sources):
        quota = base_quota + int(source_index < remainder)
        bucket = []
        for row in rows:
            scanned += 1
            seen[source] += 1
            if len(bucket) < quota:
                bucket.append(row)
            else:
                index = rng.randrange(seen[source])
                if index < quota:
                    bucket[index] = row
            if scan_quota and seen[source] >= scan_quota:
                break
        reservoirs[source] = bucket
    sample = [row for source in sorted(reservoirs) for row in reservoirs[source]]
    rng.shuffle(sample)
    return sample[:wanted], scanned, dict(seen)


def shuffled_right(rows, seed: int):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[min(12, int(math.log2(max(1, len(row[3])))))].append(index)
    result = [None] * len(rows)
    for indexes in buckets.values():
        rights = [rows[index][3] for index in indexes]
        if len(rights) > 1:
            shift = rng.randrange(1, len(rights))
            rights = rights[shift:] + rights[:shift]
        for index, right in zip(indexes, rights):
            result[index] = right
    return result


def flags(left: str, right: str) -> dict[str, bool]:
    text = left + "\n" + right
    cjk_ratio = len(CJK.findall(text)) / max(1, len(text))
    bigrams = [text[index : index + 2] for index in range(max(0, len(text) - 1))]
    unique_ratio = len(set(bigrams)) / max(1, len(bigrams))
    return {
        "mojibake": any(mark in text for mark in MOJIBAKE),
        "low_cjk_ratio": cjk_ratio < 0.20,
        "too_short": len(left) < 4 or len(right) < 8,
        "url_or_contact": bool(URL.search(text)),
        "extreme_repetition": len(text) >= 50 and unique_ratio < 0.25,
    }


@torch.inference_mode()
def score_pairs(model, tokenizer, pairs, batch: int, max_length: int, device: str):
    scores = []
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        encoded = tokenizer(
            [row[0] for row in chunk], [row[1] for row in chunk],
            padding=True, truncation=True, max_length=max_length, return_tensors="pt",
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            logits = model(**encoded).logits.reshape(-1)
        scores.extend(torch.sigmoid(logits.float()).cpu().tolist())
    return scores


def auc(positive, negative):
    values = [(value, 1) for value in positive] + [(value, 0) for value in negative]
    values.sort(key=lambda row: row[0])
    rank_sum = 0.0
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[end][0] == values[index][0]:
            end += 1
        rank_sum += ((index + 1 + end) / 2) * sum(label for _, label in values[index:end])
        index = end
    return (rank_sum - len(positive) * (len(positive) + 1) / 2) / max(1, len(positive) * len(negative))


def quantiles(values):
    ordered = sorted(values)
    return {str(q): ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))] for q in (0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1)}


def sha_rows(rows) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(("\t".join(row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("mono", "qa", "medical"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=2_000)
    parser.add_argument("--max-scan", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=15101)
    parser.add_argument("--model", default="/home/nio/models/bge-reranker-v2-m3")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows, scanned, source_counts = balanced_sample(
        family_sources(args.family), args.rows, args.max_scan, args.seed
    )
    if len(rows) != args.rows:
        raise RuntimeError(f"sampled {len(rows)}/{args.rows} rows: {source_counts}")
    controls = shuffled_right(rows, args.seed + 1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, torch_dtype=torch.float16, local_files_only=True,
    ).to(args.device).eval()
    observed = score_pairs(model, tokenizer, [(row[2], row[3]) for row in rows], args.batch, args.max_length, args.device)
    shuffled = score_pairs(model, tokenizer, [(row[2], right) for row, right in zip(rows, controls)], args.batch, args.max_length, args.device)
    records = []
    for row, value, control in zip(rows, observed, shuffled):
        records.append({
            "source": row[0], "row_id": row[1], "left": row[2], "right": row[3],
            "score": value, "shuffle_score": control, "flags": flags(row[2], row[3]),
        })
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    ordered = sorted(records, key=lambda row: row["score"])
    review = ordered[:100] + ordered[len(ordered) // 2 - 25 : len(ordered) // 2 + 25] + ordered[-50:]
    with (args.output / "review.jsonl").open("w", encoding="utf-8") as handle:
        for record in review:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    observed_q, shuffled_q = quantiles(observed), quantiles(shuffled)
    observed_auc = auc(observed, shuffled)
    gate = 0.80 if args.family == "mono" else 0.90
    summary = {
        "claim": f"NIO-{args.family.upper()}-CLEAN-C01",
        "family": args.family, "status": "scorer_smoke",
        "rows": len(rows), "rows_scanned": scanned, "source_counts": source_counts,
        "sample_sha256": sha_rows(rows), "seed": args.seed, "model": args.model,
        "observed_quantiles": observed_q, "shuffle_quantiles": shuffled_q,
        "shuffle_auc": observed_auc,
        "flags": {name: sum(record["flags"][name] for record in records) for name in records[0]["flags"]},
        "gates": {
            "P0_complete_finite": len(observed) == args.rows and len(shuffled) == args.rows and all(math.isfinite(x) for x in observed + shuffled),
            "P1_auc": observed_auc >= gate,
            "P2_median_separation": observed_q["0.5"] > shuffled_q["0.5"],
        },
        "seconds": time.time() - started,
        "warning": "Relation-score smoke only. It does not establish factual correctness or a filtering threshold.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
