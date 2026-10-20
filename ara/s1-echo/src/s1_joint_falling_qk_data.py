"""Disk-backed, real-corpus A-input / B-target preparation for joint falls."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import unicodedata

import numpy as np
from scipy import sparse
import sentencepiece as spm


BUCKETS = 64
SOURCE_SHA = "299134867398720cc6d407eadd6de4fb237812319d113fbe12071758e79d92c8"
SPM_SHA = "9956eff597852f8c684c4ad23243d15889da6a9b138f8fd025570147324cc731"


def emit(**value):
    print(json.dumps(value, allow_nan=False), flush=True)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mix64(value):
    value = np.asarray(value, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        value ^= value >> np.uint64(30)
        value *= np.uint64(0xbf58476d1ce4e5b9)
        value ^= value >> np.uint64(27)
        value *= np.uint64(0x94d049bb133111eb)
        value ^= value >> np.uint64(31)
    return value


def save_array(directory, name, array):
    np.save(Path(directory) / (name + ".npy"), array, allow_pickle=False)


def tokenize(source, spm_path, out, seed, limit):
    processor = spm.SentencePieceProcessor(model_file=str(spm_path))
    if processor.vocab_size() >= 65536:
        raise ValueError("unit encoding requires vocabulary <65536")
    shards = out / "shards"
    shards.mkdir()
    database = sqlite3.connect(out / "dedup.sqlite")
    database.execute("PRAGMA journal_mode=OFF")
    database.execute("PRAGMA synchronous=OFF")
    database.execute("CREATE TABLE seen (hash BLOB PRIMARY KEY) WITHOUT ROWID")
    pending, pending_lines, pending_groups = [], [], []
    freq = np.zeros(processor.vocab_size(), dtype=np.int64)
    split_rows, rejected = Counter(), Counter()
    split_hash = [hashlib.sha256() for _ in range(4)]
    full_hash = hashlib.sha256()
    accepted, shard_id, source_line = 0, 0, 0

    def flush():
        nonlocal accepted, shard_id
        if not pending:
            return
        sequences = processor.encode(pending, out_type=int, num_threads=8)
        tokens, offsets, lines, groups, a_tokens = [], [0], [], [], []
        for sequence, line, group, text in zip(sequences, pending_lines, pending_groups, pending):
            if len(sequence) < 2 or any(t <= 2 for t in sequence):
                rejected["too_short_or_special"] += 1
                continue
            tokens.extend(sequence)
            offsets.append(len(tokens))
            lines.append(line)
            groups.append(group)
            split_rows[group] += 1
            accepted += 1
            split_hash[group].update(hashlib.sha256(text.encode()).digest())
            if group == 0:
                a_tokens.extend(sequence)
        freq[:] += np.bincount(a_tokens, minlength=len(freq))
        if lines:
            np.savez(shards / ("part_%05d.npz" % shard_id), tokens=np.asarray(tokens, dtype=np.int32),
                     offsets=np.asarray(offsets, dtype=np.int64), lines=np.asarray(lines, dtype=np.uint64),
                     groups=np.asarray(groups, dtype=np.uint8))
            shard_id += 1
        pending.clear()
        pending_lines.clear()
        pending_groups.clear()
        database.commit()

    with open(source, "rb") as handle:
        for source_line, raw in enumerate(handle, 1):
            full_hash.update(raw)
            parts = raw.decode("utf-8").rstrip("\r\n").split("\t")
            if len(parts) != 2:
                rejected["malformed"] += 1
                continue
            text = " ".join(unicodedata.normalize("NFKC", parts[1]).casefold().split())
            digest = hashlib.sha256(text.encode()).digest()
            if not text or database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount == 0:
                rejected["duplicate_or_empty"] += 1
                continue
            split = hashlib.sha256(str(seed).encode() + digest).digest()
            bucket = int.from_bytes(split[:8], "little") % 10
            group = (int.from_bytes(split[8:16], "little") % 2) if bucket < 8 else bucket - 6
            pending.append(text)
            pending_lines.append(source_line)
            pending_groups.append(group)
            if len(pending) >= 2048:
                flush()
                if accepted % 100352 < 2048:
                    emit(event="tokenize", accepted=accepted, source_cursor=source_line)
                if limit and accepted >= limit:
                    break
        flush()
    database.close()
    if not limit and full_hash.hexdigest() != SOURCE_SHA:
        raise RuntimeError("full release SHA-256 mismatch")
    save_array(out, "a_token_frequency", freq)
    return {"accepted": accepted, "source_cursor": source_line, "split_rows": dict(split_rows),
            "rejects": dict(rejected), "split_sha256": [d.hexdigest() for d in split_hash],
            "source_sha256": full_hash.hexdigest(), "partial_source": bool(limit),
            "spm_sha256": sha256(spm_path), "shards": shard_id, "vocab": len(freq)}


def occurrences(shard, group, seed):
    tokens = shard["tokens"]
    offsets, lines = shard["offsets"], shard["lines"]
    lengths = np.diff(offsets)
    positions = np.arange(len(tokens), dtype=np.int64)
    starts = np.repeat(offsets[:-1], lengths)
    ends = np.repeat(offsets[1:], lengths)
    line_ids = np.repeat(lines, lengths)
    mask = np.repeat(shard["groups"] == group, lengths)
    positions, starts, ends, line_ids = (a[mask] for a in (positions, starts, ends, line_ids))
    widths = 1 + (mix64(line_ids ^ (positions - starts).astype(np.uint64) ^ np.uint64(seed)) % 3).astype(np.int64)
    widths = np.minimum(widths, ends - positions)
    keys = ((widths - 1).astype(np.uint64) << np.uint64(48)) | tokens[positions].astype(np.uint64)
    for width in (2, 3):
        selected = widths >= width
        keys[selected] |= tokens[positions[selected] + width - 1].astype(np.uint64) << np.uint64(16 * (width - 1))
    valid = np.minimum(4, positions - starts) + np.minimum(4, ends - positions - widths) > 0
    return tuple(a[valid] for a in (keys, positions, starts, ends, widths, line_ids))


def match_rows(keys, sorted_keys, sort_to_row):
    index = np.searchsorted(sorted_keys, keys)
    valid = index < len(sorted_keys)
    valid[valid] &= sorted_keys[index[valid]] == keys[valid]
    return valid, sort_to_row[index[valid]]


def prepare(source, spm_path, out, seed, contexts=4096, leaves=256, limit=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if sha256(spm_path) != SPM_SHA:
        raise RuntimeError("SPM SHA-256 mismatch")
    if shutil.disk_usage(out).free < 30 * 1024 ** 3:
        raise RuntimeError("at least 30 GiB free required for initial preparation")
    start = time.monotonic()
    meta = tokenize(source, spm_path, out, seed, limit)
    freq = np.load(out / "a_token_frequency.npy")
    ordered = sorted(range(3, len(freq)), key=lambda i: (-int(freq[i]), i))[:contexts - 1]
    context_map = np.full(len(freq), contexts - 1, dtype=np.uint16)
    context_map[ordered] = np.arange(len(ordered), dtype=np.uint16)
    global_counts = np.bincount(context_map, weights=freq, minlength=contexts)
    global_probability = (global_counts + 0.1) / (global_counts.sum() + 0.1 * contexts)
    save_array(out, "context_ids", np.asarray(ordered, dtype=np.int32))
    save_array(out, "context_map", context_map)
    save_array(out, "global_probability", global_probability.astype(np.float32))
    scratch = out / "scratch"
    scratch.mkdir()
    handles = [open(scratch / ("keys_%02d.bin" % i), "wb") for i in range(BUCKETS)]
    shards = sorted((out / "shards").glob("*.npz"))
    for shard_id, path in enumerate(shards):
        with np.load(path) as shard:
            keys = occurrences(shard, 0, seed)[0]
        bucket = mix64(keys) % BUCKETS
        for b, handle in enumerate(handles):
            keys[bucket == b].tofile(handle)
        if shard_id % 50 == 0:
            emit(event="count_units", shard=shard_id, total=len(shards))
    for handle in handles:
        handle.close()
    candidates = []
    for b in range(BUCKETS):
        path = scratch / ("keys_%02d.bin" % b)
        keys, counts = np.unique(np.fromfile(path, dtype=np.uint64), return_counts=True)
        candidates.append(keys[counts >= 8])
        path.unlink()
    candidate_keys = np.sort(np.concatenate(candidates))
    if len(candidate_keys) < 512:
        raise RuntimeError("fewer than 512 recurrent joint units in real A data")
    emit(event="candidate_units", count=len(candidate_keys))
    sort_to_row = np.arange(len(candidate_keys), dtype=np.int64)
    handles = [open(scratch / ("context_%02d.bin" % i), "wb") for i in range(BUCKETS)]
    input_occ = np.zeros(len(candidate_keys), dtype=np.int64)
    for shard_id, path in enumerate(shards):
        with np.load(path) as shard:
            keys, pos, begins, ends, widths, _ = occurrences(shard, 0, seed)
            valid, rows = match_rows(keys, candidate_keys, sort_to_row)
            pos, begins, ends, widths = (a[valid] for a in (pos, begins, ends, widths))
            np.add.at(input_occ, rows, 1)
            for side in ("left", "right"):
                for offset in range(4):
                    nearby = pos - offset - 1 if side == "left" else pos + widths + offset
                    good = (nearby >= begins) & (nearby < ends)
                    code = rows[good].astype(np.uint64) * np.uint64(contexts) + context_map[shard["tokens"][nearby[good]]]
                    bucket = mix64(candidate_keys[rows[good]]) % BUCKETS
                    for b, handle in enumerate(handles):
                        code[bucket == b].tofile(handle)
        if shard_id % 50 == 0:
            emit(event="input_contexts", shard=shard_id, total=len(shards))
    for handle in handles:
        handle.close()
    code_parts, count_parts = [], []
    for b in range(BUCKETS):
        path = scratch / ("context_%02d.bin" % b)
        codes, counts = np.unique(np.fromfile(path, dtype=np.uint64), return_counts=True)
        code_parts.append(codes)
        count_parts.append(counts.astype(np.float32))
        path.unlink()
    codes, values = np.concatenate(code_parts), np.concatenate(count_parts)
    matrix = sparse.coo_matrix((values, ((codes // contexts).astype(np.int64), (codes % contexts).astype(np.int32))),
                              shape=(len(candidate_keys), contexts)).tocsr()
    del codes, values, code_parts, count_parts
    mass = np.asarray(matrix.sum(1)).ravel()
    keep = mass >= 16
    matrix, candidate_keys, input_occ = matrix[keep], candidate_keys[keep], input_occ[keep]
    save_array(out, "unit_keys", candidate_keys)
    save_array(out, "unit_occurrences", input_occ)
    save_array(out, "input_mass", np.asarray(matrix.sum(1)).ravel())
    save_array(out, "csr_indptr", matrix.indptr)
    save_array(out, "csr_indices", matrix.indices)
    save_array(out, "csr_data", matrix.data)
    init = np.zeros((leaves, contexts), dtype=np.float64)
    unit_buckets = mix64(candidate_keys) % leaves
    for leaf in range(leaves):
        init[leaf] = np.asarray(matrix[unit_buckets == leaf].sum(0)).ravel()
    empty = init.sum(1) == 0
    rng = np.random.default_rng(seed)
    init[empty] = global_probability * np.exp(rng.normal(0, 0.01, (int(empty.sum()), contexts)))
    init += 0.1
    init /= init.sum(1, keepdims=True)
    save_array(out, "initial_background", init.astype(np.float32))
    del matrix, init
    sort_to_row = np.arange(len(candidate_keys), dtype=np.int64)
    coverage = {}
    b_frequency = np.zeros(contexts, dtype=np.int64)
    for group, name in ((1, "train"), (2, "valid"), (3, "test")):
        seen, retained = 0, 0
        widths_count = Counter()
        with open(out / (name + "_rows.bin"), "wb") as row_file, open(out / (name + "_targets.bin"), "wb") as target_file, open(out / (name + "_lines.bin"), "wb") as line_file:
            for shard_id, path in enumerate(shards):
                with np.load(path) as shard:
                    keys, pos, begins, ends, widths, lines = occurrences(shard, group, seed)
                    seen += len(keys)
                    valid, rows = match_rows(keys, candidate_keys, sort_to_row)
                    pos, begins, ends, widths, lines = (a[valid] for a in (pos, begins, ends, widths, lines))
                    left = np.minimum(4, pos - begins)
                    right = np.minimum(4, ends - pos - widths)
                    choice = (mix64(lines ^ pos.astype(np.uint64) ^ np.uint64(seed + 1)) % (left + right).astype(np.uint64)).astype(np.int64)
                    nearby = np.where(choice < left, pos - left + choice, pos + widths + choice - left)
                    target = context_map[shard["tokens"][nearby]]
                    if group == 1:
                        b_frequency += np.bincount(target, minlength=contexts)
                    rows.astype(np.uint32).tofile(row_file)
                    target.astype(np.uint16).tofile(target_file)
                    lines.astype(np.uint64).tofile(line_file)
                    retained += len(rows)
                    widths_count.update(widths.tolist())
                if shard_id % 100 == 0:
                    emit(event="target_events", split=name, shard=shard_id, retained=retained)
        if retained < 1024:
            raise RuntimeError("insufficient covered events: " + name)
        coverage[name] = {"observed": seen, "covered": retained, "coverage": retained / max(seen, 1), "widths": dict(widths_count)}
    b_probability = (b_frequency + 0.1) / (b_frequency.sum() + contexts * 0.1)
    save_array(out, "train_global_probability", b_probability.astype(np.float32))
    meta.update({"seed": seed, "contexts": contexts, "leaves": leaves, "units": len(candidate_keys),
                 "spm_path": str(spm_path), "source_path": str(source),
                 "nnz_input": int(len(np.load(out / "csr_data.npy", mmap_mode="r"))), "coverage": coverage,
                 "empty_initial_regions": int(empty.sum()), "other_mass_A": float(global_counts[-1] / max(global_counts.sum(), 1)),
                 "seconds": time.monotonic() - start, "sampling": "one deterministic 1/2/3-token span and one external target per position"})
    write_json(out / "data_audit.json", meta)
    paths = sorted(p for p in out.iterdir() if p.suffix in (".npy", ".bin", ".json"))
    (out / "SHA256SUMS").write_text("".join(sha256(p) + "  " + p.name + "\n" for p in paths), encoding="utf-8")
    write_json(out / "READY.json", {"manifest_sha256": sha256(out / "SHA256SUMS"), "units": len(candidate_keys)})
    emit(event="data_ready", **meta)
    return meta


class PreparedData:
    def __init__(self, directory):
        self.directory = Path(directory)
        if not (self.directory / "READY.json").exists():
            raise RuntimeError("prepared data is incomplete")
        audit = json.loads((self.directory / "data_audit.json").read_text())
        self.audit, self.contexts, self.units = audit, audit["contexts"], audit["units"]
        self.keys = np.load(self.directory / "unit_keys.npy", mmap_mode="r")
        self.mass = np.load(self.directory / "input_mass.npy", mmap_mode="r")
        self.prior = np.load(self.directory / "global_probability.npy")
        self.target_prior = np.load(self.directory / "train_global_probability.npy")
        self.context_ids = np.load(self.directory / "context_ids.npy")
        self.processor = spm.SentencePieceProcessor(model_file=audit["spm_path"])
        self.matrix = sparse.csr_matrix((np.load(self.directory / "csr_data.npy", mmap_mode="r"),
                                        np.load(self.directory / "csr_indices.npy", mmap_mode="r"),
                                        np.load(self.directory / "csr_indptr.npy", mmap_mode="r")),
                                       shape=(self.units, self.contexts), copy=False)
        self.initial = np.load(self.directory / "initial_background.npy")
        self.streams = {}
        for split in ("train", "valid", "test"):
            self.streams[split] = tuple(np.memmap(self.directory / (split + suffix + ".bin"), mode="r", dtype=dtype)
                                       for suffix, dtype in (("_rows", np.uint32), ("_targets", np.uint16), ("_lines", np.uint64)))

    def input(self, rows):
        # One global-prior pseudo-observation; input statistics remain fixed.
        return (self.matrix[rows].toarray().astype(np.float32) + self.prior) / (self.mass[rows, None] + 1)

    def batch(self, split, indices):
        rows, targets, lines = (a[indices] for a in self.streams[split])
        return self.input(rows), targets.astype(np.int64), (mix64(self.keys[rows]) % self.initial.shape[0]).astype(np.int64), rows, lines

    def unit_text(self, row):
        key = int(self.keys[row])
        width = 1 + (key >> 48)
        return self.processor.decode([(key >> (16 * i)) & 65535 for i in range(width)])

    def context_text(self, index):
        return "<OTHER>" if index == self.contexts - 1 else self.processor.id_to_piece(int(self.context_ids[index]))
