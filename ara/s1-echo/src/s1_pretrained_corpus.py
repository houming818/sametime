"""Streaming text-hash partition for tokenizer-aligned source windows."""
import hashlib
import json


def prepare_windows(corpus, tokenizer, limits, width=8):
    samples = {name: [] for name in ("train", "valid", "test")}
    seen = set()
    scanned = 0
    with open(corpus, encoding="utf-8") as stream:
        for line in stream:
            scanned += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue
            text = " ".join(fields[1].split())
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen:
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:8], "big") % 100
            name = "test" if bucket < 10 else "valid" if bucket < 20 else "train"
            if len(samples[name]) >= limits[name]:
                continue
            # Source-tokenizer behavior, including special tokens, is explicit.
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) < width + 1:
                continue
            start = int.from_bytes(digest[8:12], "big") % (len(ids) - width)
            samples[name].append(ids[start:start + width + 1])
            if all(len(samples[key]) >= limits[key] for key in samples):
                break
    if any(len(samples[key]) < limits[key] for key in samples):
        raise ValueError("insufficient unique valid records")
    return samples, scanned


def fingerprint_windows(samples):
    """Identify exact ordered token windows in each immutable split."""
    fingerprints = {}
    for name, windows in samples.items():
        data = json.dumps(windows, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        fingerprints[name] = hashlib.sha256(data).hexdigest()
    return fingerprints


def validate_windows(samples, vocab_size, width=8):
    """Validate token bounds and exact window length before saving or training."""
    for name in ("train", "valid", "test"):
        if name not in samples or not samples[name]:
            raise ValueError(f"missing or empty split: {name}")
        for row in samples[name]:
            if len(row) != width + 1 or any(not isinstance(x, int) or x < 0 or x >= vocab_size for x in row):
                raise ValueError(f"invalid token window in {name}")
