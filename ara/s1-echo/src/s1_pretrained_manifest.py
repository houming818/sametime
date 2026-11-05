"""Fingerprint immutable input material and candidate source files."""
import hashlib
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(snapshot, corpus, source_paths):
    root = Path(snapshot)
    model_files = ("config.json", "pytorch_model.bin", "source.spm", "vocab.json", "tokenizer_config.json")
    return {"snapshot": str(root), "model_files": {name: sha256_file(root / name) for name in model_files},
            "corpus": {"path": str(corpus), "sha256": sha256_file(corpus)},
            "source_files": {str(path): sha256_file(path) for path in source_paths}}
