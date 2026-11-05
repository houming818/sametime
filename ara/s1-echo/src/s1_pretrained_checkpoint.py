"""Atomic per-arm checkpoint support; task scheduling is intentionally separate."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, optimizer, step, data_cursor, elapsed_seconds, metadata):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "step": step, "data_cursor": data_cursor, "elapsed_seconds": elapsed_seconds,
               "metadata": metadata, "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}
    with open(temporary, "wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def restore_checkpoint(path, model, optimizer, expected_metadata):
    # Only load checkpoints produced by this experiment from trusted storage.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["metadata"] != expected_metadata:
        raise ValueError("checkpoint metadata does not match experiment")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    if payload["cuda_rng"]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG cannot be restored without CUDA")
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    return payload["step"], payload["data_cursor"], payload["elapsed_seconds"]
