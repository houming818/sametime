"""Load a local Marian tokenizer and its frozen input table for ARA preflight."""
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer


def load_frozen_marian_input(snapshot: str):
    root = Path(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    shared = state["model.shared.weight"]
    encoder = state["model.encoder.embed_tokens.weight"]
    if shared.ndim != 2 or shared.shape[0] != len(tokenizer):
        raise ValueError("tokenizer vocabulary and embedding rows differ")
    if not torch.equal(shared, encoder) or not torch.isfinite(shared).all():
        raise ValueError("encoder embedding is inconsistent or nonfinite")
    embedding = nn.Embedding.from_pretrained(shared.detach().clone(), freeze=True)
    return tokenizer, embedding


def verify_freeze_and_gradient(embedding):
    probe = nn.Linear(embedding.embedding_dim, 1)
    loss = probe(embedding(torch.tensor([0, 1, 2]))).sum()
    loss.backward()
    if embedding.weight.requires_grad or embedding.weight.grad is not None:
        raise AssertionError("pretrained input table is not frozen")
    if probe.weight.grad is None or not torch.isfinite(probe.weight.grad).all():
        raise AssertionError("downstream gradient missing or nonfinite")
