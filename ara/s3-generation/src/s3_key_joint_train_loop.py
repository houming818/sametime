"""Resumable matched-step training for a single joint-transform arm.

Writer: Trinity / Cen-01 (Codex)
This module alone does not launch or define a full experiment.
"""
import time

import torch
from torch.nn import functional as F

from s1_pretrained_checkpoint import save_checkpoint


def train_arm(model, optimizer, embedding, train_pairs, start_step, end_step,
              batch_size, seed, checkpoint_path, metadata, health_check,
              checkpoint_seconds=10800, elapsed_seconds=0.0, progress=None):
    if not (0 <= start_step <= end_step and batch_size > 0 and checkpoint_seconds > 0):
        raise ValueError("invalid training contract")
    if embedding.weight.requires_grad:
        raise ValueError("embedding must be frozen")
    if train_pairs.ndim != 2 or train_pairs.shape[1] != 2 or not len(train_pairs):
        raise ValueError("expected nonempty token pairs")
    device = next(model.parameters()).device
    table = F.normalize(embedding.weight.detach().to(device).float(), dim=-1)
    started = time.monotonic()
    next_save = checkpoint_seconds
    next_health = 60.0
    generator = torch.Generator(device="cpu")
    model.train()
    health_check()
    for step in range(start_step, end_step):
        generator.manual_seed(seed + step)
        indices = torch.randint(len(train_pairs), (batch_size,), generator=generator)
        token_pairs = train_pairs[indices].to(device)
        x = embedding(token_pairs).reshape(batch_size, -1).detach().float()
        optimizer.zero_grad(set_to_none=True)
        recovered = model(x)
        logits = F.normalize(recovered.reshape(-1, embedding.embedding_dim), dim=-1) @ table.T / 0.1
        mse = F.mse_loss(recovered, x)
        echo_ce = F.cross_entropy(logits, token_pairs.reshape(-1))
        loss = mse + echo_ce
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("nonfinite gradient")
        if embedding.weight.grad is not None:
            raise RuntimeError("frozen embedding received a gradient")
        optimizer.step()
        run_seconds = time.monotonic() - started
        if run_seconds >= next_health:
            health_check()
            next_health = run_seconds + 60.0
        if run_seconds >= next_save or step + 1 == end_step:
            health = health_check()
            save_checkpoint(checkpoint_path, model, optimizer, step + 1, step + 1,
                            elapsed_seconds + run_seconds, metadata)
            if progress:
                progress(step + 1, elapsed_seconds + run_seconds, float(mse.detach()),
                         float(echo_ce.detach()), health)
            next_save = run_seconds + checkpoint_seconds
    return end_step, elapsed_seconds + time.monotonic() - started
