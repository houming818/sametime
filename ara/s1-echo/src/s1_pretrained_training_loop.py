"""Deterministic, resumable fixed-update training primitive; not a launch contract."""
import time
import torch
import torch.nn.functional as F

from s1_pretrained_checkpoint import save_checkpoint


def train_updates(model, optimizer, train_windows, mode, start_step, end_step,
                  batch_size, seed, checkpoint_path, metadata, health_check,
                  checkpoint_every=1000, elapsed_seconds=0.0):
    if start_step < 0 or end_step < start_step or batch_size <= 0:
        raise ValueError("invalid training interval")
    device = next(model.parameters()).device
    start_time = time.monotonic()
    generator = torch.Generator().manual_seed(seed)
    indices = torch.arange(len(train_windows))
    for step in range(start_step, end_step):
        # Per-step seed makes batches independent of restart timing.
        generator.manual_seed(seed + step)
        batch_indices = indices[torch.randint(len(indices), (batch_size,), generator=generator)]
        batch = train_windows[batch_indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :8], mode), batch[:, 8])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("nonfinite gradient")
        optimizer.step()
        if (step + 1) % checkpoint_every == 0 or step + 1 == end_step:
            health_check()
            save_checkpoint(checkpoint_path, model, optimizer, step + 1, step + 1,
                            elapsed_seconds + time.monotonic() - start_time, metadata)
