"""Deterministic, resumable fixed-update training primitive; not a launch contract."""
import time
import torch
import torch.nn.functional as F

from s1_pretrained_checkpoint import save_checkpoint


def train_updates(model, optimizer, train_windows, mode, start_step, end_step,
                  batch_size, seed, checkpoint_path, metadata, health_check,
                  checkpoint_every=1000, elapsed_seconds=0.0, progress_callback=None):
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
            if progress_callback is not None:
                progress_callback(step + 1, elapsed_seconds + time.monotonic() - start_time)


def train_for_budget(model, optimizer, train_windows, mode, start_step,
                     batch_size, seed, checkpoint_path, metadata, health_check,
                     budget_seconds, elapsed_seconds=0.0, checkpoint_seconds=900):
    """Run one arm until its allocated training time is used, saving frequently.

    Preparation, validation and inter-arm overhead are outside this arm budget.
    An external coordinator must guard and report the total 72-hour deadline.
    """
    if budget_seconds <= 0 or elapsed_seconds < 0 or batch_size <= 0:
        raise ValueError("invalid time budget")
    device = next(model.parameters()).device
    started = time.monotonic()
    next_checkpoint = checkpoint_seconds
    generator = torch.Generator()
    step = start_step
    health_check()
    while elapsed_seconds + time.monotonic() - started < budget_seconds:
        generator.manual_seed(seed + step)
        batch_indices = torch.randint(len(train_windows), (batch_size,), generator=generator)
        batch = train_windows[batch_indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :8], mode), batch[:, 8])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("nonfinite gradient")
        optimizer.step()
        step += 1
        run_seconds = time.monotonic() - started
        if run_seconds >= next_checkpoint:
            health_check()
            save_checkpoint(checkpoint_path, model, optimizer, step, step,
                            elapsed_seconds + run_seconds, metadata)
            next_checkpoint = run_seconds + checkpoint_seconds
    health_check()
    total_elapsed = elapsed_seconds + time.monotonic() - started
    save_checkpoint(checkpoint_path, model, optimizer, step, step, total_elapsed, metadata)
    return step, total_elapsed
