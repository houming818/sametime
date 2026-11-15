"""GPU interrupt-resume verification for the key-joint transform.

Writer: Flash-01, 2026-11-15
Conditions are registered in logic/key_conditioned_joint_gpu_verify.config.json
before any run. This is one of three short bounded verifications and is not the
ten-day contract.

Phases:
  baseline  train 0 -> steps uninterrupted, save baseline.pt
  segment   run as a real subprocess: train with frequent periodic checkpoints,
            the parent SIGKILLs it mid-run so the exit is abnormal
  resume    restore that checkpoint and continue to steps, save resumed.pt
  compare   baseline vs resumed on a fixed probe slice, report max_abs_diff
  all       run every phase in one job, with segment as the subprocess

The pass condition is max_abs_diff == 0. train_arm seeds its batch generator
with seed + step, so both runs draw identical batches; the optimizer state must
come from the checkpoint for the resumed run to match.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_gpu_health import read_health
from s1_pretrained_checkpoint import restore_checkpoint
from s1_pretrained_manifest import sha256_file
from s3_key_joint_core import JointEchoModel
from s3_key_joint_train_loop import train_arm
from s3_key_joint_medium_gate import build_splits, make_x

PROBE_RECORDS = 256
SEGMENT_FIRST_SAVE_WAIT = 120.0
SEGMENT_SETTLE_SECONDS = 3.0


def load_context(args):
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg["status"] != "registered_before_run":
        raise ValueError(f"config status is {cfg['status']}, expected registered_before_run")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    health = read_health()
    if abs(health["power_limit_w"] - cfg["safety"]["gpu_power_limit_w"]) > 0.1:
        raise RuntimeError("GPU power limit does not match the registered contract")
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    embedding = embedding.cuda().eval()
    if embedding.weight.requires_grad:
        raise ValueError("embedding must be frozen")
    splits, split_hashes, prior_hex, scanned = build_splits(cfg, tokenizer, args.corpus)
    return cfg, embedding, splits, {"split_hashes": split_hashes,
                                   "prior_digests": len(prior_hex),
                                   "scanned": scanned,
                                   "health_start": health}


def make_model(cfg, device):
    spec = cfg["verifications"]["interrupt_resume"]
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    model = JointEchoModel(spec["arm"], cfg["tokenizer_embedding"]["embedding_dim"],
                           cfg["tokenizer_embedding"]["key_count"], seed).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    return model, optimizer


def metadata_of(cfg):
    spec = cfg["verifications"]["interrupt_resume"]
    return {"arm": spec["arm"], "seed": cfg["training"]["seed"],
            "steps": spec["steps"], "verification": "interrupt_resume"}


def run_training(cfg, embedding, splits, checkpoint, start, end, elapsed=0.0, progress=None,
                 checkpoint_seconds=None):
    train_cfg = cfg["training"]
    model, optimizer = make_model(cfg, "cuda")
    train_arm(model, optimizer, embedding, splits["train"], start, end,
              train_cfg["batch_size"],
              train_cfg["seed"] + train_cfg["batch_seed_offset"],
              checkpoint, metadata_of(cfg), read_health,
              checkpoint_seconds=checkpoint_seconds or train_cfg["checkpoint_seconds"],
              elapsed_seconds=elapsed, progress=progress)
    return model, optimizer


def probe(model, embedding, splits):
    x = make_x(embedding, splits["test"][:PROBE_RECORDS], "cuda")
    model.eval()
    with torch.no_grad():
        out = model(x)
    model.train()
    return out


def phase_baseline(cfg, embedding, splits, args):
    checkpoint = Path(args.out) / "baseline.pt"
    run_training(cfg, embedding, splits, checkpoint, 0,
                 cfg["verifications"]["interrupt_resume"]["steps"])
    return {"phase": "baseline", "checkpoint": str(checkpoint)}


def phase_segment(cfg, embedding, splits, args):
    """Child process: write periodic checkpoints, then die by SIGKILL."""
    checkpoint = Path(args.out) / "segment.pt"
    # Frequent saves are what make a mid-run kill possible: with the normal
    # 1800s cadence the only save lands on end_step, so the parent would be
    # killing a run that already finished (taskd 727 failed exactly that way).
    run_training(cfg, embedding, splits, checkpoint, 0,
                 cfg["verifications"]["interrupt_resume"]["steps"],
                 checkpoint_seconds=cfg["verifications"]["interrupt_resume"]
                                   ["segment_checkpoint_seconds"],
                 progress=None)
    # Only reached if the parent never killed us; still end abnormally.
    os.kill(os.getpid(), signal.SIGKILL)


def phase_resume(cfg, embedding, splits, args):
    segment = Path(args.out) / "segment.pt"
    if not segment.exists():
        raise FileNotFoundError("segment.pt missing; interruption produced no checkpoint")
    model, optimizer = make_model(cfg, "cuda")
    step, cursor, elapsed = restore_checkpoint(segment, model, optimizer, metadata_of(cfg))
    if not (0 < step < cfg["verifications"]["interrupt_resume"]["steps"]):
        raise RuntimeError(f"interrupted at step {step}, expected strictly inside the run")
    resumed = Path(args.out) / "resumed.pt"
    train_arm(model, optimizer, embedding, splits["train"], step,
              cfg["verifications"]["interrupt_resume"]["steps"],
              cfg["training"]["batch_size"],
              cfg["training"]["seed"] + cfg["training"]["batch_seed_offset"],
              resumed, metadata_of(cfg), read_health,
              checkpoint_seconds=cfg["training"]["checkpoint_seconds"],
              elapsed_seconds=elapsed)
    return {"phase": "resume", "restored_step": step, "checkpoint": str(resumed)}


def _load_probe(checkpoint, cfg, embedding, splits):
    model, optimizer = make_model(cfg, "cuda")
    step, cursor, _ = restore_checkpoint(checkpoint, model, optimizer, metadata_of(cfg))
    return probe(model, embedding, splits), step


def phase_compare(cfg, embedding, splits, args):
    baseline = Path(args.out) / "baseline.pt"
    resumed = Path(args.out) / "resumed.pt"
    base_probe, base_step = _load_probe(baseline, cfg, embedding, splits)
    res_probe, res_step = _load_probe(resumed, cfg, embedding, splits)
    max_abs = float((base_probe - res_probe).abs().max())
    passed = max_abs == 0.0
    return {"phase": "compare", "baseline_step": base_step, "resumed_step": res_step,
            "probe_records": PROBE_RECORDS, "max_abs_diff": max_abs,
            "pass_condition": "max_abs_diff == 0",
            "passed": passed}


def spawn_and_kill_segment(args):
    argv = list(sys.argv[1:])
    argv[argv.index("--phase") + 1] = "segment"
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + argv)
    segment = Path(args.out) / "segment.pt"
    deadline = time.monotonic() + SEGMENT_FIRST_SAVE_WAIT
    appeared = None
    child_exit = None
    while time.monotonic() < deadline:
        # Test the checkpoint before the exit status. A child that finishes,
        # saves and then SIGKILLs itself would otherwise be read as "exited on
        # its own with no checkpoint" — the bug behind taskd 727.
        if segment.exists() and segment.stat().st_size > 0:
            appeared = time.monotonic()
            break
        code = proc.poll()
        if code is not None:
            child_exit = code
            break
        time.sleep(0.5)
    if appeared is None:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if child_exit is not None:
            raise RuntimeError(
                f"segment child exited with code {child_exit} before writing "
                f"{segment}; the interruption produced no checkpoint")
        raise RuntimeError(
            f"segment produced no checkpoint within {SEGMENT_FIRST_SAVE_WAIT}s")
    time.sleep(SEGMENT_SETTLE_SECONDS)
    if proc.poll() is None:
        proc.send_signal(signal.SIGKILL)
    returncode = proc.wait()
    if returncode != -signal.SIGKILL:
        raise RuntimeError(f"segment exit code {returncode}, expected SIGKILL (-9)")
    return {"child_returncode": returncode, "killed_by": "SIGKILL",
            "checkpoint": str(segment),
            "waited_after_first_save_sec": round(time.monotonic() - appeared, 3)}


def phase_all(cfg, embedding, splits, args):
    out = {"phase": "all", "config_status": cfg["status"]}
    out["baseline"] = phase_baseline(cfg, embedding, splits, args)
    out["interruption"] = spawn_and_kill_segment(args)
    out["resume"] = phase_resume(cfg, embedding, splits, args)
    out["compare"] = phase_compare(cfg, embedding, splits, args)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--phase", default="all",
                        choices=["all", "baseline", "segment", "resume", "compare"])
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "all" and (out / "summary.json").exists():
        raise FileExistsError("summary.json already exists; refusing to overwrite evidence")

    cfg, embedding, splits, base = load_context(args)
    base["source_sha256"] = {Path(p).name: sha256_file(p) for p in
                             [Path(__file__), Path(__file__).parent / "s3_key_joint_core.py",
                              Path(__file__).parent / "s3_key_joint_train_loop.py",
                              Path(args.config)]}
    base["phase"] = args.phase

    if args.phase == "baseline":
        result = phase_baseline(cfg, embedding, splits, args)
    elif args.phase == "segment":
        result = phase_segment(cfg, embedding, splits, args)
    elif args.phase == "resume":
        result = phase_resume(cfg, embedding, splits, args)
    elif args.phase == "compare":
        result = phase_compare(cfg, embedding, splits, args)
    else:
        result = phase_all(cfg, embedding, splits, args)

    base["result"] = result
    base["health_end"] = read_health()
    if args.phase == "all":
        base["status"] = "completed_pending_independent_review"
        (out / "summary.json").write_text(json.dumps(base, indent=2, allow_nan=False),
                                          encoding="utf-8")
    else:
        (out / f"{args.phase}.json").write_text(json.dumps(base, indent=2, allow_nan=False),
                                                encoding="utf-8")
    print(json.dumps({"phase": args.phase, "result": result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
