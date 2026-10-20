"""Real-corpus smoke, matched controls, then a wall-clock-bounded GPU run."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import s1_joint_falling_qk_data as corpus
from s1_joint_falling_qk_model import JointFallingTree, js, route_diagnostics


ARMS = ("qk", "frozen_qk", "js", "hash")


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit,temperature.gpu,memory.used,utilization.gpu,power.draw",
                                   "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
    values = [float(v.strip()) for v in raw.split(",")]
    if len(values) != 5 or abs(values[0] - 270) > 0.1:
        raise RuntimeError("270W GPU contract: " + raw)
    return dict(zip(("power_limit_w", "temperature_c", "memory_mib", "utilization_percent", "power_w"), values))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def models_for(data, arms, args):
    models, optimizers = {}, {}
    for arm in arms:
        model = JointFallingTree(torch.from_numpy(data.initial.copy()), args.dimension, args.seed, arm).cuda()
        models[arm] = model
        optimizers[arm] = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=args.lr, weight_decay=0)
    return models, optimizers


def tensors(batch):
    x, target, leaf = batch[:3]
    return (torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in (x, target, leaf))


def train_step(models, optimizers, batch, diagnostic=False):
    x, target, leaf = tensors(batch)
    result = {}
    for arm, model in models.items():
        optimizer = optimizers[arm]
        optimizer.zero_grad(set_to_none=True)
        loss, _, state = model.loss(x, target, leaf, diagnostic)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite loss: " + arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1,
                                             error_if_nonfinite=True)
        row = {"loss": float(loss.detach()), "gradient_norm_before_clip": float(norm)}
        if diagnostic:
            row["parameters"] = {}
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                        raise RuntimeError("missing/nonfinite gradient: " + arm + ":" + name)
                    row["parameters"][name] = float(parameter.grad.norm())
            row["depths"] = route_diagnostics(state)
        optimizer.step()
        if diagnostic and any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise RuntimeError("nonfinite updated parameters")
        result[arm] = row
    return result


@torch.no_grad()
def evaluate(model, data, split, indices, out=None):
    totals, depth_nll, nll_values, line_values = [], None, [], []
    top1, top5, baseline_global, baseline_input, baseline_b = 0, 0, 0., 0., 0.
    examples = []
    for start in range(0, len(indices), 128):
        batch = data.batch(split, indices[start:start + 128])
        x, target, leaf = tensors(batch)
        _, log_p, state = model.loss(x, target, leaf)
        if not bool(torch.isfinite(log_p).all()):
            raise RuntimeError("nonfinite evaluation")
        mass_levels, fields = state[:2]
        per_depth = torch.stack([-(mass * field[:, target].T).sum(-1).clamp_min(1e-30).log().sum()
                                 for mass, field in zip(mass_levels, fields)])
        depth_nll = per_depth if depth_nll is None else depth_nll + per_depth
        prediction = mass_levels[-1] @ fields[-1]
        choices = prediction.topk(5, -1).indices
        top1 += int((choices[:, 0] == target).sum())
        top5 += int((choices == target[:, None]).any(-1).sum())
        totals.extend((-log_p).cpu().tolist())
        nll_values.append((-log_p).cpu().numpy())
        line_values.append(np.asarray(batch[4]))
        baseline_global += float(-np.log(data.prior[batch[1]]).sum())
        baseline_b += float(-np.log(data.target_prior[batch[1]]).sum())
        baseline_input += float(-np.log(batch[0][np.arange(len(batch[1])), batch[1]]).sum())
        if len(examples) < 16:
            for i in range(min(len(target), 16 - len(examples))):
                examples.append({"unit_key": int(data.keys[batch[3][i]]), "source_line": int(batch[4][i]),
                                 "unit_text": data.unit_text(batch[3][i]), "target_piece": data.context_text(int(batch[1][i])),
                                 "target_context_index": int(batch[1][i]), "top_context_indices": choices[i].cpu().tolist(),
                                 "top_context_pieces": [data.context_text(int(j)) for j in choices[i].cpu()],
                                 "top_probabilities": prediction[i, choices[i]].cpu().tolist(),
                                 "layer_mass_sums": [float(m[i].sum()) for m in mass_levels]})
    count = len(totals)
    value = float(np.mean(totals))
    result = {"events": count, "nll": value, "ppl": math.exp(min(value, 80)), "top1": top1 / count,
              "top5": top5 / count, "depth_nll": (depth_nll / count).cpu().tolist(),
              "global_A_nll": baseline_global / count, "global_B_nll": baseline_b / count,
              "raw_A_input_nll": baseline_input / count}
    if out is not None:
        np.savez(out.with_suffix(".npz"), nll=np.concatenate(nll_values), lines=np.concatenate(line_values))
        corpus.write_json(out.with_suffix(".json"), {**result, "examples": examples})
    return result


def fixed_indices(data, split, seed, maximum=8192):
    length = len(data.streams[split][0])
    return np.sort(np.random.default_rng(seed).choice(length, min(maximum, length), replace=False))


@torch.no_grad()
def interventions(model, data, indices, seed):
    permutation = torch.randperm(model.leaves, generator=torch.Generator().manual_seed(seed)).cuda()
    totals = {"original": 0., "uniform_route": 0., "shuffle_value_fixed_route": 0.}
    permuted_targets = np.random.default_rng(seed).permutation(np.asarray(data.streams["valid"][1][indices]))
    shuffled_sum, average_sum, joint_sum, average_count = 0., 0., 0., 0
    for start in range(0, len(indices), 256):
        batch = data.batch("valid", indices[start:start + 256])
        x, target, leaf = tensors(batch)
        _, log_p, state = model.loss(x, target, leaf)
        log_mass, log_leaf = state[3], state[2]
        totals["original"] += float(-log_p.sum())
        totals["uniform_route"] += float(-(torch.logsumexp(log_leaf[:, target], 0) - math.log(model.leaves)).sum())
        totals["shuffle_value_fixed_route"] += float(-torch.logsumexp(log_mass + log_leaf[permutation][:, target].T, -1).sum())
        shuffled = torch.from_numpy(permuted_targets[start:start + len(target)].astype(np.int64)).cuda()
        shuffled_sum += float(-torch.logsumexp(log_mass + log_leaf[:, shuffled].T, -1).sum())
        keys = np.asarray(data.keys[batch[3]])
        widths = 1 + (keys >> np.uint64(48)).astype(np.int64)
        covered = widths > 1
        child_rows = []
        for position in range(3):
            child_keys = (keys >> np.uint64(16 * position)) & np.uint64(65535)
            index = np.searchsorted(data.keys, child_keys)
            found = index < len(data.keys)
            found[found] &= data.keys[index[found]] == child_keys[found]
            covered &= (widths <= position) | found
            child_rows.append(np.minimum(index, len(data.keys) - 1))
        if covered.any():
            average = np.zeros((int(covered.sum()), data.contexts), dtype=np.float32)
            selected_widths = widths[covered]
            for position, rows in enumerate(child_rows):
                contribution = data.input(rows[covered])
                average += contribution * (selected_widths > position)[:, None]
            average /= selected_widths[:, None]
            changed = torch.from_numpy(average).cuda()
            mask = torch.from_numpy(covered).cuda()
            average_sum += float(-model.loss(changed, target[mask], leaf[mask])[1].sum())
            joint_sum += float(-log_p[mask].sum())
            average_count += int(covered.sum())
    return {**{k: v / len(indices) for k, v in totals.items()}, "shuffled_target_nll": shuffled_sum / len(indices),
            "joint_vs_child_mean": {"events": average_count,
                                    "joint_nll": joint_sum / average_count if average_count else None,
                                    "child_mean_nll": average_sum / average_count if average_count else None}}


def matched_comparison(out, seed):
    base = np.load(out / "qk_valid.npz")
    lines, inverse = np.unique(base["lines"], return_inverse=True)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    result = {}
    for arm in ("frozen_qk", "js", "hash"):
        control = np.load(out / (arm + "_valid.npz"))
        if not np.array_equal(base["lines"], control["lines"]):
            raise RuntimeError("paired evaluation sample mismatch")
        difference = control["nll"] - base["nll"]
        sums = np.bincount(inverse, weights=difference)
        boot = []
        for _ in range(1000):
            sample = rng.integers(0, len(lines), len(lines))
            boot.append(sums[sample].sum() / counts[sample].sum())
        result[arm] = {"control_minus_qk_nll": float(difference.mean()),
                       "record_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
                       "records": len(lines), "events": len(difference)}
    corpus.write_json(out / "comparison.json", result)


def checkpoint(path, models, optimizers, data, args, progress, probe):
    value = {"models": {a: m.state_dict() for a, m in models.items()},
             "optimizers": {a: o.state_dict() for a, o in optimizers.items()}, "progress": progress,
             "config": vars(args), "data_manifest_sha256": corpus.sha256(data.directory / "SHA256SUMS"),
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                     "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}}
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)
    # Restore model AND optimizer, then compare a fixed real-corpus probe exactly.
    restored, restored_opts = models_for(data, tuple(models), args)
    saved = torch.load(path, weights_only=False)
    x, target, leaf = tensors(probe)
    audit = {}
    for arm in models:
        restored[arm].load_state_dict(saved["models"][arm], strict=True)
        restored_opts[arm].load_state_dict(saved["optimizers"][arm])
        with torch.no_grad():
            difference = float((restored[arm].loss(x, target, leaf)[1] - models[arm].loss(x, target, leaf)[1]).abs().max())
        if difference != 0:
            raise RuntimeError("checkpoint reload mismatch")
        audit[arm] = {"prediction_max_abs": difference, "optimizer_restored": True}
    corpus.write_json(path.with_suffix(".receipt.json"), {"sha256": corpus.sha256(path), "bytes": path.stat().st_size,
                      "progress": progress, "reload": audit, "utc": utc()})
    del saved, restored, restored_opts
    return audit


def plot(wakes, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    hours = [w["elapsed_seconds"] / 3600 for w in wakes]
    for ax, key, label in ((axes[0, 0], "nll", "Validation NLL"), (axes[0, 1], "top1", "Context top-1"),
                            (axes[1, 0], "ppl", "Validation perplexity")):
        ax.plot(hours, [w["valid"][key] for w in wakes], marker="o", markersize=3)
        ax.set(xlabel="Elapsed wall time (hours)", ylabel=label)
        ax.grid(alpha=.2)
    for depth in range(len(wakes[0]["valid"]["depth_nll"])):
        axes[1, 1].plot(hours, [w["valid"]["depth_nll"][depth] for w in wakes], label=str(depth))
    axes[1, 1].set(xlabel="Elapsed wall time (hours)", ylabel="NLL by READ depth")
    axes[1, 1].legend(title="Depth", ncol=3, fontsize=7)
    axes[1, 1].grid(alpha=.2)
    fig.savefig(out / "time_curves.png", dpi=160)
    fig.savefig(out / "time_curves.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, label in ((axes[0], "events", "Training context events"), (axes[1], "step", "Optimizer updates")):
        ax.plot([w[key] for w in wakes], [w["valid"]["nll"] for w in wakes], marker="o")
        ax.set(xlabel=label, ylabel="Validation NLL")
        ax.grid(alpha=.2)
    fig.savefig(out / "exposure_curves.png", dpi=160)
    plt.close(fig)


def train_steps(data, args, out, steps, arms, batch_size):
    out.mkdir()
    models, opts = models_for(data, arms, args)
    valid = fixed_indices(data, "valid", args.seed + 1)
    probe = data.batch("valid", valid[:8])
    length = len(data.streams["train"][0])
    start = time.monotonic()
    losses = None
    for step in range(1, steps + 1):
        indices = (np.arange(batch_size) + (step - 1) * batch_size) % length
        losses = train_step(models, opts, data.batch("train", indices), step == 1 or step % 1000 == 0)
        if step == 1 or step % 1000 == 0 or step == steps:
            row = {"step": step, "seconds": time.monotonic() - start, "train": losses, "gpu": gpu()}
            if step == steps:
                row["valid"] = {a: evaluate(m, data, "valid", valid, out / (a + "_valid")) for a, m in models.items()}
            with (out / "trace.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            corpus.emit(event="matched_control", **row)
    progress = {"step": steps, "events": steps * batch_size, "cursor": steps * batch_size % length,
                "epochs": steps * batch_size // length, "seconds": time.monotonic() - start}
    audit = checkpoint(out / "checkpoint.pt", models, opts, data, args, progress, probe)
    corpus.write_json(out / "summary.json", {"progress": progress, "reload": audit, "train": losses,
                      "parameters": {a: {"total": sum(p.numel() for p in m.parameters()),
                                      "trainable": sum(p.numel() for p in m.parameters() if p.requires_grad)} for a, m in models.items()},
                      "valid": {a: evaluate(m, data, "valid", valid) for a, m in models.items()}})
    if "qk" in models:
        corpus.write_json(out / "interventions.json", interventions(models["qk"], data, valid, args.seed + 3))
    return models, opts


def choose_batch(data, args, out):
    results = []
    for batch_size in (512, 1024, 2048, 4096):
        models, opts = models_for(data, ("qk",), args)
        batch = data.batch("train", np.arange(batch_size) % len(data.streams["train"][0]))
        try:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                train_step(models, opts, batch)
            torch.cuda.synchronize()
            start = time.monotonic()
            for _ in range(10):
                train_step(models, opts, batch)
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            results.append({"batch": batch_size, "events_per_second": 10 * batch_size / seconds,
                            "peak_bytes": torch.cuda.max_memory_allocated(), "status": "passed"})
        except torch.OutOfMemoryError as exc:
            results.append({"batch": batch_size, "status": "oom", "message": str(exc)})
        finally:
            del models, opts
            gc.collect()
            torch.cuda.empty_cache()
    passed = [r for r in results if r["status"] == "passed"]
    if not passed:
        raise RuntimeError("no batch passed real-corpus throughput preflight")
    chosen = max(passed, key=lambda r: r["events_per_second"])["batch"]
    corpus.write_json(out / "batch_probe.json", {"results": results, "chosen": chosen})
    return chosen


def formal(data, args, out, batch_size):
    out.mkdir()
    seed_all(args.seed)
    models, opts = models_for(data, ("qk",), args)
    model = models["qk"]
    valid = fixed_indices(data, "valid", args.seed + 1)
    probe = data.batch("valid", valid[:8])
    drift_batch = data.batch("valid", valid[:128])
    with torch.no_grad():
        dx, _, dl = tensors(drift_batch)
        initial_route = model.encode(dx, dl)[0][-1].detach().clone()
    length = len(data.streams["train"][0])
    step, events, cursor, wakes = 0, 0, 0, []
    start = time.monotonic()
    interval, duration = args.interval_hours * 3600, args.hours * 3600
    last_log = start

    def save(tick):
        elapsed = time.monotonic() - start
        progress = {"step": step, "events": events, "cursor": cursor, "epochs": events // length,
                    "elapsed_seconds": elapsed, "scheduled_hours": tick * args.interval_hours,
                    "checkpoint_delay_seconds": elapsed - tick * interval, "batch": batch_size}
        name = "checkpoint_%03dh.pt" % round(tick * args.interval_hours)
        checkpoint(out / name, models, opts, data, args, progress, probe)
        result = evaluate(model, data, "valid", valid, out / ("valid_%03dh" % round(tick * args.interval_hours)))
        with torch.no_grad():
            latest = model.encode(dx, dl)[0][-1]
            drift = float(js(initial_route, latest).mean())
        wake = {**progress, "valid": result, "route_drift_js": drift, "gpu": gpu(), "utc": utc()}
        wakes.append(wake)
        with (out / "wakes.jsonl").open("a") as handle:
            handle.write(json.dumps(wake, allow_nan=False) + "\n")
        corpus.write_json(out / "wake_latest.json", wake)
        plot(wakes, out)
        corpus.emit(event="formal_checkpoint", **wake)

    save(0)
    corpus.emit(event="formal_started", utc=utc(), hours=args.hours, batch=batch_size, data_events=length)
    tick, cursor = 1, 0
    executor = ThreadPoolExecutor(max_workers=1)

    def next_batch(position):
        return data.batch("train", (np.arange(batch_size) + position) % length)

    future = executor.submit(next_batch, cursor)
    try:
        while time.monotonic() - start < duration:
            batch = future.result()
            cursor = (cursor + batch_size) % length
            future = executor.submit(next_batch, cursor)
            step += 1
            events += batch_size
            diagnostic = step == 1 or step % 1000 == 0
            losses = train_step(models, opts, batch, diagnostic)
            now = time.monotonic()
            if now - last_log >= 30 or diagnostic:
                row = {"step": step, "events": events, "cursor": cursor, "elapsed_seconds": now - start,
                       "epochs": events // length, "train": losses, "gpu": gpu(), "utc": utc()}
                corpus.write_json(out / "progress.json", row)
                with (out / "training_trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                corpus.emit(event="formal_progress", **row)
                last_log = now
            if now - start >= tick * interval:
                save(tick)
                tick += 1
        while tick <= round(duration / interval):
            save(tick)
            tick += 1
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    # Complete validation and test are evaluated only at the fixed endpoint.
    endpoints = {split: evaluate(model, data, split, np.arange(len(data.streams[split][0])), out / ("final_" + split))
                 for split in ("valid", "test")}
    corpus.write_json(out / "interventions.json", interventions(model, data, valid, args.seed + 3))
    corpus.write_json(out / "summary.json", {"status": "complete", "hours": args.hours, "step": step,
                      "events": events, "batch": batch_size, "checkpoints": len(wakes), "endpoint": endpoints,
                      "total_seconds_including_final_audit": time.monotonic() - start, "utc": utc()})


def run(args):
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(args.seed)
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                corpus.write_json(root / "gpu_health.json", {"utc": utc(), **gpu()})
            except Exception as exc:
                corpus.write_json(root / "gpu_failure.json", {"utc": utc(), "message": str(exc)})
                os.kill(os.getpid(), signal.SIGTERM)
                return
            stop.wait(60)

    def terminate(signum, frame):
        raise RuntimeError("termination signal %s; see gpu_failure.json or taskd status" % signum)

    signal.signal(signal.SIGTERM, terminate)
    health = threading.Thread(target=monitor, daemon=True)
    health.start()
    contract = {"claim": "S1-JOINT-FALLING-QK-SHARED-TREE-A01", "config": vars(args), "utc": utc(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu(),
                "sources": {p.name: corpus.sha256(p) for p in Path(__file__).parent.glob("*joint_falling_qk*") if p.is_file()}}
    corpus.write_json(root / "contract.json", contract)
    try:
        corpus.write_json(root / "stage.json", {"stage": "real_corpus_smoke_preparation", "utc": utc()})
        corpus.prepare(args.data, args.spm, root / "smoke_data", args.seed, args.contexts, args.leaves, 100000)
        smoke_data = corpus.PreparedData(root / "smoke_data")
        train_steps(smoke_data, args, root / "smoke", 256, ARMS, 512)
        corpus.emit(event="real_smoke_passed", utc=utc())
        del smoke_data
        gc.collect()
        torch.cuda.empty_cache()
        corpus.write_json(root / "stage.json", {"stage": "full_corpus_preparation", "utc": utc()})
        corpus.prepare(args.data, args.spm, root / "full_data", args.seed, args.contexts, args.leaves)
        data = corpus.PreparedData(root / "full_data")
        batch_size = choose_batch(data, args, root)
        corpus.write_json(root / "stage.json", {"stage": "matched_10000_step_controls", "batch": batch_size, "utc": utc()})
        train_steps(data, args, root / "controls", args.control_steps, ARMS, batch_size)
        matched_comparison(root / "controls", args.seed + 2)
        gc.collect()
        torch.cuda.empty_cache()
        corpus.write_json(root / "stage.json", {"stage": "formal_72h", "batch": batch_size, "utc": utc()})
        formal(data, args, root / "formal", batch_size)
        corpus.write_json(root / "summary.json", {"status": "complete", "utc": utc(), "formal": "formal/summary.json"})
        corpus.emit(event="all_complete", utc=utc())
    except BaseException as exc:
        corpus.write_json(root / "failure.json", {"type": type(exc).__name__, "message": str(exc), "utc": utc(),
                          "traceback": traceback.format_exc()})
        raise
    finally:
        stop.set()
        health.join(timeout=25)
        portable = sorted(p for p in root.rglob("*") if p.is_file() and "_data" not in str(p.relative_to(root))
                          and p.suffix in (".json", ".jsonl", ".png", ".svg", ".npz"))
        (root / "SHA256SUMS").write_text("".join(corpus.sha256(p) + "  " + str(p.relative_to(root)) + "\n" for p in portable), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/nio/datasets/nio/releases/NioClean-ZHEN-S098-7M-v2/pairs.tsv")
    parser.add_argument("--spm", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--contexts", type=int, default=4096)
    parser.add_argument("--leaves", type=int, default=256)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--interval-hours", type=float, default=3)
    parser.add_argument("--control-steps", type=int, default=10000)
    args = parser.parse_args()
    if args.hours <= 0 or args.interval_hours <= 0 or args.hours % args.interval_hours != 0:
        parser.error("positive duration must be a multiple of checkpoint interval")
    run(args)


if __name__ == "__main__":
    main()
