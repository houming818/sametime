"""Medium gate for the single-layer joint transform. Registered before run.

Writer: Flash-01, 2026-11-15

Consumes `logic/key_conditioned_joint_echo_medium_gate.config.json`. Every
threshold, split and budget comes from that file and is fixed before the run.
Reaching or missing a threshold is recorded and reviewed; it is not a verdict
on either score formula. This is the gate that decides whether a ten-day
formal contract is justified — it is not that contract.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_gpu_health import read_health
from s1_pretrained_checkpoint import save_checkpoint
from s1_pretrained_manifest import sha256_file
from s3_key_joint_core import ARMS, JointEchoModel
from s3_key_joint_train_loop import train_arm


def select_pairs(path, tokenizer, limits, exclude=frozenset()):
    """Smoke selection rule (sha bucket split, one pair per record) with exclusions."""
    splits = {k: [] for k in limits}
    digests = {k: [] for k in limits}
    seen = set(exclude)
    specials = set(tokenizer.all_special_ids)
    scanned = 0
    with open(path, encoding="utf-8") as source:
        for line in source:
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
            split = "test" if bucket < 10 else "valid" if bucket < 20 else "train"
            if len(splits[split]) >= limits[split]:
                continue
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)
                     if ids[i] not in specials and ids[i + 1] not in specials]
            if not pairs:
                continue
            splits[split].append(pairs[int.from_bytes(digest[8:12], "big") % len(pairs)])
            digests[split].append(digest.hex())
            if all(len(splits[k]) == limits[k] for k in limits):
                break
    missing = {k: len(v) for k, v in splits.items() if len(v) != limits[k]}
    if missing:
        raise ValueError(f"insufficient distinct records: need {limits}, got {missing}")
    hashes = {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in digests.items()}
    tensors = {k: torch.tensor(v, dtype=torch.long) for k, v in splits.items()}
    return tensors, hashes, digests, scanned


def make_x(embedding, token_pairs, device):
    return embedding(token_pairs.to(device)).reshape(len(token_pairs), -1).float()


def evaluate(model, embedding, token_pairs, table, device):
    x = make_x(embedding, token_pairs, device)
    model.eval()
    with torch.no_grad():
        recovered = model(x)
        logits = F.normalize(recovered.reshape(-1, embedding.embedding_dim), dim=-1) @ table.T
        targets = token_pairs.reshape(-1).to(device)
        correct = logits.argmax(-1) == targets
        rmse = (recovered - x).square().mean().sqrt()
        _, weights = model.transform(x)
    attention = None
    if weights is not None:
        attention = {
            "weight_mean": [round(v, 6) for v in weights.mean(0).tolist()],
            "std_within_sample": float(weights.std(dim=-1).mean()),
            "std_across_inputs": float(weights.std(dim=0).mean()),
            "entropy": float(-(weights * weights.clamp_min(1e-30).log()).sum(-1).mean()),
        }
    return {
        "n": len(targets),
        "top1": float(correct.float().mean()),
        "rmse": float(rmse),
        "correct": [bool(v) for v in correct.cpu().tolist()],
        "attention": attention,
    }


def paired_vs_reference(arm_correct, ref_correct, resamples, seed):
    diffs = [1.0 if a and not b else -1.0 if b and not a else 0.0
             for a, b in zip(arm_correct, ref_correct)]
    n = len(diffs)
    if not n:
        return None
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(resamples))
    return {
        "mean_diff": sum(diffs) / n,
        "ci95": [means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]],
        "n": n,
        "arm_only_right": sum(1 for a, b in zip(arm_correct, ref_correct) if a and not b),
        "ref_only_right": sum(1 for a, b in zip(arm_correct, ref_correct) if b and not a),
    }


def build_splits(cfg, tokenizer, corpus):
    ds = cfg["dataset"]
    prior_limits = ds["prior_limits_used_for_exclusion"]
    _, _, prior_digests, _ = select_pairs(corpus, tokenizer, prior_limits)
    # Digests are stored as hex; select_pairs compares raw sha256 bytes.
    # Converting only one side silently disables the exclusion, so keep hex for
    # the overlap audit and hand bytes to select_pairs.
    prior_hex = set()
    for values in prior_digests.values():
        prior_hex.update(values)
    limits = {"train": ds["train_pairs"], "valid": ds["valid_pairs"], "test": ds["test_pairs"]}
    splits, hashes, digests, scanned = select_pairs(
        corpus, tokenizer, limits, exclude={bytes.fromhex(h) for h in prior_hex})
    overlap = {k: len(set(digests[k]) & prior_hex) for k in digests}
    if any(overlap.values()):
        raise RuntimeError(f"split overlaps prior runs: {overlap}")
    return splits, hashes, prior_hex, scanned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    health = read_health()
    if abs(health["power_limit_w"] - cfg["safety"]["gpu_power_limit_w"]) > 0.1:
        raise RuntimeError("GPU power limit does not match the registered contract")

    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    embedding = embedding.cuda().eval()
    if embedding.weight.requires_grad or embedding.weight.shape[-1] != cfg["tokenizer_embedding"]["embedding_dim"]:
        raise ValueError("embedding freeze or dimension mismatch")
    table = F.normalize(embedding.weight.detach().float(), dim=-1)

    started = time.time()
    splits, split_hashes, prior_set, scanned = build_splits(cfg, tokenizer, args.corpus)
    data_seconds = time.time() - started
    base = {
        "kind": "medium_gate_not_ten_day_formal",
        "config_path": str(args.config),
        "config_status": cfg["status"],
        "registered_thresholds": cfg["thresholds"],
        "split_hashes": split_hashes,
        "prior_run_digest_count": len(prior_set),
        "overlap_with_prior_runs": 0,
        "scanned": scanned,
        "data_seconds": round(data_seconds, 3),
        "source_sha256": {
            Path(p).name: sha256_file(p)
            for p in [Path(__file__), Path(__file__).parent / "s3_key_joint_core.py",
                      Path(__file__).parent / "s3_key_joint_train_loop.py", Path(args.config)]
        },
        "config_sha256": sha256_file(args.config),
        "health_start": health,
    }

    if args.preflight:
        base["status"] = "preflight_complete"
        base["arms"] = {}
        for arm in ARMS:
            torch.manual_seed(seed)
            model = JointEchoModel(arm, cfg["tokenizer_embedding"]["embedding_dim"],
                                   cfg["model"]["key_count"], seed).cuda()
            probe = evaluate(model, embedding, splits["valid"][:64], table, "cuda")
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            line = {"trainable_parameters": params, "valid_top1_probe": probe["top1"],
                    "attention": probe["attention"]}
            line["attention_non_inert"] = (
                None if probe["attention"] is None
                else probe["attention"]["std_within_sample"]
                >= cfg["thresholds"]["attention_nonuniform_std_within"]
            )
            base["arms"][arm] = line
            print(json.dumps({"preflight": arm, **line}, allow_nan=False), flush=True)
            del model
        (out / "preflight.json").write_text(json.dumps(base, indent=2, allow_nan=False), encoding="utf-8")
        return

    train_cfg = cfg["training"]
    paired_cfg = cfg["reporting"]
    base["status"] = "running"
    (out / "partial.json").write_text(json.dumps(base, indent=2, allow_nan=False), encoding="utf-8")
    results = {}
    for arm in ARMS:
        arm_started = time.time()
        torch.manual_seed(seed)
        model = JointEchoModel(arm, cfg["tokenizer_embedding"]["embedding_dim"],
                               cfg["model"]["key_count"], seed).cuda()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
        checkpoint = out / (arm + ".pt")
        metadata = {"arm": arm, "steps": train_cfg["steps_per_arm"],
                    "split_hashes": split_hashes, "config_sha256": base["config_sha256"]}
        records = []

        def progress(step, elapsed, mse, ce, health_now, _arm=arm):
            record = {"step": step, "elapsed": elapsed, "mse": mse, "echo_ce": ce, "health": health_now}
            records.append(record)
            print(json.dumps({"arm": _arm, **record}, allow_nan=False), flush=True)

        train_arm(model, optimizer, embedding, splits["train"], 0, train_cfg["steps_per_arm"],
                  train_cfg["batch_size"], seed + train_cfg["batch_seed_offset"],
                  checkpoint, metadata, read_health,
                  checkpoint_seconds=train_cfg["checkpoint_seconds"], progress=progress)
        arm_result = {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "seconds": round(time.time() - arm_started, 3), "progress": records, "splits": {}}
        for split in ("valid", "test"):
            arm_result["splits"][split] = evaluate(model, embedding, splits[split], table, "cuda")
        arm_result["checkpoint_reload_probe"] = str(checkpoint)
        results[arm] = arm_result
        base["arms"] = results
        (out / "partial.json").write_text(json.dumps(base, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"arm_done": arm, "valid_top1": arm_result["splits"]["valid"]["top1"],
                          "test_top1": arm_result["splits"]["test"]["top1"],
                          "seconds": arm_result["seconds"]}, allow_nan=False), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()

    reference = results["identity"]["splits"]["test"]["correct"]
    paired = {}
    for arm in ARMS:
        if arm == "identity":
            continue
        paired[arm] = paired_vs_reference(
            results[arm]["splits"]["test"]["correct"], reference,
            paired_cfg["paired_bootstrap_resamples"], paired_cfg["paired_bootstrap_seed"])
    base["paired_vs_identity_on_test"] = paired
    threshold = cfg["thresholds"]["attention_nonuniform_std_within"]
    base["attention_threshold_check"] = {
        arm: (None if r["splits"]["test"]["attention"] is None
              else r["splits"]["test"]["attention"]["std_within_sample"] >= threshold)
        for arm, r in results.items()
    }
    base["capacity_report"] = {arm: {"params": r["trainable_parameters"], "seconds": r["seconds"]}
                               for arm, r in results.items()}
    base["status"] = "completed_pending_independent_review"
    base["health_end"] = read_health()
    base["finished_unix"] = time.time()
    base["limitations"] = [
        "single seed", "one token per side", "test is new and disjoint from prior runs "
        "but document-level and near-duplicate isolation is not claimed",
        "capacity differs per arm; score-formula attribution needs a registered matched control",
        "attention threshold is a registered diagnostic, not a usefulness criterion",
        "no real interrupt-resume in this script",
    ]
    (out / "summary.json").write_text(json.dumps(base, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": base["status"],
                      "paired_vs_identity_on_test": base["paired_vs_identity_on_test"],
                      "attention_threshold_check": base["attention_threshold_check"]},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
