"""Single-layer joint-transform smoke; results are not language claims."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "s1-echo" / "src"))
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_manifest import sha256_file
from s1_pretrained_gpu_health import read_health


def prepare_pairs(path, tokenizer, limits):
    splits = {k: [] for k in limits}
    seen, digests, scanned = set(), {k: [] for k in limits}, 0
    specials = set(tokenizer.all_special_ids)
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
    if any(len(splits[k]) != limits[k] for k in limits):
        raise ValueError("insufficient distinct real-text records")
    hashes = {k: hashlib.sha256(json.dumps(digests[k]).encode()).hexdigest() for k in limits}
    return {k: torch.tensor(v, dtype=torch.long) for k, v in splits.items()}, hashes, scanned


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if config["training"]["steps_per_arm"] != 100 or config["model"]["combined_dim"] != 1024:
        raise ValueError("unexpected smoke contract")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    seed = config["training"]["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    health = read_health()
    if abs(health["power_limit_w"] - 270) > 0.1:
        raise RuntimeError("GPU power limit is not 270W")
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    embedding = embedding.cuda().eval()
    if embedding.weight.shape != (len(tokenizer), 512) or embedding.weight.requires_grad:
        raise ValueError("embedding dimension or freeze mismatch")
    pairs, split_hashes, scanned = prepare_pairs(args.corpus, tokenizer, {"train": 512, "valid": 128, "test": 128})
    tensor_hashes = {k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in pairs.items()}
    ids = torch.tensor([i for i in range(len(tokenizer)) if i not in set(tokenizer.all_special_ids)], device="cuda")
    candidates = F.normalize(embedding.weight[ids].float(), dim=1)
    if not torch.isfinite(candidates).all() or (embedding.weight[ids].norm(dim=1) == 0).any():
        raise ValueError("invalid candidate embedding")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    identity = torch.eye(1024, device="cuda")
    keys = identity.unsqueeze(0) + 0.01 * torch.randn((4, 1024, 1024), generator=generator, device="cuda")
    fixed, _ = torch.linalg.qr(torch.randn((1024, 1024), generator=generator, device="cuda"))
    with torch.no_grad():
        raw = {k: embedding(v.cuda()).reshape(-1, 1024).float() for k, v in pairs.items()}

    def forward(x, arm):
        if arm == "identity":
            return x, None
        if arm == "fixed_mix":
            return x @ fixed.T, None
        key_x = torch.einsum("kij,bj->bki", keys, x)
        scores = (key_x * x[:, None, :]).sum(-1) / math.sqrt(1024)
        weights = torch.softmax(scores, -1) if arm == "qk_keys" else torch.full_like(scores, 0.25)
        return (weights[:, :, None] * key_x).sum(1), weights

    def echo(x, token_pairs):
        x = x.reshape(-1, 2, 512)
        if (x.norm(dim=-1) == 0).any() or not torch.isfinite(x).all():
            raise ValueError("zero or nonfinite echo state")
        ranks, cross_hits, cross_total = [], 0, 0
        for start in range(0, len(x), 8):
            vectors = F.normalize(x[start:start+8], dim=-1).reshape(-1, 512)
            scores = vectors @ candidates.T
            targets = token_pairs[start:start+8].cuda().reshape(-1)
            target_scores = (vectors * F.normalize(embedding(targets), dim=-1)).sum(-1)
            ranks.extend((1 + (scores > target_scores[:, None] + 1e-7).sum(-1)).cpu().tolist())
            other = targets.reshape(-1, 2).flip(1).reshape(-1)
            distinct = targets != other
            cross_hits += int(((ids[scores.argmax(-1)] == other) & distinct).sum())
            cross_total += int(distinct.sum())
        return {"top1_optimistic_ties": sum(r <= 1 for r in ranks) / len(ranks), "top5_optimistic_ties": sum(r <= 5 for r in ranks) / len(ranks), "mean_rank": sum(ranks) / len(ranks), "cross_top1_hits": cross_hits, "cross_eligible": cross_total}

    results = {"status": "running", "split_hashes": split_hashes, "token_pair_hashes": tensor_hashes,
               "scanned": scanned, "health_start": health, "arms": {}}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for arm in config["arms"]:
        started = time.time()
        torch.manual_seed(seed)
        reader = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)).cuda()
        optimizer = torch.optim.AdamW(reader.parameters(), lr=0.001)
        batch_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        for step in range(100):
            index = torch.randint(0, len(raw["train"]), (8,), generator=batch_generator)
            x = raw["train"][index.cuda()]
            with torch.no_grad():
                y, _ = forward(x, arm)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(reader(y), x)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in reader.parameters()):
                raise RuntimeError("nonfinite loss or gradient")
            optimizer.step()
        if embedding.weight.grad is not None:
            raise RuntimeError("frozen embedding received gradient")
        reader.eval()
        arm_result = {"steps": 100, "splits": {}}
        with torch.no_grad():
            for split in ("train", "valid", "test"):
                x = raw[split]
                y, weights = forward(x, arm)
                pred = reader(y)
                residual = pred - x
                arm_result["splits"][split] = {"reader_rmse": float(residual.square().mean().sqrt()), "zero_rmse": float(x.square().mean().sqrt()), "reader_max_abs": float(residual.abs().max()), "echo_before": echo(x, pairs[split]), "echo_after": echo(y, pairs[split]), "echo_recovered": echo(pred, pairs[split])}
                if weights is not None:
                    arm_result["splits"][split]["attention_mean"] = weights.mean(0).cpu().tolist()
                    arm_result["splits"][split]["attention_std"] = weights.std(0).cpu().tolist()
                    arm_result["splits"][split]["attention_entropy"] = float(-(weights * weights.clamp_min(1e-30).log()).sum(-1).mean())
                solve_errors, solve_failures, conditions = [], 0, []
                for index in range(len(x)):
                    matrix = (identity if arm == "identity" else fixed if arm == "fixed_mix" else
                              torch.einsum("k,kij->ij", weights[index], keys))
                    try:
                        # Condition number is measured for every validation/test sample.
                        if split != "train":
                            conditions.append(float(torch.linalg.cond(matrix)))
                        recovered = torch.linalg.solve(matrix, y[index])
                        if not torch.isfinite(recovered).all():
                            raise RuntimeError("nonfinite solve")
                        solve_errors.append(float((recovered - x[index]).abs().max()))
                    except RuntimeError:
                        solve_failures += 1
                arm_result["splits"][split]["solve"] = {"success_count": len(solve_errors), "failures": solve_failures,
                    "max_abs": max(solve_errors) if solve_errors else None,
                    "condition_min": min(conditions) if conditions else None,
                    "condition_max": max(conditions) if conditions else None}
        checkpoint_path = out / (arm + ".pt")
        torch.save({"model": reader.state_dict(), "optimizer": optimizer.state_dict(), "step": 100, "seed": seed}, checkpoint_path)
        restored = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)).cuda().eval()
        checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        restored.load_state_dict(checkpoint["model"])
        with torch.no_grad():
            probe, _ = forward(raw["valid"][:8], arm)
            reload_error = float((reader(probe) - restored(probe)).abs().max())
        if reload_error != 0 or checkpoint["step"] != 100:
            raise RuntimeError("checkpoint reload mismatch")
        arm_result["checkpoint_reload_max_abs"] = reload_error
        arm_result["seconds"] = time.time() - started
        results["arms"][arm] = arm_result
        (out / (arm + ".json")).write_text(json.dumps(arm_result, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"arm": arm, "valid": arm_result["splits"]["valid"]}, allow_nan=False), flush=True)
    results["status"] = "completed_pending_audit"
    results["health_end"] = read_health()
    results["source_sha256"] = sha256_file(__file__)
    results["corpus_sha256"] = sha256_file(args.corpus)
    results["snapshot_sha256"] = {n: sha256_file(Path(args.snapshot) / n) for n in ["pytorch_model.bin", "source.spm", "vocab.json", "config.json", "tokenizer_config.json"]}
    results["limitations"] = ["cosine rank uses 1e-7 tolerance; ties optimistic", "condition numbers only recorded for validation and test", "source digest split does not eliminate near duplicates", "solve echo not recorded; single token per side"]
    (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
