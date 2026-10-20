"""Real-corpus packed-token registry with disjoint-context evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
import unicodedata

import numpy as np
import sentencepiece as spm
import torch
from torch import nn
import torch.nn.functional as F

import s1_multiscale_probability_embedding_t0 as background


ARMS = ("compose_only", "packed_tree", "flat_table")
SCALES = (2, 4, 8, 16)
CLAIM = "S1-PACKED-TOKEN-REGISTRY-T0"


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_check():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit,temperature.gpu,memory.used",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    if len(raw.splitlines()) != 1 or abs(float(raw.split(",")[0]) - 270) > 0.1:
        raise RuntimeError("GPU power contract: " + raw)
    return raw


def js(p, q):
    p, q = p.clamp_min(1e-12), q.clamp_min(1e-12)
    m = (p + q) / 2
    return ((p * (p.log() - m.log())).sum(-1) + (q * (q.log() - m.log())).sum(-1)) / 2


def coarse(p, n):
    return p.reshape(*p.shape[:-1], n, 16 // n).sum(-1)


def objective(p, q):
    return torch.stack([js(coarse(p, n), coarse(q, n)) for n in SCALES]).mean()


def descend(logits):
    mass = torch.ones_like(logits[..., :1])
    for depth in range(4):
        start, count = (1 << depth) - 1, 1 << depth
        right = logits[..., start:start + count].sigmoid()
        mass = (mass.unsqueeze(-1) * torch.stack((1 - right, right), -1)).flatten(-2)
    return mass


class Pack(nn.Module):
    def __init__(self, arm, size):
        super().__init__()
        self.arm = arm
        self.compose = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 15))
        self.register_parameter("rows", None if arm == "compose_only" else nn.Parameter(torch.zeros(size, 15)))

    def forward(self, left, right, ids=None, zero_rows=False):
        logits = self.compose(torch.cat((left.clamp_min(1e-12).sqrt(), right.clamp_min(1e-12).sqrt()), -1))
        if self.rows is not None and ids is not None and not zero_rows:
            logits = logits + self.rows[ids]
        if self.arm == "flat_table":
            return F.softmax(torch.cat((logits, torch.zeros_like(logits[..., :1])), -1), -1)
        return descend(logits)

    def grow(self, size, optimizer):
        if self.rows is None:
            return
        old = self.rows
        assert size > len(old)
        self.rows = nn.Parameter(torch.cat((old.detach(), old.new_zeros(size - len(old), 15))))
        for group in optimizer.param_groups:
            group["params"] = [self.rows if p is old else p for p in group["params"]]
        state = optimizer.state.pop(old, {})
        expanded = {}
        for key, value in state.items():
            expanded[key] = (torch.cat((value, torch.zeros_like(self.rows[len(old):])))
                             if torch.is_tensor(value) and value.shape == old.shape else value)
        optimizer.state[self.rows] = expanded


def make_models(size, device, seed):
    models, optimizers = {}, {}
    for arm in ARMS:
        seed_all(seed)
        models[arm] = Pack(arm, size).to(device)
        optimizers[arm] = torch.optim.AdamW(models[arm].parameters(), lr=0.001, weight_decay=0)
    assert sum(p.numel() for p in models["packed_tree"].parameters()) == sum(p.numel() for p in models["flat_table"].parameters())
    return models, optimizers


def train_step(models, optimizers, base, units, targets, ids):
    losses = {}
    left, right = base[units[ids, 0]], base[units[ids, 1]]
    for arm, model in models.items():
        optimizers[arm].zero_grad(set_to_none=True)
        loss = objective(model(left, right, ids), targets[ids])
        loss.backward()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite loss " + arm)
        for name, param in model.named_parameters():
            if param.grad is None or not bool(torch.isfinite(param.grad).all()):
                raise RuntimeError("missing/nonfinite gradient " + arm + ":" + name)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizers[arm].step()
        losses[arm] = float(loss.detach())
    return losses


def read_data(args, processor):
    sentences, groups, lines, seen, rejects = [], [], [], set(), Counter()
    split_digest = [hashlib.sha256() for _ in range(3)]
    with open(args.data, encoding="utf-8") as handle:
        for line_id, raw in enumerate(handle, 1):
            parts = raw.rstrip("\n").split("\t")
            if len(parts) != 2:
                rejects["malformed"] += 1
                continue
            text = " ".join(unicodedata.normalize("NFKC", parts[1]).casefold().split())
            digest = hashlib.sha256(text.encode()).hexdigest()
            if not text or digest in seen:
                rejects["duplicate_or_empty"] += 1
                continue
            seen.add(digest)
            tokens = processor.encode(text, out_type=int)
            if not 4 <= len(tokens) <= 96 or any(t <= 2 for t in tokens):
                rejects["length_or_special"] += 1
                continue
            bucket = int(hashlib.sha256((str(args.seed) + digest).encode()).hexdigest()[:8], 16) % 10
            group = 0 if bucket < 8 else bucket - 7
            sentences.append(tokens)
            groups.append(group)
            lines.append(line_id)
            split_digest[group].update((digest + "\n").encode())
            if len(sentences) % 50000 == 0:
                emit({"event": "data", "accepted": len(sentences), "cursor": line_id})
            if len(sentences) == args.sentences:
                break
    if len(sentences) != args.sentences:
        raise RuntimeError("insufficient eligible real sentences")
    return sentences, groups, {"rows": len(sentences), "split_rows": dict(Counter(groups)),
                              "rejects": dict(rejects), "cursor": line_id,
                              "split_sha256": [d.hexdigest() for d in split_digest], "line_ids": lines}


def background_field(sentences, groups, args, vocab):
    freq = Counter(t for s, g in zip(sentences, groups) if g == 0 for t in s)
    context_ids = [t for t, _ in sorted(freq.items(), key=lambda item: (-item[1], item[0]))[:512]]
    if len(context_ids) < 512:
        raise RuntimeError("insufficient context vocabulary")
    context_map = {t: i for i, t in enumerate(context_ids)}
    counts = np.zeros((vocab, 512), np.float32)
    ti, ci = [], []
    for s, group in zip(sentences, groups):
        if group != 0:
            continue
        for i, t in enumerate(s):
            for j in range(max(0, i - 4), min(len(s), i + 5)):
                if j != i and s[j] in context_map:
                    ti.append(t)
                    ci.append(context_map[s[j]])
        if len(ti) > 500000:
            np.add.at(counts, (ti, ci), 1)
            ti.clear()
            ci.clear()
    np.add.at(counts, (ti, ci), 1)
    counts_t = torch.from_numpy(counts).to(args.device)
    features, weights = background.context_features(counts_t, 0.1)
    assignment, trace = background.learned_leaf_assignment(features, weights, 4, 12)
    base = background.aggregate_by_leaf(counts_t, assignment, 16, 0.1).float().cpu()
    mapping = {t: int(assignment[i]) for i, t in enumerate(context_ids)}
    return base, mapping, {"context_ids": context_ids, "assignment": assignment.cpu().tolist(), "trace": trace,
                           "observed_base_tokens": int((counts.sum(1) > 0).sum())}


def count_context(sentences, groups, units, mapping):
    lookup = {tuple(u): i for i, u in enumerate(units)}
    width = len(units[0]) if units else 2
    counts = np.zeros((3, len(units), 16), np.float32)
    occurrences = np.zeros((3, len(units)), np.int64)
    for s, group in zip(sentences, groups):
        for i in range(len(s) - width + 1):
            index = lookup.get(tuple(s[i:i + width]))
            if index is None:
                continue
            occurrences[group, index] += 1
            for j in list(range(max(0, i - 4), i)) + list(range(i + width, min(len(s), i + width + 4))):
                leaf = mapping.get(s[j])
                if leaf is not None:
                    counts[group, index, leaf] += 1
    return torch.from_numpy(counts), torch.from_numpy(occurrences)


def prepare(args):
    processor = spm.SentencePieceProcessor(model_file=args.spm_model)
    sentences, groups, meta = read_data(args, processor)
    base, mapping, bg = background_field(sentences, groups, args, processor.vocab_size())
    pairs = Counter(tuple(s[i:i + 2]) for s, g in zip(sentences, groups) if g == 0 for i in range(len(s) - 1))
    selected = [u for u, n in sorted(pairs.items(), key=lambda item: (-item[1], item[0])) if n >= 20][:args.units]
    if len(selected) < 16:
        raise RuntimeError("insufficient recurring units")
    random.Random(args.seed).shuffle(selected)
    pair_counts, pair_occ = count_context(sentences, groups, selected, mapping)
    # Eligibility uses training context only, never held-out availability.
    keep = pair_counts[0].sum(-1) > 0
    selected = [u for u, flag in zip(selected, keep.tolist()) if flag]
    pair_counts, pair_occ = pair_counts[:, keep], pair_occ[:, keep]
    if len(selected) < 16:
        raise RuntimeError("insufficient units with external training context")
    prefixes = {u: i for i, u in enumerate(selected)}
    triples = Counter(tuple(s[i:i + 3]) for s, g in zip(sentences, groups) if g == 0
                      for i in range(len(s) - 2) if tuple(s[i:i + 2]) in prefixes)
    triples = [u for u, n in sorted(triples.items(), key=lambda item: (-item[1], item[0])) if n >= 5][:256]
    triple_counts, triple_occ = count_context(sentences, groups, triples, mapping)
    data = {"base": base, "units": torch.tensor(selected), "pair_counts": pair_counts, "pair_occ": pair_occ,
            "triples": torch.tensor(triples, dtype=torch.long).reshape(-1, 3),
            "triple_prefix": torch.tensor([prefixes[t[:2]] for t in triples]),
            "triple_counts": triple_counts, "triple_occ": triple_occ}
    torch.save(data, args.out / "dataset.pt")
    write_json(args.out / "data_audit.json", {**meta, "background": bg, "candidates": len(selected),
               "triples": len(triples), "pair_occurrences": pair_occ.sum(-1).tolist(),
               "pair_context_mass": pair_counts.sum((1, 2)).tolist()})
    write_json(args.out / "units.json", [{"id": i, "children": list(u), "text": processor.decode(list(u)),
              "occurrences": pair_occ[:, i].tolist(), "context_mass": pair_counts[:, i].sum(-1).tolist()}
              for i, u in enumerate(selected)])
    emit({"event": "prepared", "candidates": len(selected), "triples": len(triples), "splits": meta["split_rows"]})
    return data


def targets(counts):
    value = counts + 0.1
    return value / value.sum(-1, keepdim=True)


def scale_metrics(prediction, counts):
    mask = counts.sum(-1) > 0
    result = {"scorable": int(mask.sum()), "total": len(mask), "context_mass": float(counts.sum())}
    if bool(mask.any()):
        p, q = prediction[mask], targets(counts[mask])
        result["js"] = {str(n): float(js(coarse(p, n), coarse(q, n)).mean()) for n in (1, *SCALES)}
        result["mean_js"] = float(objective(p, q))
    return result


@torch.no_grad()
def pair_prediction(model, base, units, active, zero_rows=False):
    ids = torch.arange(active, device=base.device)
    return model(base[units[:active, 0]], base[units[:active, 1]], ids, zero_rows)


@torch.no_grad()
def evaluation(models, data, active, split):
    output = {}
    for arm, model in models.items():
        p = pair_prediction(model, data["base"], data["units"], active)
        output[arm] = scale_metrics(p, data["pair_counts"][split, :active])
        output[arm]["entropy"] = float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean())
        output[arm]["parameters"] = sum(x.numel() for x in model.parameters())
    return output


@torch.no_grad()
def lookup(query, memory, valid):
    result = {}
    labels = torch.arange(len(query), device=query.device)[valid]
    if len(labels) == 0:
        return {"scorable": 0}
    for scale in SCALES:
        q, p = coarse(query[valid], scale), coarse(memory, scale)
        distance = js(q[:, None, :], p[None, :, :])
        correct = distance[torch.arange(len(labels), device=query.device), labels]
        less = (distance < correct[:, None] - 1e-8).sum(-1)
        ties = ((distance - correct[:, None]).abs() <= 1e-8).sum(-1).clamp_min(1)
        # Fractional top-k credit prevents array-order tie wins.
        result[str(scale)] = {"top1": float(((1 - less).clamp_min(0) / ties).clamp_max(1).float().mean()),
                             "top5": float(((5 - less).clamp_min(0) / ties).clamp_max(1).float().mean()),
                             "midrank_reciprocal": float((1.0 / (1 + less + (ties - 1) / 2)).mean()),
                             "mean_correct_ties": float(ties.float().mean())}
    return {"scorable": len(labels), "candidates": len(memory), "scales": result}


def snapshot(models, optimizers, path, step):
    torch.save({"step": step, "models": {a: m.state_dict() for a, m in models.items()},
                "optimizers": {a: o.state_dict() for a, o in optimizers.items()}}, path)


def reload_audit(models, data, active, path, seed):
    restored, _ = make_models(active, data["base"].device, seed)
    saved = torch.load(path, map_location=data["base"].device, weights_only=False)
    errors = {}
    for arm, model in restored.items():
        model.load_state_dict(saved["models"][arm], strict=True)
        errors[arm] = float((pair_prediction(model, data["base"], data["units"], active)
                            - pair_prediction(models[arm], data["base"], data["units"], active)).abs().max())
    if any(v != 0 for v in errors.values()):
        raise RuntimeError("reload mismatch")
    return errors


def expand(models, optimizers, data, old, new):
    checks = {}
    for arm, model in models.items():
        before = pair_prediction(model, data["base"], data["units"], old).clone()
        previous = None if model.rows is None else {k: v.clone() if torch.is_tensor(v) else v
                    for k, v in optimizers[arm].state[model.rows].items()}
        model.grow(new, optimizers[arm])
        error = float((before - pair_prediction(model, data["base"], data["units"], old)).abs().max())
        if error != 0:
            raise RuntimeError("append changed old states")
        if previous is not None:
            for key, value in previous.items():
                current = optimizers[arm].state[model.rows][key]
                assert torch.equal(value, current[:old] if value.ndim > 0 else current)
        checks[arm] = {"old_prediction_max_abs": error, "adam_state_preserved": True,
                       "registered_rows": 0 if model.rows is None else len(model.rows)}
    return checks


def smoke(data, args):
    n = len(data["units"])
    old = n // 2
    models, opts = make_models(old, args.device, args.seed)
    train_targets = targets(data["pair_counts"][0])
    generator = torch.Generator().manual_seed(args.seed)
    for _ in range(32):
        ids = torch.randint(old, (128,), generator=generator).to(args.device)
        losses = train_step(models, opts, data["base"], data["units"], train_targets, ids)
    gradient_norms = {a: {k: float(p.grad.norm()) for k, p in m.named_parameters()} for a, m in models.items()}
    if any(v <= 0 for norms in gradient_norms.values() for v in norms.values()):
        raise RuntimeError("zero gradient in real-corpus smoke")
    checks = expand(models, opts, data, old, n)
    for model in models.values():
        pred = pair_prediction(model, data["base"], data["units"], n)
        assert bool(torch.isfinite(pred).all()) and bool((pred >= 0).all())
        assert torch.allclose(pred.sum(-1), torch.ones(n, device=args.device), atol=1e-6)
        assert float(model.compose[0].weight.grad.abs().sum()) > 0
    snapshot(models, opts, args.out / "smoke.pt", 32)
    result = {"real_corpus_steps": 32, "loss": losses, "gradient_norms": gradient_norms, "append": checks,
              "reload": reload_audit(models, data, n, args.out / "smoke.pt", args.seed)}
    write_json(args.out / "smoke.json", result)
    emit({"event": "smoke_passed", **result})


@torch.no_grad()
def final_audit(models, opts, data, args, old):
    n = len(data["units"])
    base, units = data["base"], data["units"]
    counts = data["pair_counts"][2]
    query, valid = targets(counts), counts.sum(-1) > 0
    summary = {"test": evaluation(models, data, n, 2), "old_test": evaluation(models, data, old, 2)}
    registry = {a: pair_prediction(m, base, units, n).cpu() for a, m in models.items()}
    torch.save({"units": units.cpu(), "distributions": registry}, args.out / "registry.pt")
    registry = torch.load(args.out / "registry.pt", weights_only=True)["distributions"]
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + 1)).to(args.device)
    summary["lookup"] = {}
    summary["interventions"] = {}
    summary["triples"] = {}
    examples = {}
    for arm, model in models.items():
        p = registry[arm].to(args.device)
        summary["lookup"][arm] = lookup(query, p, valid)
        distance = js(query[:, None], p[None])
        chosen = distance.argmin(-1)
        summary["interventions"][arm] = {
            "context_query_read": scale_metrics(p[chosen], counts),
            "shuffle_content_same_address": scale_metrics(p[permutation[chosen]], counts),
            "zero_registered_rows": scale_metrics(pair_prediction(model, base, units, n, True), counts)}
        # Reading accuracy by identity and context-fit are distinct; context-fit uses
        # the query itself and is not independent semantic evidence.
        if len(data["triples"]):
            prefix, tail = data["triple_prefix"], base[data["triples"][:, 2]]
            recursion = model(p[prefix], tail)
            shuffled = model(p[permutation[prefix]], tail)
            unregistered = model(base[units[:, 0]], base[units[:, 1]])
            summary["triples"][arm] = {
                "registered_prefix": scale_metrics(recursion, data["triple_counts"][2]),
                "shuffled_prefix": scale_metrics(shuffled, data["triple_counts"][2]),
                "no_registered_prefix": scale_metrics(model(unregistered[prefix], tail), data["triple_counts"][2])}
        reverse = model(base[units[:, 1]], base[units[:, 0]])
        forward = model(base[units[:, 0]], base[units[:, 1]])
        summary["interventions"][arm]["order_change_mean_js"] = float(js(reverse, forward).mean())
        indexes = torch.where(valid)[0][:12]
        examples[arm] = [{"expected_internal_id": int(i), "nearest_ids": distance[i].argsort()[:5].tolist(),
                           "query_from_test_context": query[i].tolist(), "stored": p[i].tolist()} for i in indexes]
    empirical = targets(data["pair_counts"][0])
    summary["lookup"]["empirical_context_reference"] = lookup(query, empirical, valid)
    summary["empirical_context_reference"] = scale_metrics(empirical, counts)
    frequency_order = data["pair_occ"][0].argsort(descending=True)
    rank = torch.empty_like(frequency_order)
    rank[frequency_order] = torch.arange(n, device=args.device)
    summary["frequency_reference"] = {"top1": float((rank[valid] < 1).float().mean()) if bool(valid.any()) else None,
                                      "top5": float((rank[valid] < 5).float().mean()) if bool(valid.any()) else None}
    snapshot(models, opts, args.out / "checkpoint.pt", args.steps)
    summary["reload"] = reload_audit(models, data, n, args.out / "checkpoint.pt", args.seed)
    write_json(args.out / "examples.json", examples)
    return summary


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    contract = {"claim": CLAIM, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "data_sha256": background.sha256(Path(args.data)), "spm_sha256": background.sha256(Path(args.spm_model)),
                "sources": {p.name: background.sha256(p) for p in Path(__file__).parent.glob("*.py")},
                "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": gpu_check()}
    if contract["data_sha256"] != "299134867398720cc6d407eadd6de4fb237812319d113fbe12071758e79d92c8":
        raise RuntimeError("data hash mismatch")
    if contract["spm_sha256"] != "9956eff597852f8c684c4ad23243d15889da6a9b138f8fd025570147324cc731":
        raise RuntimeError("SPM hash mismatch")
    write_json(args.out / "contract.json", contract)
    data = prepare(args)
    data = {k: v.to(args.device) for k, v in data.items()}
    smoke(data, args)
    torch.cuda.empty_cache()
    n = len(data["units"])
    old = n // 2
    models, opts = make_models(old, args.device, args.seed)
    train_targets = targets(data["pair_counts"][0])
    rng = torch.Generator().manual_seed(args.seed)
    active = old
    milestones = {}
    for step in range(1, args.steps + 1):
        if step == args.steps // 2 + 1:
            milestones["append"] = expand(models, opts, data, old, n)
            active = n
            emit({"event": "registry_growth", "old": old, "new": n, "checks": milestones["append"]})
        ids = torch.randint(active, (128,), generator=rng).to(args.device)
        losses = train_step(models, opts, data["base"], data["units"], train_targets, ids)
        if step % 100 == 0:
            gpu_check()
        if step == 1 or step % 1000 == 0 or step in (args.steps // 2, args.steps):
            wake = {"step": step, "active": active, "loss": losses,
                    "valid": evaluation(models, data, active, 1), "gpu": gpu_check(),
                    "seconds": time.monotonic() - start,
                    "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
            with (args.out / "wakes.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(wake, allow_nan=False) + "\n")
            write_json(args.out / "wake_latest.json", wake)
            emit({"event": "wake", **wake})
        if step == args.steps // 2:
            # A fixed before/after forgetting audit, not checkpoint selection.
            milestones["old_test_before_growth"] = evaluation(models, data, old, 2)
            snapshot(models, opts, args.out / "before_growth.pt", step)
    summary = final_audit(models, opts, data, args, old)
    summary.update({"claim": CLAIM, "steps_per_arm": args.steps, "milestones": milestones,
                    "seed": args.seed, "seconds": time.monotonic() - start,
                    "boundaries": ["BPE pairs, not proven semantic units", "fixed background, trained composition and registry",
                                   "test-context identity retrieval is noisy", "no text generation or language claim"]})
    write_json(args.out / "summary.json", summary)
    portable = sorted(p for p in args.out.iterdir() if p.suffix in (".json", ".jsonl"))
    (args.out / "SHA256SUMS").write_text("".join(background.sha256(p) + "  " + p.name + "\n" for p in portable))
    emit({"event": "complete", "steps": args.steps, "seconds": summary["seconds"], "test": summary["test"]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/home/nio/datasets/nio/releases/NioClean-ZHEN-S098-7M-v2/pairs.tsv")
    p.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    p.add_argument("--sentences", type=int, default=200000)
    p.add_argument("--units", type=int, default=512)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261020)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 2 or args.steps % 2:
        p.error("steps must be even and >=2")
    try:
        run(args)
    except Exception as exc:
        if args.out.exists() and not (args.out / "summary.json").exists():
            write_json(args.out / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    main()
