#!/usr/bin/env python3
"""Test a frozen TreeHeap embedding as the leaf prior of a probabilistic FOLD."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, write_json
from s1_predictive_role_treeheap_routes_p08 import collect_sealed_documents
from s1_single_token_conditional_recursion_p06 import build_counts, collect_events, select_vocabulary
from s1_treeheap_route_trigram_generalization_p07 import build_tree, context_profiles


CLAIM = "S1-EMBEDDING-PROBABILISTIC-FOLD-HANDOFF-P12-C01"


def arrays(events):
    value = np.asarray(events, dtype=np.int64)
    return value[:, 0], value[:, 1], value[:, 2]


class ProbabilisticFold(nn.Module):
    def __init__(self, embedding, token_frequency, emission_alpha, seed):
        super().__init__()
        embedding = embedding.float().clamp_min(1e-12)
        embedding = embedding / embedding.sum(1, keepdim=True)
        self.register_buffer("embedding", embedding)
        vocab, width = embedding.shape
        prior = torch.as_tensor(token_frequency, dtype=torch.float32).clamp_min(0)
        prior = (prior + emission_alpha) / (prior.sum() + emission_alpha * vocab)
        rho = (prior[:, None] * embedding).sum(0).clamp_min(1e-12)
        emission = embedding.T * prior[None, :] / rho[:, None]
        emission = emission / emission.sum(1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("base_emission_log", emission.clamp_min(1e-12).log())
        generator = torch.Generator().manual_seed(seed)
        self.fold_logits = nn.Parameter(torch.randn(width, width, width, generator=generator) * 1e-3)
        self.emission_delta = nn.Parameter(torch.zeros(width, vocab))

    def parent(self, a, b):
        left = self.embedding[a]
        right = self.embedding[b]
        joint = torch.einsum("bi,bj->bij", left, right)
        transition = torch.softmax(self.fold_logits, dim=0)
        parent = torch.einsum("bij,kij->bk", joint, transition)
        return parent / parent.sum(1, keepdim=True).clamp_min(1e-12)

    def emission(self):
        return torch.softmax(self.base_emission_log + self.emission_delta, dim=1)

    def forward(self, a, b, uniform_parent=False):
        if uniform_parent:
            width = self.embedding.shape[1]
            parent = torch.full((len(a), width), 1.0 / width, device=a.device)
        else:
            parent = self.parent(a, b)
        probability = parent @ self.emission()
        return probability.clamp_min(1e-30).log(), parent


def metric(losses, predictions, mask):
    if not mask.any():
        return {"events": 0}
    selected = losses[mask]
    return {
        "events": int(mask.sum()),
        "nll": float(selected.mean()),
        "ppl": float(math.exp(min(50.0, float(selected.mean())))),
        "top1": float((predictions[mask] == 1).mean()),
    }


@torch.no_grad()
def evaluate(model, events, unseen, device, batch_size, shuffled_first=None, uniform_parent=False):
    a, b, c = arrays(events)
    if shuffled_first is not None:
        a = np.asarray(shuffled_first, dtype=np.int64)
    losses, correct, parents = [], [], []
    model.eval()
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        ta = torch.from_numpy(a[start:stop]).to(device)
        tb = torch.from_numpy(b[start:stop]).to(device)
        tc = torch.from_numpy(c[start:stop]).to(device)
        logp, parent = model(ta, tb, uniform_parent=uniform_parent)
        losses.append((-logp.gather(1, tc[:, None]).squeeze(1)).cpu())
        correct.append((logp.argmax(1) == tc).cpu())
        parents.append(parent.cpu())
    loss = torch.cat(losses).numpy()
    hit = torch.cat(correct).numpy().astype(np.float64)
    parent = torch.cat(parents)
    all_mask = np.ones(len(events), dtype=bool)
    def block(mask):
        if not mask.any():
            return {"events": 0}
        score = loss[mask]
        return {
            "events": int(mask.sum()),
            "nll": float(score.mean()),
            "ppl": float(math.exp(min(50.0, float(score.mean())))),
            "top1": float(hit[mask].mean()),
        }
    entropy = -(parent.clamp_min(1e-30) * parent.clamp_min(1e-30).log()).sum(1)
    entropy = entropy / math.log(parent.shape[1])
    return {
        "overall": block(all_mask),
        "unseen_exact": block(unseen),
        "seen_exact": block(~unseen),
        "parent": {
            "mean_normalized_entropy": float(entropy.mean()),
            "mean_coordinate_std": float(parent.std(0, unbiased=False).mean()),
            "normalization_max_abs": float((parent.sum(1) - 1.0).abs().max()),
        },
    }


def train_arm(name, embedding, frequency, train_events, batches, dev_events, dev_unseen,
              test_events, test_unseen, args):
    torch.manual_seed(args.seed)
    model = ProbabilisticFold(embedding, frequency, args.emission_alpha, args.seed + 701).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    a, b, c = arrays(train_events)
    baseline = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
    best_nll = baseline["unseen_exact"]["nll"]
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    trace = [{"step": 0, "dev": baseline}]
    finite = True
    for step, rows in enumerate(batches, 1):
        ta = torch.from_numpy(a[rows]).to(args.device)
        tb = torch.from_numpy(b[rows]).to(args.device)
        tc = torch.from_numpy(c[rows]).to(args.device)
        optimizer.zero_grad(set_to_none=True)
        logp, _parent = model(ta, tb)
        loss = F.nll_loss(logp, tc)
        if not torch.isfinite(loss):
            finite = False
            break
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        if not torch.isfinite(gradient_norm):
            finite = False
            break
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            dev = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
            trace.append({
                "step": step,
                "train_nll": float(loss.detach().cpu()),
                "gradient_norm": float(gradient_norm.detach().cpu()),
                "dev": dev,
            })
            score = dev["unseen_exact"]["nll"]
            if score < best_nll:
                best_nll = score
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    test = evaluate(model, test_events, test_unseen, args.device, args.batch_size)
    return model, {
        "name": name,
        "finite": finite,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "best_step": best_step,
        "initial_dev_unseen_nll": trace[0]["dev"]["unseen_exact"]["nll"],
        "best_dev_unseen_nll": best_nll,
        "trace": trace,
        "test": test,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--start-line", type=int, default=450000)
    parser.add_argument("--split-shift", type=int, default=11)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=1200)
    parser.add_argument("--dev-records", type=int, default=160)
    parser.add_argument("--test-records", type=int, default=160)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--context-budget", type=int, default=96)
    parser.add_argument("--context-window", type=int, default=3)
    parser.add_argument("--max-train-events", type=int, default=80000)
    parser.add_argument("--max-dev-events", type=int, default=20000)
    parser.add_argument("--max-test-events", type=int, default=20000)
    parser.add_argument("--leaves", type=int, default=16)
    parser.add_argument("--seed-tokens", type=int, default=32)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--profile-alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--emission-alpha", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    documents, receipts = collect_sealed_documents(args, spacy.load(args.spacy_model))
    vocabulary, token_index, frequency_counter = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    dev_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in dev_events])
    test_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in test_events])
    if int(test_unseen.sum()) < 1000 or int(dev_unseen.sum()) < 500:
        raise RuntimeError(f"insufficient unseen events dev={int(dev_unseen.sum())} test={int(test_unseen.sum())}")

    profile, weighted, token_frequency, contexts = context_profiles(
        documents["train"], token_index, args.context_budget, args.context_window, args.profile_alpha,
    )
    tree, context_embedding = build_tree(profile, weighted, token_frequency, args)
    generator = torch.Generator().manual_seed(args.seed + 101)
    permuted_embedding = context_embedding[torch.randperm(len(context_embedding), generator=generator)]
    uniform_embedding = torch.full_like(context_embedding, 1.0 / args.leaves)
    frequency = np.asarray([frequency_counter[token] for token in vocabulary], dtype=np.float32)
    rng = np.random.default_rng(args.seed + 301)
    batches = rng.integers(0, len(train_events), size=(args.steps, args.train_batch_size))

    arms = {}
    models = {}
    for name, embedding in (
        ("context_embedding", context_embedding),
        ("permuted_embedding", permuted_embedding),
        ("uniform_embedding", uniform_embedding),
    ):
        model, result = train_arm(
            name, embedding, frequency, train_events, batches, dev_events, dev_unseen,
            test_events, test_unseen, args,
        )
        models[name] = model
        arms[name] = result

    context_model = models["context_embedding"]
    test_a, _test_b, _test_c = arrays(test_events)
    shuffled = test_a.copy()
    np.random.default_rng(args.seed + 401).shuffle(shuffled)
    controls = {
        "shuffled_first": evaluate(
            context_model, test_events, test_unseen, args.device, args.batch_size,
            shuffled_first=shuffled,
        ),
        "uniform_parent": evaluate(
            context_model, test_events, test_unseen, args.device, args.batch_size,
            uniform_parent=True,
        ),
    }
    aligned = arms["context_embedding"]
    random_arm = arms["permuted_embedding"]
    aligned_unseen = aligned["test"]["unseen_exact"]["nll"]
    gates = {
        "P0_contract": bool(
            all(row["finite"] for row in arms.values())
            and int(test_unseen.sum()) >= 1000
            and aligned["test"]["parent"]["normalization_max_abs"] <= 1e-6
        ),
        "P1_trains_after_step0_gain_ge_0_01": bool(
            aligned["best_step"] > 0
            and aligned["initial_dev_unseen_nll"] - aligned["best_dev_unseen_nll"] >= 0.01
        ),
        "P2_beats_permuted_ge_0_005": random_arm["test"]["unseen_exact"]["nll"] - aligned_unseen >= 0.005,
        "P3_shuffle_damage_ge_0_005": controls["shuffled_first"]["unseen_exact"]["nll"] - aligned_unseen >= 0.005,
        "P4_uniform_parent_damage_ge_0_005": controls["uniform_parent"]["unseen_exact"]["nll"] - aligned_unseen >= 0.005,
        "P5_parent_variation_ge_1e_4": aligned["test"]["parent"]["mean_coordinate_std"] >= 1e-4,
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "boundary": "Frozen corpus-context embedding to probabilistic trigram FOLD smoke; no translation or free generation.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": receipts,
            "vocabulary_size": len(vocabulary),
            "context_size": len(contexts),
            "train_events": len(train_events),
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "dev_unseen_exact": int(dev_unseen.sum()),
            "test_unseen_exact": int(test_unseen.sum()),
            "embedding_leaf_utilization": float((context_embedding.argmax(1).bincount(minlength=args.leaves) > 0).float().mean()),
            "tree_root_mass": float(tree.mass[0]),
        },
        "arms": arms,
        "controls": controls,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "vocabulary.json", {"tokens": vocabulary, "contexts": contexts})
    files = [output / "summary.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps({
        "status": summary["status"],
        "material": summary["material"],
        "arms": {name: {
            "best_step": row["best_step"],
            "best_dev_unseen_nll": row["best_dev_unseen_nll"],
            "test": row["test"],
        } for name, row in arms.items()},
        "controls": controls,
        "gates": gates,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
