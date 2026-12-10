#!/usr/bin/env python3
"""Search activation-count-scaled bounded residual READ response."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_block_parameter_search_p09 import PredictionModel, event_arrays, perturb_parameters
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, write_json
from s1_predictive_role_treeheap_routes_p08 import collect_sealed_documents, predictive_role_profiles
from s1_single_token_conditional_recursion_p06 import BackoffModel, build_counts, collect_events, select_vocabulary
from s1_treeheap_route_trigram_generalization_p07 import bigram_matrix, build_field, build_tree, routes_at_depth, tune_route


CLAIM = "S1-ACTIVATION-SCALED-READ-P10-C01"


class ResidualReadModel(nn.Module):
    def __init__(self, routes, field, bigram, tau, activation_count, half_life, g_min, gamma):
        super().__init__()
        self.register_buffer("routes", routes.float())
        self.register_buffer("field_value", field.float())
        self.register_buffer("bigram", bigram.float())
        count = activation_count.float()
        gain = g_min + (1.0 - g_min) * half_life / (half_life + count)
        self.register_buffer("gain", gain)
        self.tau = float(tau)
        self.gamma = float(gamma)
        vocab = len(routes)
        self.read_delta = nn.Parameter(torch.zeros(vocab, vocab))
        self.read_bias = nn.Parameter(torch.zeros(vocab))

    def base_log_probability(self, a, b):
        route_a, route_b = self.routes[a], self.routes[b]
        pair = torch.einsum("bi,bj->bij", route_a, route_b).flatten(1)
        mass = self.field_value.sum(1)
        denominator = (pair @ mass).clamp_min(1e-12)
        raw = (pair @ self.field_value) / denominator[:, None]
        weight = denominator / (denominator + self.tau)
        probability = weight[:, None] * raw + (1.0 - weight[:, None]) * self.bigram[b]
        return probability.clamp_min(1e-30).log()

    def forward(self, a, b):
        base = self.base_log_probability(a, b)
        residual = torch.tanh(F.linear(base, self.read_delta, self.read_bias))
        return F.log_softmax(base + self.gamma * self.gain * residual, dim=1)


@torch.no_grad()
def response_metrics(model, baseline, events, unseen, device, batch_size):
    model.eval(); baseline.eval()
    a, b, c = event_arrays(events)
    losses, base_losses, kls = [], [], []
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        ta = torch.from_numpy(a[start:stop]).to(device)
        tb = torch.from_numpy(b[start:stop]).to(device)
        tc = torch.from_numpy(c[start:stop]).to(device)
        current = model(ta, tb)
        reference = baseline(ta, tb)
        losses.append((-current.gather(1, tc[:, None]).squeeze(1)).cpu())
        base_losses.append((-reference.gather(1, tc[:, None]).squeeze(1)).cpu())
        probability = reference.exp()
        kls.append((probability * (reference - current)).sum(1).cpu())
    loss = torch.cat(losses).numpy()
    base_loss = torch.cat(base_losses).numpy()
    kl = torch.cat(kls).numpy()
    return {
        "unseen_delta_nll": float((loss[unseen] - base_loss[unseen]).mean()),
        "overall_delta_nll": float((loss - base_loss).mean()),
        "unseen_kl": float(kl[unseen].mean()),
        "overall_kl": float(kl.mean()),
    }


def sample_responses(factory, baseline, events, unseen, radii, samples, seed, args):
    rows = []
    for radius_index, radius in enumerate(radii):
        for sample in range(samples):
            model = factory().to(args.device)
            generator = torch.Generator().manual_seed(seed + 1000 * radius_index + sample)
            perturb_parameters(model, radius, generator)
            row = response_metrics(model, baseline, events, unseen, args.device, args.batch_size)
            row.update({"radius": radius, "sample": sample})
            rows.append(row)
    return rows


def summarize(rows, radius):
    selected = [row for row in rows if row["radius"] == radius]
    values = [row["unseen_delta_nll"] for row in selected]
    return {
        "samples": len(selected),
        "best_delta_nll": min(values),
        "mean_delta_nll": float(np.mean(values)),
        "worst_delta_nll": max(values),
        "improving_fraction": float(np.mean(np.asarray(values) < 0)),
        "mean_unseen_kl": float(np.mean([row["unseen_kl"] for row in selected])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--start-line", type=int, default=300000)
    parser.add_argument("--split-shift", type=int, default=3)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=3000)
    parser.add_argument("--dev-records", type=int, default=300)
    parser.add_argument("--test-records", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-train-events", type=int, default=200000)
    parser.add_argument("--max-dev-events", type=int, default=50000)
    parser.add_argument("--max-test-events", type=int, default=50000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--route-depth", type=int, default=5)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--profile-alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--ngram-alpha", type=float, default=0.1)
    parser.add_argument("--tau2", type=float, default=100.0)
    parser.add_argument("--tau-grid", default="100,300,1000,3000,10000")
    parser.add_argument("--half-lives", default="100,1000,10000")
    parser.add_argument("--g-mins", default="0,0.01,0.05")
    parser.add_argument("--gammas", default="0.1,0.3,1.0")
    parser.add_argument("--radii", default="0.001,0.01")
    parser.add_argument("--search-samples", type=int, default=4)
    parser.add_argument("--test-samples", type=int, default=16)
    parser.add_argument("--search-events", type=int, default=1024)
    parser.add_argument("--test-events-limit", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    output = Path(args.evidence_dir); output.mkdir(parents=True, exist_ok=True)
    documents, receipts = collect_sealed_documents(args, spacy.load(args.spacy_model))
    vocabulary, token_index, _ = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    dev_events = dev_events[:args.search_events]
    test_events = test_events[:args.test_events_limit]
    dev_unseen = np.asarray([counts["trigram"][(a,b,c)] == 0 for a,b,c in dev_events])
    test_unseen = np.asarray([counts["trigram"][(a,b,c)] == 0 for a,b,c in test_events])
    if int(test_unseen.sum()) < 1000:
        raise RuntimeError(f"insufficient unseen test events={int(test_unseen.sum())}")
    probabilities, weighted, exposure = predictive_role_profiles(train_events, len(vocabulary), args.profile_alpha)
    _tree, leaf_routes = build_tree(probabilities, weighted, exposure, args)
    routes = routes_at_depth(leaf_routes, args.route_depth).to(args.device)
    field = build_field(routes.cpu(), train_events, len(vocabulary), args.device, args.batch_size)
    backoff = BackoffModel(counts, args.ngram_alpha)
    bigram = bigram_matrix(backoff, args.tau2, args.device)
    tau, tau_tuning = tune_route(
        routes.cpu(), field, dev_events, dev_unseen, bigram,
        [float(value) for value in args.tau_grid.split(",")], args,
    )
    baseline = PredictionModel(routes, field, bigram, tau, False, False, False).to(args.device)
    activation_count = torch.from_numpy(counts["unigram"].astype(np.float32)).to(args.device)
    radii = [float(value) for value in args.radii.split(",")]
    largest_radius = max(radii)

    full_factory = lambda: PredictionModel(routes, field, bigram, tau, False, False, True)
    full_dev_rows = sample_responses(
        full_factory, baseline, dev_events, dev_unseen, radii, args.search_samples,
        args.seed + 10000, args,
    )
    candidates = []
    for half_life, g_min, gamma in itertools.product(
        [float(v) for v in args.half_lives.split(",")],
        [float(v) for v in args.g_mins.split(",")],
        [float(v) for v in args.gammas.split(",")],
    ):
        factory = lambda h=half_life, g=g_min, m=gamma: ResidualReadModel(
            routes, field, bigram, tau, activation_count, h, g, m,
        )
        rows = sample_responses(
            factory, baseline, dev_events, dev_unseen, radii, args.search_samples,
            args.seed + 20000 + len(candidates) * 100, args,
        )
        summary = summarize(rows, largest_radius)
        candidates.append({
            "half_life": half_life, "g_min": g_min, "gamma": gamma,
            "rows": rows, "largest_radius": summary,
            "eligible": min(row["unseen_delta_nll"] for row in rows) <= -0.001,
        })
    eligible = [row for row in candidates if row["eligible"]]
    pool = eligible if eligible else candidates
    selected = min(pool, key=lambda row: row["largest_radius"]["worst_delta_nll"])
    selected_factory = lambda: ResidualReadModel(
        routes, field, bigram, tau, activation_count, selected["half_life"],
        selected["g_min"], selected["gamma"],
    )
    full_test_rows = sample_responses(
        full_factory, baseline, test_events, test_unseen, radii, args.test_samples,
        args.seed + 30000, args,
    )
    selected_test_rows = sample_responses(
        selected_factory, baseline, test_events, test_unseen, radii, args.test_samples,
        args.seed + 40000, args,
    )
    full_test = summarize(full_test_rows, largest_radius)
    selected_test = summarize(selected_test_rows, largest_radius)
    identity_model = selected_factory().to(args.device)
    identity = response_metrics(identity_model, baseline, test_events, test_unseen, args.device, args.batch_size)
    gates = {
        "P0_contract": bool(
            int(test_unseen.sum()) >= 1000
            and abs(identity["unseen_delta_nll"]) <= 1e-7
            and math.isfinite(selected_test["worst_delta_nll"])
        ),
        "P1_candidate_worst_below_0_1": selected_test["worst_delta_nll"] < 0.1,
        "P2_worst_at_least_5x_smaller_than_full": selected_test["worst_delta_nll"] * 5 <= full_test["worst_delta_nll"],
        "P3_retains_improvement_ge_0_001": selected_test["best_delta_nll"] <= -0.001,
        "P4_mean_kl_lower_than_full": selected_test["mean_unseen_kl"] < full_test["mean_unseen_kl"],
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": receipts,
            "vocabulary_size": len(vocabulary),
            "train_events": len(train_events),
            "dev_events_used": len(dev_events),
            "test_events_used": len(test_events),
            "test_unseen_exact": int(test_unseen.sum()),
        },
        "selected_tau": tau,
        "tau_tuning": tau_tuning,
        "full_read_dev": {"rows": full_dev_rows, "largest_radius": summarize(full_dev_rows, largest_radius)},
        "candidate_search": candidates,
        "selected_candidate": {key: selected[key] for key in ("half_life", "g_min", "gamma", "largest_radius", "eligible")},
        "sealed_test": {
            "identity": identity,
            "full_read": {"rows": full_test_rows, "largest_radius": full_test},
            "selected_candidate": {"rows": selected_test_rows, "largest_radius": selected_test},
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "vocabulary.json", {"tokens": vocabulary})
    files = [output / "summary.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps({
        "status": summary["status"], "selected": summary["selected_candidate"],
        "full_test": full_test, "candidate_test": selected_test,
        "gates": gates, "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
