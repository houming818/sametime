"""Fixed-budget, real-corpus transfer of T0 probability embeddings into 096."""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import sentencepiece as spm
import torch
from torch import nn

import s3_tree_qk_path_full_corpus as full
import s3_tree_qk_path_encoding_smoke as qk
import s1_multiscale_probability_embedding_t0 as falling


ARMS = ("ordinary", "falling", "random_tree")
CLAIM = "S3-QK-FALLING-EMBEDDING-TRANSFER-A01"


class ProbabilityEmbedding(nn.Module):
    def __init__(self, probability, dim):
        super().__init__()
        self.logits = nn.Embedding.from_pretrained(probability.clamp_min(1e-12).log(), freeze=False)
        self.project = nn.Linear(probability.shape[1], dim, bias=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, ids):
        return self.norm(self.project(self.logits(ids).softmax(-1).sqrt()))


def gpu_check():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=power.limit,temperature.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).strip()
    if len(raw.splitlines()) != 1 or abs(float(raw.split(",")[0]) - 270) > 0.1:
        raise RuntimeError(f"GPU power contract changed: {raw}")
    return raw


def models_for(args, fields, vocab, pad):
    models, hashes = {}, {}
    for arm in ARMS:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = qk.TreeQKModel("qk_learned_path", vocab, args.dim, args.hidden,
                               args.heap_width, pad)
        if arm != "ordinary":
            model.encoder.embedding = ProbabilityEmbedding(fields[arm].clone(), args.dim)
        models[arm] = model.to(args.device)
        hashes[arm] = qk.state_hash((k, v) for k, v in model.state_dict().items()
                                    if not k.startswith("encoder.embedding."))
    if len(set(hashes.values())) != 1:
        raise RuntimeError("non-embedding initialization mismatch")
    optimizers = {a: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0)
                  for a, m in models.items()}
    return models, optimizers, hashes


def stream(args, processor, excluded):
    return full.iter_full_batches(Path(args.data), processor, excluded, args,
                                  {"cursor": 0, "byte_offset": 0})


def build_fields(args, processor, excluded, vocab):
    started = time.time()
    rows = []
    for _, _, pairs, _ in stream(args, processor, excluded):
        rows.extend(pairs)
        if len(rows) >= args.background_rows:
            rows = rows[:args.background_rows]
            break
    if len(rows) != args.background_rows:
        raise RuntimeError("insufficient background training rows")
    source = [s[:-1] for s, _ in rows]  # Exclude appended EOS from co-occurrence.
    ids = np.concatenate([np.asarray(s, dtype=np.int64) for s in source])
    frequency = np.bincount(ids, minlength=vocab)
    eligible = np.flatnonzero(frequency)
    eligible = eligible[eligible > 2]
    context_ids = eligible[np.argsort(-frequency[eligible], kind="stable")[:args.contexts]]
    if len(context_ids) != args.contexts:
        raise RuntimeError("insufficient observed context tokens")
    mapping = np.full(vocab, -1, dtype=np.int64)
    mapping[context_ids] = np.arange(args.contexts)
    counts = np.zeros((vocab, args.contexts), dtype=np.float32)
    targets, contexts = [], []
    for index, sentence in enumerate(source):
        for t, token in enumerate(sentence):
            for j in range(max(0, t - 4), min(len(sentence), t + 5)):
                context = mapping[sentence[j]]
                if j != t and context >= 0:
                    targets.append(token)
                    contexts.append(context)
        if len(targets) >= 500000 or index == len(source) - 1:
            np.add.at(counts, (targets, contexts), 1)
            targets.clear()
            contexts.clear()
        if (index + 1) % 50000 == 0:
            print(json.dumps({"event": "background_counts", "rows": index + 1}), flush=True)
    counts_t = torch.from_numpy(counts).to(args.device)
    features, mass = falling.context_features(counts_t, 0.1)
    assignment, split_trace = falling.learned_leaf_assignment(features, mass, 4, 12)
    randomized = falling.random_leaf_assignment(args.contexts, 16, args.seed + 1,
                                               torch.device(args.device))
    fields = {"falling": falling.aggregate_by_leaf(counts_t, assignment, 16, 0.1).float().cpu(),
              "random_tree": falling.aggregate_by_leaf(counts_t, randomized, 16, 0.1).float().cpu()}
    observed = counts.sum(1) > 0
    for field in fields.values():
        if not bool(torch.isfinite(field).all()) or not torch.allclose(field.sum(-1), torch.ones(vocab)):
            raise RuntimeError("invalid probability field")
    meta = {"rows": len(rows), "selected_pairs_sha256": qk.selected_rows_hash(rows),
            "context_ids": context_ids.tolist(), "split_trace": split_trace,
            "observed_token_ids": int(observed.sum()), "vocab_including_pad": vocab,
            "source_token_coverage": float(frequency[observed].sum() / frequency.sum()),
            "seconds": time.time() - started,
            "field_hashes": {a: qk.state_hash([("field", f)]) for a, f in fields.items()}}
    torch.save({"fields": fields, "assignment": assignment.cpu(),
                "random_assignment": randomized.cpu(), "meta": meta}, args.evidence_dir / "background.pt")
    full.write_json(args.evidence_dir / "background.json", meta)
    print(json.dumps({"event": "background_complete", "observed_token_ids": int(observed.sum()),
                      "coverage": meta["source_token_coverage"], "seconds": meta["seconds"]}), flush=True)
    return fields, meta


def train_batch(models, optimizers, batch, args, pad, bos, lr):
    source, length, target, _ = batch
    source, length, target = source.to(args.device), length.to(args.device), target.to(args.device)
    losses = {}
    for arm in ARMS:
        model = models[arm]
        model.train()
        full.set_lr(optimizers[arm], lr)
        logits, _ = model.teacher(source, length, target, bos)
        loss = qk.base.ce(logits, target, pad)
        optimizers[arm].zero_grad(set_to_none=True)
        loss.backward()
        if not math.isfinite(float(loss.detach())) or not qk.prior.finite_gradients(model):
            raise RuntimeError(f"non-finite loss/gradient: {arm}")
        if arm != "ordinary" and model.encoder.embedding.logits.weight.grad is None:
            raise RuntimeError("probability embedding disconnected from loss")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizers[arm].step()
        losses[arm] = float(loss.detach())
    return losses


def snapshot(models, optimizers, step, contract, path):
    full.save_checkpoint(path, {"claim": CLAIM, "step": step, "contract": contract,
        "models": {a: m.state_dict() for a, m in models.items()},
        "optimizers": {a: o.state_dict() for a, o in optimizers.items()}})


@torch.no_grad()
def reload_audit(models, fields, args, vocab, pad, bos, rows, checkpoint):
    source, length, target, _ = qk.base.collate(pad)(rows)
    source, length, target = source.to(args.device), length.to(args.device), target.to(args.device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored, _, _ = models_for(args, fields, vocab, pad)
    errors = {}
    for arm in ARMS:
        models[arm].eval()
        restored[arm].eval()
        restored[arm].load_state_dict(payload["models"][arm], strict=True)
        a, _ = models[arm].teacher(source, length, target, bos)
        b, _ = restored[arm].teacher(source, length, target, bos)
        errors[arm] = float((a - b).abs().max())
        if errors[arm] != 0:
            raise RuntimeError(f"reload mismatch {arm}: {errors[arm]}")
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--background-rows", type=int, default=200000)
    parser.add_argument("--contexts", type=int, default=512)
    args = parser.parse_args()
    if (args.evidence_dir / "contract.json").exists():
        raise RuntimeError("refuse to overwrite existing evidence")
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    if args.steps < 1 or args.background_rows < 64 or args.contexts < 16:
        raise ValueError("invalid training/background budget")
    settings = dict(data="/home/nio/datasets/nio/releases/NioClean-ZHEN-S098-7M-v2/pairs.tsv",
        eval_data="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv",
        spm_model="/home/nio/datasets/wmt_massive/sp_bpe_massive.model",
        expected_rows=full.EXPECTED_ROWS, expected_eval_sha256=full.EXPECTED_EVAL_SHA256,
        seed=20261017, dim=96, hidden=96, heap_width=32, target_cap=64, batch_size=64,
        eval_batch_size=64, raw_chunk=2048, tokenizer_threads=8, device="cuda",
        lr=3e-4, min_lr=3e-5, warmup_steps=1000, audit_batches=8, generation_samples=128)
    for key, value in settings.items():
        setattr(args, key, value)
    torch.set_num_threads(8)
    gpu = gpu_check()
    if qk.sha256_file(Path(args.data)) != full.EXPECTED_SHA256:
        raise RuntimeError("corpus hash mismatch")
    processor = spm.SentencePieceProcessor(model_file=args.spm_model)
    vocab, pad = processor.get_piece_size() + 1, processor.get_piece_size()
    bos, eos = processor.bos_id(), processor.eos_id()
    valid, test, excluded, selection, evaluation_hash = full.build_evaluation(processor, args)
    fields, background = build_fields(args, processor, excluded, vocab)
    models, optimizers, hashes = models_for(args, fields, vocab, pad)
    contract = {"claim": CLAIM, "config": vars(args) | {"evidence_dir": str(args.evidence_dir)},
        "data_sha256": full.EXPECTED_SHA256, "evaluation_sha256": evaluation_hash,
        "tokenizer_sha256": qk.sha256_file(Path(args.spm_model)), "background": background,
        "non_embedding_initial_hashes": hashes, "gpu_start": gpu,
        "parameters": {a: qk.parameter_count(m) for a, m in models.items()},
        "source_sha256": {p.name: qk.sha256_file(p) for p in Path(__file__).parent.glob("*.py")}}
    full.write_json(args.evidence_dir / "contract.json", contract)
    smoke_losses = []
    for step, (_, _, rows, _) in enumerate(stream(args, processor, excluded), 1):
        if not rows:
            continue
        smoke_losses.append(train_batch(models, optimizers, qk.base.collate(pad)(rows), args, pad, bos, args.lr))
        if step == 64:
            break
    if len(smoke_losses) != 64:
        raise RuntimeError("incomplete smoke")
    smoke_checkpoint = args.evidence_dir / "smoke.pt"
    snapshot(models, optimizers, 64, contract, smoke_checkpoint)
    smoke = {"steps": 64, "losses": smoke_losses,
             "reload": reload_audit(models, fields, args, vocab, pad, bos, test[:8], smoke_checkpoint)}
    full.write_json(args.evidence_dir / "smoke.json", smoke)
    print(json.dumps({"event": "smoke_passed", "reload": smoke["reload"]}), flush=True)
    del models, optimizers
    torch.cuda.empty_cache()
    models, optimizers, hashes = models_for(args, fields, vocab, pad)
    if hashes != contract["non_embedding_initial_hashes"]:
        raise RuntimeError("formal reset failed")
    valid_loader = full.make_eval_loader(valid, 64, pad)
    started = time.time()
    collate = qk.base.collate(pad)
    processed = tokens = 0
    for step, (cursor, offset, rows, counts) in enumerate(stream(args, processor, excluded), 1):
        if not rows:
            continue
        batch = collate(rows)
        losses = train_batch(models, optimizers, batch, args, pad, bos,
                             full.learning_rate(step, args.steps, args))
        processed += len(rows)
        tokens += int(batch[2].ne(pad).sum())
        if step % 100 == 0:
            gpu_check()
        if step % 500 == 0:
            print(json.dumps({"event": "progress", "step": step, "cursor": cursor,
                              "seconds": time.time() - started}), flush=True)
        if step == 1 or step % 5000 == 0 or step == args.steps:
            wake = {"event": "wake", "step": step, "cursor": cursor,
                "processed_examples": processed, "processed_tokens": tokens, "counts": counts,
                "train_last_batch_nll": losses, "gpu": gpu_check(),
                "valid_nll": {a: full.validation_nll(m, valid_loader, args, pad, bos)
                              for a, m in models.items()}, "seconds": time.time() - started}
            full.append_jsonl(args.evidence_dir / "wakes.jsonl", wake)
            full.write_json(args.evidence_dir / "wake_latest.json", wake)
            snapshot(models, optimizers, step, contract, args.evidence_dir / "checkpoint_latest.pt")
            print(json.dumps(wake), flush=True)
        if step == args.steps:
            break
    if step != args.steps:
        raise RuntimeError("incomplete fixed budget")
    results, examples = {}, {}
    test_loader = full.make_eval_loader(test, 64, pad)
    gen_loader = full.make_eval_loader(test[:128], 64, pad)
    cfg = SimpleNamespace(device=args.device)
    for arm, model in models.items():
        measured = qk.prior.evaluate(model, test_loader, cfg, pad, bos, eos, processor)
        generated = qk.prior.evaluate(model, gen_loader, cfg, pad, bos, eos, processor, generate=True)
        examples[arm] = generated.pop("examples", [])
        changed = {}
        for name in ("source_shuffle", "path_zero", "uniform"):
            other = qk.prior.evaluate(model, test_loader, cfg, pad, bos, eos, processor, intervention=name)
            changed[name] = {"nll": other["nll"], "damage": other["nll"] - measured["nll"]}
        results[arm] = {"test": measured, "generation": generated, "interventions": changed,
                       "repetition": qk.repetition_audit(model, test, args, pad, bos, eos,)}
    reload = reload_audit(models, fields, args, vocab, pad, bos, test[:8], args.evidence_dir / "checkpoint_latest.pt")
    full.write_json(args.evidence_dir / "summary.json", {"claim": CLAIM, "steps": step,
        "results": results, "reload": reload, "seconds": time.time() - started,
        "boundary": "single-seed transfer; not STOP, not learned discrete tree, not energy superiority"})
    full.write_json(args.evidence_dir / "examples.json", examples)
    files = sorted(p for p in args.evidence_dir.iterdir() if p.suffix in (".json", ".jsonl"))
    (args.evidence_dir / "SHA256SUMS").write_text("".join(
        f"{qk.sha256_file(p)}  {p.name}\n" for p in files), encoding="ascii")
    print(json.dumps({"event": "complete", "results": results}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
