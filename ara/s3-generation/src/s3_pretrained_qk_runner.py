"""Staged four-arm QK experiment runner. Formal launch requires separate audit."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import s1_pretrained_checkpoint
import s1_pretrained_corpus
import s1_pretrained_embedding_io
import s1_pretrained_gpu_health
import s1_pretrained_manifest
import s1_pretrained_matrix_view
import s1_pretrained_training_loop
import s3_pretrained_matrix_encoder_adapter
import s3_tree_qk_path_encoding_smoke
import s2_adaptive_lifting_wmt
import s2_lifting_pump_wmt
import s3_wmt_treeheap_seq2seq

from s1_pretrained_checkpoint import restore_checkpoint
from s1_pretrained_corpus import prepare_windows, fingerprint_windows, validate_windows
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_gpu_health import read_health
from s1_pretrained_matrix_view import matrix_leaf_view
from s1_pretrained_manifest import sha256_file
from s1_pretrained_training_loop import train_updates
from s3_pretrained_matrix_encoder_adapter import NextTokenQK, install_frozen_input
from s3_tree_qk_path_encoding_smoke import TreeQKModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps-per-arm", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--valid-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    if args.steps_per_arm <= 0:
        raise ValueError("steps per arm must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start_file = out / "start_time.json"
    if start_file.exists():
        started_at = json.loads(start_file.read_text(encoding="utf-8"))["unix_seconds"]
    else:
        started_at = time.time()
        start_file.write_text(json.dumps({"unix_seconds": started_at}), encoding="utf-8")

    def record_progress(arm, step, elapsed, state):
        wall_seconds = time.time() - started_at
        progress = {"arm": arm, "checkpoint_step": step, "arm_train_seconds": elapsed,
                    "wall_seconds": wall_seconds, "deadline_exceeded": wall_seconds >= 72 * 3600,
                    "state": state, "updated_unix_seconds": time.time()}
        temporary = out / "progress.json.tmp"
        temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        os.replace(temporary, out / "progress.json")

    read_health()
    tokenizer, pretrained = load_frozen_marian_input(args.snapshot)
    snapshot = Path(args.snapshot)
    material_hashes = {name: sha256_file(snapshot / name) for name in
                       ("pytorch_model.bin", "source.spm", "vocab.json", "tokenizer_config.json", "config.json")}
    material_hashes["corpus"] = sha256_file(args.corpus)
    source_modules = (s1_pretrained_checkpoint, s1_pretrained_corpus,
                      s1_pretrained_embedding_io, s1_pretrained_gpu_health,
                      s1_pretrained_manifest, s1_pretrained_matrix_view, s1_pretrained_training_loop,
                      s3_pretrained_matrix_encoder_adapter, s3_tree_qk_path_encoding_smoke,
                      s2_adaptive_lifting_wmt, s2_lifting_pump_wmt, s3_wmt_treeheap_seq2seq)
    source_hashes = {module.__name__: sha256_file(module.__file__) for module in source_modules}
    source_hashes["runner"] = sha256_file(__file__)
    samples, scanned = prepare_windows(args.corpus, tokenizer, dict(train=args.train_size,
                                       valid=args.valid_size, test=args.test_size))
    validate_windows(samples, len(tokenizer))
    fingerprints = fingerprint_windows(samples)
    train = torch.tensor(samples["train"], dtype=torch.long)
    valid = torch.tensor(samples["valid"], dtype=torch.long)
    test = torch.tensor(samples["test"], dtype=torch.long)
    torch.manual_seed(args.seed)
    base = TreeQKModel("qk_learned_path", len(tokenizer), 64, 64, 8, tokenizer.pad_token_id)
    install_frozen_input(base, pretrained.weight, 64, matrix_leaf_view, "original")
    initial = {key: value.detach().clone() for key, value in base.state_dict().items()}
    arms = (("pretrained_original", "original"), ("pretrained_constant", "constant"),
            ("pretrained_sincos", "sincos"), ("random_original", "original"))
    for arm, mode in arms:
        model = TreeQKModel("qk_learned_path", len(tokenizer), 64, 64, 8, tokenizer.pad_token_id)
        install_frozen_input(model, pretrained.weight, 64, matrix_leaf_view, mode)
        model.load_state_dict(initial)
        if arm == "random_original":
            generator = torch.Generator().manual_seed(args.seed + 1)
            random_table = torch.randn(pretrained.weight.shape, generator=generator) * pretrained.weight.std()
            model.encoder.embedding.embedding = torch.nn.Embedding.from_pretrained(random_table, freeze=False)
        predictor = NextTokenQK(model, tokenizer.eos_token_id).cuda()
        optimizer = torch.optim.AdamW((p for p in predictor.parameters() if p.requires_grad), lr=0.001)
        path = out / (arm + ".pt")
        metadata = {"arm": arm, "view": mode, "split_hashes": fingerprints,
                    "seed": args.seed, "snapshot": args.snapshot, "corpus": args.corpus,
                    "batch": args.batch, "steps_per_arm": args.steps_per_arm,
                    "material_hashes": material_hashes, "source_hashes": source_hashes}
        step, elapsed = 0, 0.0
        if path.exists():
            step, _, elapsed = restore_checkpoint(path, predictor, optimizer, metadata)
        record_progress(arm, step, elapsed, "training")
        train_updates(predictor, optimizer, train, mode, step, args.steps_per_arm,
                      args.batch, args.seed + 3, path, metadata, read_health,
                      checkpoint_every=10000, elapsed_seconds=elapsed,
                      progress_callback=lambda current_step, seconds: record_progress(arm, current_step, seconds, "training"))
        step, _, elapsed = restore_checkpoint(path, predictor, optimizer, metadata)
        loss_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(valid), args.batch):
                rows = valid[start:start + args.batch].cuda()
                loss_sum += float(F.cross_entropy(predictor(rows[:, :8], mode), rows[:, 8], reduction="sum"))
        test_losses = []
        with torch.no_grad():
            for start in range(0, len(test), args.batch):
                rows = test[start:start + args.batch].cuda()
                test_losses.extend(F.cross_entropy(predictor(rows[:, :8], mode), rows[:, 8], reduction="none").cpu().tolist())
        result = {"arm": arm, "step": step, "elapsed": elapsed, "valid_nll": loss_sum / len(valid),
                  "test_nll": sum(test_losses) / len(test_losses),
                  "scanned": scanned, "metadata": metadata, "health": read_health()}
        (out / (arm + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / (arm + ".test_losses.json")).write_text(json.dumps(test_losses), encoding="utf-8")
        print(json.dumps(result), flush=True)
        record_progress(arm, step, elapsed, "arm_complete")
    record_progress(arm, step, elapsed, "complete")


if __name__ == "__main__":
    main()
