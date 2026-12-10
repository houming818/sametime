"""Real text fixed-window pretrained input and historical QK READ integration."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from s1_pretrained_corpus import prepare_windows
from s1_pretrained_checkpoint import save_checkpoint, restore_checkpoint
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_matrix_view import matrix_leaf_view
from s3_pretrained_matrix_encoder_adapter import install_frozen_input
from s3_tree_qk_path_encoding_smoke import TreeQKModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261106)
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    records, scanned = prepare_windows(args.corpus, tokenizer, dict(train=128, valid=16, test=16))
    pad = tokenizer.pad_token_id
    bos = tokenizer.eos_token_id
    windows = torch.tensor(records["train"], dtype=torch.long)
    if (windows[:, :8] == pad).any():
        raise RuntimeError("padding appears in fixed input windows")
    baseline = TreeQKModel("qk_learned_path", len(tokenizer), 64, 64, 8, pad)
    baseline = install_frozen_input(baseline, embedding.weight, 64, matrix_leaf_view, "original")
    initial = {k: v.detach().clone() for k, v in baseline.state_dict().items()}
    results = {}
    for arm, mode in (("pretrained_original", "original"), ("pretrained_constant", "constant"),
                      ("pretrained_sincos", "sincos"), ("random_original", "original")):
        model = TreeQKModel("qk_learned_path", len(tokenizer), 64, 64, 8, pad)
        install_frozen_input(model, embedding.weight, 64, matrix_leaf_view, mode)
        model.load_state_dict(initial)
        if arm == "random_original":
            random_table = torch.randn(embedding.weight.shape, generator=torch.Generator().manual_seed(20261107)) * embedding.weight.std()
            model.encoder.embedding.embedding = torch.nn.Embedding.from_pretrained(random_table, freeze=False)
        model.cuda()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
        batch = windows[:8].cuda()
        source, target = batch[:, :8], batch[:, 8:9]
        lengths = torch.full((len(batch),), 8, device="cuda", dtype=torch.long)
        logits, entropy = model.teacher(source, lengths, target, bos)
        loss = F.cross_entropy(logits[:, 0], target[:, 0])
        loss.backward()
        if (model.encoder.embedding.embedding.weight.grad is not None) != (arm == "random_original") or not torch.isfinite(loss):
            raise RuntimeError("frozen table or finite loss check failed")
        for name in ("projection",):
            if not torch.isfinite(getattr(model.encoder.embedding, name).weight.grad).all():
                raise RuntimeError("invalid projection gradient")
        optimizer.step()
        path = out / (arm + ".pt")
        save_checkpoint(path, model, optimizer, 1, 8, 0.0, {"arm": arm})
        restored = TreeQKModel("qk_learned_path", len(tokenizer), 64, 64, 8, pad)
        install_frozen_input(restored, embedding.weight, 64, matrix_leaf_view, mode)
        if arm == "random_original":
            restored.encoder.embedding.embedding.weight.requires_grad_(True)
        restored.cuda()
        restored_optimizer = torch.optim.AdamW((p for p in restored.parameters() if p.requires_grad), lr=0.001)
        restore_checkpoint(path, restored, restored_optimizer, {"arm": arm})
        for current, current_optimizer in ((model, optimizer), (restored, restored_optimizer)):
            current_optimizer.zero_grad(set_to_none=True)
            next_logits, _ = current.teacher(source, lengths, target, bos)
            F.cross_entropy(next_logits[:, 0], target[:, 0]).backward()
            current_optimizer.step()
        error = max(float((a - b).abs().max()) for a, b in zip(model.parameters(), restored.parameters()))
        if error != 0:
            raise RuntimeError("real QK resumed update mismatch")
        results[arm] = {"loss": float(loss.detach()), "route_entropy": float(entropy.detach().mean()),
                         "resume_next_update_max_error": error}
    summary = {"scope": "one update per arm; integration only", "scanned": scanned,
               "samples": {name: len(value) for name, value in records.items()}, "results": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
