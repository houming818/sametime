"""Short real-corpus integration check; not the formal training runner."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from s1_pretrained_checkpoint import save_checkpoint, restore_checkpoint
from s1_pretrained_corpus import prepare_windows
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_tree_model import PretrainedFoldPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261105)
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    records, scanned = prepare_windows(args.corpus, tokenizer, dict(train=128, valid=16, test=16))
    inputs = torch.tensor(records["train"], device="cuda")
    model = PretrainedFoldPredictor(embedding.weight, hidden_size=64).cuda()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    losses = {}
    for step, mode in enumerate(("original", "constant", "sincos")):
        sample = inputs[step * 8:step * 8 + 8]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(sample[:, :8], mode), sample[:, 8])
        loss.backward()
        if not torch.isfinite(loss) or model.embedding.weight.grad is not None:
            raise RuntimeError("loss nonfinite or pretrained embedding not frozen")
        optimizer.step()
        losses[mode] = float(loss)
    sample = inputs[:2, :8]
    expected = model(sample, "sincos").detach().cpu()
    save_checkpoint(out / "smoke.pt", model, optimizer, 3, 24, 0.0, {"kind": "smoke"})
    restored = PretrainedFoldPredictor(embedding.weight, hidden_size=64).cuda()
    restored_optimizer = torch.optim.AdamW((p for p in restored.parameters() if p.requires_grad), lr=0.001)
    restore_checkpoint(out / "smoke.pt", restored, restored_optimizer, {"kind": "smoke"})
    actual = restored(sample, "sincos").detach().cpu()
    max_error = float((expected - actual).abs().max())
    if max_error != 0:
        raise RuntimeError("checkpoint output mismatch")
    # Verify the next real-corpus GPU optimizer update, not only inference reload.
    original_batch = inputs[:8]
    for current_model, current_optimizer in ((model, optimizer), (restored, restored_optimizer)):
        current_optimizer.zero_grad(set_to_none=True)
        next_loss = F.cross_entropy(current_model(original_batch[:, :8], "sincos"), original_batch[:, 8])
        next_loss.backward()
        current_optimizer.step()
    parameter_error = max(float((a - b).abs().max()) for a, b in zip(model.parameters(), restored.parameters()))
    if parameter_error != 0:
        raise RuntimeError("checkpoint next update mismatch")
    result = dict(scanned=scanned, sizes={k: len(v) for k, v in records.items()},
                  losses=losses, checkpoint_max_error=max_error, steps=3,
                  resumed_next_update_max_error=parameter_error,
                  scope="integration only; arms not independently trained")
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
