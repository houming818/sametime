"""Small matched real-corpus training preflight; not the 72-hour runner."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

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
    records, scanned = prepare_windows(args.corpus, tokenizer, dict(train=512, valid=64, test=64))
    train = torch.tensor(records["train"], dtype=torch.long)
    valid = torch.tensor(records["valid"], dtype=torch.long, device="cuda")
    seed_model = PretrainedFoldPredictor(embedding.weight, hidden_size=64)
    initial = {k: v.clone() for k, v in seed_model.state_dict().items()}
    batches = torch.randint(len(train), (10, 8), generator=torch.Generator().manual_seed(7))
    results = {}
    for arm, mode in (("pretrained_original", "original"), ("pretrained_constant", "constant"),
                      ("pretrained_sincos", "sincos"), ("random_original", "original")):
        model = PretrainedFoldPredictor(embedding.weight, hidden_size=64).cuda()
        model.load_state_dict(initial)
        if arm == "random_original":
            generator = torch.Generator().manual_seed(11)
            random_table = torch.randn(embedding.weight.shape, generator=generator) * embedding.weight.std()
            model.embedding = torch.nn.Embedding.from_pretrained(random_table.cuda(), freeze=False)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
        first_grad = None
        for batch in batches:
            row = train[batch].cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(row[:, :8], mode), row[:, 8])
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(model.fold.weight.grad).all():
                raise RuntimeError("nonfinite loss or gradient")
            if first_grad is None:
                first_grad = model.embedding.weight.grad is not None
            optimizer.step()
        if first_grad != (arm == "random_original"):
            raise RuntimeError("embedding gradient policy mismatch")
        with torch.no_grad():
            validation = F.cross_entropy(model(valid[:, :8], mode), valid[:, 8])
        results[arm] = {"valid_nll": float(validation), "embedding_grad": first_grad,
                        "parameters": sum(p.numel() for p in model.parameters())}
    result = {"scope": "10-step matched integration smoke, not a quality result", "scanned": scanned,
              "samples": {k: len(v) for k, v in records.items()}, "results": results}
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
