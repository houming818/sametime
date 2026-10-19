"""Interface-only preflight, not a language performance experiment."""
from types import SimpleNamespace
import torch
import s3_qk_falling_embedding_transfer as run


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261017)
    args = SimpleNamespace(seed=20261017, dim=8, hidden=8, heap_width=8,
                           device="cpu", lr=3e-4)
    field = torch.rand(19, 16).softmax(-1)
    fields = {"falling": field, "random_tree": field.roll(1, 0)}
    models, optimizers, hashes = run.models_for(args, fields, 19, 18)
    assert len(set(hashes.values())) == 1
    rows = [([3, 4, 5, 2], [6, 7, 2]), ([7, 6, 2], [3, 4, 2])]
    before = models["falling"].encoder.embedding.logits.weight.detach().clone()
    losses = run.train_batch(models, optimizers, run.qk.base.collate(18)(rows),
                             args, 18, 1, args.lr)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    after = models["falling"].encoder.embedding.logits.weight.detach()
    assert (after - before).abs().max() > 0
    assert torch.allclose(after.softmax(-1).sum(-1), torch.ones(19))
    restored, _, reset_hashes = run.models_for(args, fields, 19, 18)
    assert reset_hashes == hashes
    for arm in run.ARMS:
        restored[arm].load_state_dict(models[arm].state_dict(), strict=True)
    assert run.qk.parameter_count(models["falling"]) == run.qk.parameter_count(models["random_tree"])
    print("PASS: common initialization, matched probability capacity, simplex, optimizer gradient, reload")


if __name__ == "__main__":
    main()
