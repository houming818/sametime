"""Construct matched arms without inadvertently changing downstream initialization."""
import torch

from s1_pretrained_tree_model import PretrainedFoldPredictor


def make_matched_arms(pretrained_table, hidden_size, seed):
    torch.manual_seed(seed)
    baseline = PretrainedFoldPredictor(pretrained_table, hidden_size=hidden_size)
    shared_initial = {name: tensor.detach().clone() for name, tensor in baseline.state_dict().items()}
    arms = {}
    for name, view in (("pretrained_original", "original"),
                       ("pretrained_constant", "constant"),
                       ("pretrained_sincos", "sincos"),
                       ("random_original", "original")):
        model = PretrainedFoldPredictor(pretrained_table, hidden_size=hidden_size)
        model.load_state_dict(shared_initial)
        if name == "random_original":
            generator = torch.Generator(device="cpu").manual_seed(seed + 1)
            random_table = torch.randn(pretrained_table.shape, generator=generator,
                                       dtype=pretrained_table.dtype) * pretrained_table.std().cpu()
            model.embedding = torch.nn.Embedding.from_pretrained(random_table, freeze=False)
        for key, value in model.state_dict().items():
            if key != "embedding.weight" and not torch.equal(value, shared_initial[key]):
                raise AssertionError("downstream initialization is not matched")
        if model.embedding.weight.requires_grad != (name == "random_original"):
            raise AssertionError("embedding freeze policy mismatch")
        arms[name] = (model, view)
    return arms
