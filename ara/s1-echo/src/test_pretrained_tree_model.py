import unittest

import torch
import torch.nn.functional as F

from s1_pretrained_tree_model import PretrainedFoldPredictor


class ModelTests(unittest.TestCase):
    def test_forward_and_freeze(self):
        torch.manual_seed(5)
        model = PretrainedFoldPredictor(torch.randn(23, 12), hidden_size=8)
        inputs = torch.randint(0, 23, (4, 8))
        target = torch.randint(0, 23, (4,))
        for mode in ("original", "constant", "sincos"):
            model.zero_grad(set_to_none=True)
            logits = model(inputs, mode)
            self.assertEqual(tuple(logits.shape), (4, 23))
            F.cross_entropy(logits, target).backward()
            self.assertIsNone(model.embedding.weight.grad)
            for parameter in (model.projection.weight, model.fold.weight, model.head.weight):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_random_table_trainable(self):
        model = PretrainedFoldPredictor(torch.randn(23, 12), hidden_size=8, random_input=True)
        model(torch.randint(0, 23, (4, 8)), "original").sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)

    def test_matched_initialization_after_random_replacement(self):
        torch.manual_seed(17)
        table = torch.randn(23, 12)
        baseline = PretrainedFoldPredictor(table, hidden_size=8)
        initial = {name: tensor.clone() for name, tensor in baseline.state_dict().items()}
        candidate = PretrainedFoldPredictor(table, hidden_size=8)
        candidate.load_state_dict(initial)
        random_table = torch.randn(23, 12, generator=torch.Generator().manual_seed(11)) * table.std()
        candidate.embedding = torch.nn.Embedding.from_pretrained(random_table, freeze=False)
        for name, tensor in candidate.state_dict().items():
            if name != "embedding.weight":
                torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(candidate.embedding.weight, initial["embedding.weight"]))


if __name__ == "__main__":
    unittest.main()
