import unittest

import torch

from s1_pretrained_arm_setup import make_matched_arms


class ArmSetupTests(unittest.TestCase):
    def test_matched_downstream_and_freeze(self):
        table = torch.randn(19, 7)
        arms = make_matched_arms(table, hidden_size=5, seed=123)
        reference = arms["pretrained_original"][0].state_dict()
        for name, (model, _) in arms.items():
            for key, value in model.state_dict().items():
                if key != "embedding.weight":
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
            self.assertEqual(model.embedding.weight.requires_grad, name == "random_original")
            if name != "random_original":
                torch.testing.assert_close(model.embedding.weight, table, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
