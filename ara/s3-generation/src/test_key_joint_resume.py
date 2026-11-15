"""Exercise uninterrupted versus interrupted optimizer training.

Writer: Trinity / Cen-01 (Codex)
"""
import tempfile
import unittest
from pathlib import Path

import torch

from s1_pretrained_checkpoint import restore_checkpoint
from s3_key_joint_core import JointEchoModel
from s3_key_joint_train_loop import train_arm


class ResumeTests(unittest.TestCase):
    def test_resumed_equals_uninterrupted(self):
        embedding = torch.nn.Embedding.from_pretrained(torch.randn(12, 4), freeze=True)
        pairs = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long)
        metadata = {"arm": "qk_keys", "seed": 23}

        def make():
            torch.manual_seed(99)
            model = JointEchoModel("qk_keys", 4, 3, 7)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
            return model, optimizer

        def run(model, optimizer, path, start, end):
            return train_arm(model, optimizer, embedding, pairs, start, end, 2, 23,
                             path, metadata, lambda: {}, checkpoint_seconds=3600)

        with tempfile.TemporaryDirectory() as temp:
            first, first_opt = make()
            second, second_opt = make()
            run(first, first_opt, Path(temp) / "full.pt", 0, 6)
            path = Path(temp) / "partial.pt"
            run(second, second_opt, path, 0, 3)
            resumed, resumed_opt = make()
            step, cursor, elapsed = restore_checkpoint(path, resumed, resumed_opt, metadata)
            self.assertEqual((step, cursor), (3, 3))
            train_arm(resumed, resumed_opt, embedding, pairs, step, 6, 2, 23,
                      path, metadata, lambda: {}, checkpoint_seconds=3600, elapsed_seconds=elapsed)
            for name, value in first.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[name]), name)
            with self.assertRaises(ValueError):
                restore_checkpoint(path, resumed, resumed_opt, {"arm": "other"})


if __name__ == "__main__":
    unittest.main()
