import tempfile
import unittest
from pathlib import Path

import torch

from s1_pretrained_checkpoint import restore_checkpoint
from s1_pretrained_training_loop import train_updates
from s1_pretrained_tree_model import PretrainedFoldPredictor


class LoopTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_resume(self):
        torch.manual_seed(35)
        table = torch.randn(31, 12)
        uninterrupted = PretrainedFoldPredictor(table, hidden_size=8).cuda()
        resumed = PretrainedFoldPredictor(table, hidden_size=8).cuda()
        resumed.load_state_dict(uninterrupted.state_dict())
        windows = torch.randint(0, 31, (32, 9))
        opt_a = torch.optim.AdamW(p for p in uninterrupted.parameters() if p.requires_grad)
        opt_b = torch.optim.AdamW(p for p in resumed.parameters() if p.requires_grad)
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "full.pt", Path(directory) / "resume.pt"
            train_updates(uninterrupted, opt_a, windows, "sincos", 0, 6, 4, 17, first, {"arm": "C"}, lambda: None, 2)
            train_updates(resumed, opt_b, windows, "sincos", 0, 3, 4, 17, second, {"arm": "C"}, lambda: None, 2)
            step, _, elapsed = restore_checkpoint(second, resumed, opt_b, {"arm": "C"})
            self.assertGreater(elapsed, 0)
            train_updates(resumed, opt_b, windows, "sincos", step, 6, 4, 17, second, {"arm": "C"}, lambda: None, 2, elapsed)
            for first_param, second_param in zip(uninterrupted.parameters(), resumed.parameters()):
                torch.testing.assert_close(first_param, second_param, rtol=0, atol=0)

    def test_resumed_matches_uninterrupted(self):
        torch.manual_seed(33)
        table = torch.randn(31, 12)
        original = PretrainedFoldPredictor(table, hidden_size=8)
        resumed = PretrainedFoldPredictor(table, hidden_size=8)
        resumed.load_state_dict(original.state_dict())
        windows = torch.randint(0, 31, (32, 9))
        opt_a = torch.optim.AdamW((p for p in original.parameters() if p.requires_grad))
        opt_b = torch.optim.AdamW((p for p in resumed.parameters() if p.requires_grad))
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "full.pt", Path(directory) / "resume.pt"
            train_updates(original, opt_a, windows, "sincos", 0, 6, 4, 17, first, {"arm": "C"}, lambda: None, 2)
            train_updates(resumed, opt_b, windows, "sincos", 0, 3, 4, 17, second, {"arm": "C"}, lambda: None, 2)
            step, _, _ = restore_checkpoint(second, resumed, opt_b, {"arm": "C"})
            train_updates(resumed, opt_b, windows, "sincos", step, 6, 4, 17, second, {"arm": "C"}, lambda: None, 2)
            for first_param, second_param in zip(original.parameters(), resumed.parameters()):
                torch.testing.assert_close(first_param, second_param, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
