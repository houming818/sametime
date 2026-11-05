import tempfile
import unittest
from pathlib import Path

import torch

from s1_pretrained_checkpoint import restore_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_resume_next_step(self):
        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2).cuda()
        optimizer = torch.optim.AdamW(model.parameters())
        inputs = torch.randn(4, 3, device="cuda")
        model(inputs).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.pt"
            save_checkpoint(path, model, optimizer, 1, 4, 1.0, {"device": "cuda"})
            expected_random = torch.rand(3, device="cuda")
            restored = torch.nn.Linear(3, 2).cuda()
            resumed_optimizer = torch.optim.AdamW(restored.parameters())
            restore_checkpoint(path, restored, resumed_optimizer, {"device": "cuda"})
            torch.testing.assert_close(torch.rand(3, device="cuda"), expected_random, rtol=0, atol=0)
            model(inputs).sum().backward()
            restored(inputs).sum().backward()
            optimizer.step()
            resumed_optimizer.step()
            for original, resumed in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(original, resumed, rtol=0, atol=0)

    def test_resume_matches_uninterrupted(self):
        torch.manual_seed(10)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        inputs = torch.randn(4, 3)
        model(inputs).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            save_checkpoint(path, model, optimizer, 1, 4, 0.5, {"seed": 10})
            expected_prediction = model(inputs).detach().clone()
            expected_random = torch.rand(3)
            restored = torch.nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            self.assertEqual(restore_checkpoint(path, restored, restored_optimizer, {"seed": 10}), (1, 4, 0.5))
            torch.testing.assert_close(restored(inputs), expected_prediction, rtol=0, atol=0)
            torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)
            optimizer.zero_grad()
            restored_optimizer.zero_grad()
            model(inputs).sum().backward()
            restored(inputs).sum().backward()
            optimizer.step()
            restored_optimizer.step()
            for original, resumed in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(original, resumed, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_checkpoint(path, restored, restored_optimizer, {"seed": 11})


if __name__ == "__main__":
    unittest.main()
