"""CPU tests for the trainable joint transform.

Writer: Trinity / Cen-01 (Codex)
Updated: Flash-01, 2026-11-15 — extend the key-gradient assertion to the
fifth arm `qk_quadratic` and assert that arm keeps the query/key
projections frozen. Authorized without further confirmation by Cen-01 in
bridge/handoffs/2026-11-15-cen01-flash01-key-joint-reply-2.md; the
pre-fix revision is preserved in git history.
"""
import unittest

import torch

from s3_key_joint_core import ARMS, JointTransform, InverseReader


class JointTransformTests(unittest.TestCase):
    def test_shapes_and_gradients(self):
        for arm in ARMS:
            torch.manual_seed(42)
            module = JointTransform(arm, 4, 3, 11)
            reader = InverseReader(4)
            original = torch.randn(5, 8)
            output, weights = module(original)
            self.assertEqual(output.shape, original.shape)
            if arm == "identity":
                self.assertTrue(torch.equal(output, original))
            if weights is not None:
                self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(5)))
            torch.nn.functional.mse_loss(reader(output), original).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in reader.parameters()))
            if arm in ("uniform_keys", "qk_keys", "qk_quadratic"):
                self.assertIsNotNone(module.keys.grad)
                self.assertTrue(torch.isfinite(module.keys.grad).all())
            if arm == "qk_keys":
                self.assertIsNotNone(module.query_projection.weight.grad)
                self.assertIsNotNone(module.key_projection.weight.grad)
                self.assertTrue(torch.isfinite(module.query_projection.weight.grad).all())
                self.assertTrue(torch.isfinite(module.key_projection.weight.grad).all())
            if arm == "qk_quadratic":
                # Flash-01 2026-11-15: the quadratic score uses the raw keys
                # only, so both projections must stay frozen and carry no grad.
                self.assertIsNone(module.query_projection.weight.grad)
                self.assertIsNone(module.key_projection.weight.grad)

    def test_fixed_mixing_inverse(self):
        module = JointTransform("fixed_mix", 4, 3, 11)
        original = torch.randn(3, 8)
        output, _ = module(original)
        recovered = output @ module.fixed_matrix
        self.assertTrue(torch.allclose(recovered, original, atol=2e-6))

    def test_bad_shape(self):
        module = JointTransform("identity", 4, 3, 11)
        with self.assertRaises(ValueError):
            module(torch.zeros(3, 4))


if __name__ == "__main__":
    unittest.main()
