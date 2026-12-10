import unittest

import torch

from s3_pretrained_matrix_encoder_adapter import PretrainedMatrixEmbedding


class AdapterTests(unittest.TestCase):
    def test_historical_qk_training_path(self):
        from s3_tree_qk_path_encoding_smoke import TreeQKModel
        from s3_pretrained_matrix_encoder_adapter import install_frozen_input

        table = torch.randn(20, 6)
        model = TreeQKModel("qk_learned_path", vocab=20, dim=4, hidden=8, heap_width=8, pad=0)
        install_frozen_input(model, table, 4, lambda hidden, mode: hidden, "original")
        source = torch.ones(2, 8, dtype=torch.long)
        target = torch.ones(2, 3, dtype=torch.long)
        logits, _ = model.teacher(source, torch.full((2,), 8), target, bos=1)
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertIsNone(model.encoder.embedding.embedding.weight.grad)
        self.assertTrue(torch.isfinite(model.encoder.embedding.projection.weight.grad).all())

    def test_real_matrix_view_full_vectors(self):
        from s1_pretrained_matrix_view import matrix_leaf_view
        table = torch.randn(20, 6)
        for mode in ("original", "constant", "sincos"):
            adapter = PretrainedMatrixEmbedding(table, 4, matrix_leaf_view, mode, 0)
            result = adapter(torch.arange(1, 9).reshape(1, 8))
            self.assertEqual(tuple(result.shape), (1, 8, 4))
            self.assertTrue(torch.isfinite(result).all())

    def test_next_token_qk_wrapper(self):
        from s3_tree_qk_path_encoding_smoke import TreeQKModel
        from s3_pretrained_matrix_encoder_adapter import NextTokenQK, install_frozen_input
        from s1_pretrained_matrix_view import matrix_leaf_view

        torch.manual_seed(123)
        model = TreeQKModel("qk_learned_path", vocab=20, dim=4, hidden=8, heap_width=8, pad=0)
        install_frozen_input(model, torch.randn(20, 6), 4, matrix_leaf_view, "original")
        predictor = NextTokenQK(model, bos=1)
        source = torch.arange(1, 9).reshape(1, 8)
        output = predictor(source, "constant")
        self.assertEqual(tuple(output.shape), (1, 20))
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()
        self.assertIsNone(model.encoder.embedding.embedding.weight.grad)

    def test_freeze_projection_and_padding(self):
        table = torch.randn(20, 6)
        adapter = PretrainedMatrixEmbedding(table, 4, lambda hidden, mode: hidden, "original", 0)
        output = adapter(torch.ones(2, 8, dtype=torch.long))
        self.assertEqual(tuple(output.shape), (2, 8, 4))
        output.sum().backward()
        self.assertIsNone(adapter.embedding.weight.grad)
        self.assertTrue(torch.isfinite(adapter.projection.weight.grad).all())
        with self.assertRaises(ValueError):
            adapter(torch.zeros(2, 8, dtype=torch.long))
        with self.assertRaises(ValueError):
            adapter(torch.ones(2, 7, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
