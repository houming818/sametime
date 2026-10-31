import unittest

import torch

from s1_matrix_view_sinusoidal_smoke import coefficient_table, mix_embeddings, source_indices


class MatrixViewTests(unittest.TestCase):
    def test_exact_source_matrix(self):
        self.assertEqual(source_indices().tolist(), [
            [0, 0, 0, 0, 1, 2, 4, 7], [1, 1, 1, 1, 0, 3, 5, 6],
            [2, 2, 2, 2, 3, 0, 6, 5], [3, 3, 3, 3, 2, 1, 7, 4],
            [4, 4, 4, 4, 5, 6, 0, 3], [5, 5, 5, 5, 4, 7, 1, 2],
            [6, 6, 6, 6, 7, 4, 2, 1], [7, 7, 7, 7, 6, 5, 3, 0],
        ])

    def test_full_embedding_mixing_and_gradients(self):
        hidden = torch.arange(24.0).reshape(1, 8, 3).requires_grad_()
        indices = source_indices()
        for arm in ("matrix_constant", "matrix_sincos"):
            weights = coefficient_table()[0] if arm == "matrix_sincos" else torch.ones(8)
            expected = sum(hidden[0, indices[0, col]] * weights[col] for col in range(8)) / 8
            actual = mix_embeddings(hidden, arm)
            torch.testing.assert_close(actual[0, 0], expected)
            self.assertEqual(tuple(actual.shape), (1, 8, 3))
            actual.sum().backward(retain_graph=True)
            self.assertTrue(torch.isfinite(hidden.grad).all())
            hidden.grad.zero_()
        torch.testing.assert_close(mix_embeddings(hidden, "original"), hidden)


if __name__ == "__main__":
    unittest.main()
