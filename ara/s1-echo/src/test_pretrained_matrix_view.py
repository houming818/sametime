import unittest

import torch

from s1_pretrained_matrix_view import matrix_coefficients, matrix_leaf_view, matrix_source_indices


class MatrixTests(unittest.TestCase):
    def test_indices_and_scaled_coefficients(self):
        indices = matrix_source_indices()
        self.assertEqual(indices[0].tolist(), [0, 0, 0, 0, 1, 2, 4, 7])
        for column in range(8):
            self.assertEqual(sorted(indices[:, column].tolist()), list(range(8)))
        torch.testing.assert_close(matrix_coefficients().norm(dim=1),
                                   torch.full((8,), 8 ** 0.5))

    def test_full_vectors_and_gradient(self):
        hidden = torch.arange(24.0).reshape(1, 8, 3).requires_grad_()
        torch.testing.assert_close(matrix_leaf_view(hidden, "original"), hidden)
        indices = matrix_source_indices()
        coefficients = matrix_coefficients()
        for mode in ("constant", "sincos"):
            expected = sum(hidden[0, indices[0, col]] *
                           (coefficients[0, col] if mode == "sincos" else 1)
                           for col in range(8)) / 8
            result = matrix_leaf_view(hidden, mode)
            torch.testing.assert_close(result[0, 0], expected)
            result.sum().backward(retain_graph=True)
            self.assertTrue(torch.isfinite(hidden.grad).all())
            hidden.grad.zero_()


if __name__ == "__main__":
    unittest.main()
