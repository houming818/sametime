"""Numerical contracts only; language evidence comes from real corpus runs."""
import io
import unittest
import torch
from s1_joint_falling_qk_model import JointFallingTree, PairwiseJS


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261020)
        self.initial = torch.rand(8, 17, dtype=torch.double) + 0.1
        self.initial /= self.initial.sum(-1, keepdim=True)
        self.x = torch.rand(5, 17, dtype=torch.double) + 0.1
        self.x /= self.x.sum(-1, keepdim=True)
        self.target = torch.tensor([1, 3, 5, 7, 9])

    def test_probability_gradient_and_reload(self):
        model = JointFallingTree(self.initial, 4).double()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
        loss, _, state = model.loss(self.x, self.target, retain_route_grad=True)
        for mass, field in zip(state[0], state[1]):
            torch.testing.assert_close(mass.sum(-1), torch.ones(len(self.x), dtype=torch.double))
            torch.testing.assert_close(field.sum(-1), torch.ones(len(field), dtype=torch.double))
            prediction = mass @ field
            torch.testing.assert_close(prediction.sum(-1), torch.ones(len(self.x), dtype=torch.double))
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.norm()), 0, name)
        analytic = float(model.wq.grad[0, 0])
        with torch.no_grad():
            value = float(model.wq[0, 0])
            model.wq[0, 0] = value + 1e-5
            plus = float(model.loss(self.x, self.target)[0])
            model.wq[0, 0] = value - 1e-5
            minus = float(model.loss(self.x, self.target)[0])
            model.wq[0, 0] = value
        self.assertAlmostEqual(analytic, (plus - minus) / 2e-5, places=7)
        optimizer.step()
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = JointFallingTree(self.initial, 4).double()
        restored.load_state_dict(saved["model"])
        torch.testing.assert_close(model.loss(self.x, self.target)[1], restored.loss(self.x, self.target)[1],
                                   rtol=0, atol=0)

    def test_full_subtree_permutation_is_equivalent(self):
        model = JointFallingTree(self.initial, 4).double()
        swapped = JointFallingTree(self.initial, 4).double()
        swapped.load_state_dict(model.state_dict())
        with torch.no_grad():
            swapped.beta.copy_(model.beta[torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])])
            swapped.prior.copy_(model.prior[torch.tensor([0, 2, 1, 5, 6, 3, 4])])
            swapped.prior[0].neg_()
        torch.testing.assert_close(model.loss(self.x, self.target)[1], swapped.loss(self.x, self.target)[1])

    def test_frozen_qk_still_allows_background_learning(self):
        model = JointFallingTree(self.initial, 4, arm="frozen_qk").double()
        before = model.wq.detach().clone()
        model.loss(self.x, self.target)[0].backward()
        self.assertIsNone(model.wq.grad)
        self.assertGreater(float(model.beta.grad.norm()), 0)
        self.assertTrue(torch.equal(model.wq, before))

    def test_chunked_js_derivative(self):
        p = self.x[:2].clone().requires_grad_()
        q = self.initial[:3].clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(PairwiseJS.apply, (p, q), eps=1e-6, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
