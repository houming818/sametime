"""Numeric contract tests, not linguistic evidence."""
import tempfile
from pathlib import Path
import unittest

import torch

from s1_packed_token_registry_t0 import Pack, descend, js, coarse, make_models


class Contracts(unittest.TestCase):
    def test_tree_and_scales(self):
        logits = torch.zeros(3, 15, requires_grad=True)
        p = descend(logits)
        self.assertTrue(torch.equal(p, torch.full((3, 16), 1 / 16)))
        self.assertTrue(torch.equal(coarse(p, 1), torch.ones(3, 1)))
        self.assertTrue(torch.equal(js(p, p), torch.zeros(3)))
        p[:, 0].sum().backward()
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_order_and_growth(self):
        models, opts = make_models(3, "cpu", 20261020)
        a, b = torch.eye(16)[:3], torch.eye(16)[4:7]
        ids = torch.arange(3)
        for name, m in models.items():
            self.assertFalse(torch.equal(m(a, b), m(b, a)))
            (-m(a, b, ids)[:, 0].log().mean()).backward()
            opts[name].step()
            before = m(a, b, ids).detach()
            old_state = None if m.rows is None else opts[name].state[m.rows]["exp_avg"].clone()
            m.grow(7, opts[name])
            self.assertTrue(torch.equal(before, m(a, b, ids)))
            if m.rows is not None:
                self.assertEqual(tuple(m.rows.shape), (7, 15))
                self.assertTrue(torch.equal(old_state, opts[name].state[m.rows]["exp_avg"][:3]))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.pt"
                torch.save(m.state_dict(), path)
                restored = Pack(name, 7)
                restored.load_state_dict(torch.load(path, weights_only=True))
                self.assertTrue(torch.equal(m(a, b, ids), restored(a, b, ids)))


if __name__ == "__main__":
    unittest.main()
