"""Tensor contracts only; these tests do not establish language capability."""
import io
import argparse
import hashlib
import json
from pathlib import Path
import platform
import socket
import unittest

import torch

from s3_tree_qk_path_encoding_smoke import TreeQKModel
from s3_tree_qk_stop_array import ProgressiveTreeQK


class StopArrayContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(20261018)
        self.model = ProgressiveTreeQK("qk_learned_path", 19, 8, 8, 8, 18)
        with torch.no_grad():
            self.model.decoder.learned_paths.weight.normal_(std=0.1)
        self.source = torch.tensor([[3, 4, 5, 6, 7], [9, 8, 18, 18, 18]])
        self.length = torch.tensor([5, 2])
        self.target = torch.tensor([[4, 7, 2], [8, 2, 18]])
        self.prepared = self.model.prepare_read(self.source, self.length)
        self.state = torch.randn(2, 8)

    def test_leaf_matches_096_all_interventions(self):
        base = TreeQKModel("qk_learned_path", 19, 8, 8, 8, 18)
        base.load_state_dict(self.model.state_dict(), strict=True)
        for intervention in ("native", "uniform", "query_shuffle", "key_shuffle",
                             "path_zero", "path_shuffle", "left_right_swap", "source_shuffle"):
            with self.subTest(intervention=intervention):
                prepared = self.model.prepare_read(self.source, self.length, intervention)
                actual, _ = self.model.teacher_at_depth(prepared, self.target, 1, 3)
                expected, _ = base.teacher(self.source, self.length, self.target, 1, intervention)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_root_and_all_depths_mass_and_padding(self):
        for depth in range(4):
            array = self.model.read_array(self.state, self.prepared,
                                         self.model.depth_stop(self.prepared, depth))
            torch.testing.assert_close(array.mass.sum(-1), torch.ones(2))
            self.assertEqual(float(array.mass[~array.valid].sum().detach()), 0)
            self.assertEqual(float(array.mass[:, array.depths != depth].sum().detach()), 0)
        root = self.model.read_array(self.state, self.prepared,
                                    self.model.depth_stop(self.prepared, 0))
        torch.testing.assert_close(root.weighted_context(), self.prepared["values"][0][:, 0])

    def test_mixed_depth_frontier_has_no_descendant_double_count(self):
        stop = torch.zeros(2, 15)
        stop[:, 1] = 1  # left subtree stops; right subtree continues to leaves
        array = self.model.read_array(self.state, self.prepared, stop)
        torch.testing.assert_close(array.mass.sum(-1), torch.ones(2))
        self.assertEqual(float(array.mass[:, [3, 4, 7, 8, 9, 10]].sum().detach()), 0)
        self.assertGreater(float(array.mass[0, 1].detach()), 0)
        self.assertGreater(float(array.mass[0, 11].detach()), 0)

    def test_soft_stop_gradients_and_reload(self):
        stop_logits = torch.zeros(2, 15, requires_grad=True)
        array = self.model.read_array(self.state, self.prepared, stop_logits.sigmoid())
        torch.testing.assert_close(array.mass.sum(-1), torch.ones(2))
        logits, _ = self.model.decode_array(torch.tensor([1, 1]), self.state, array)
        torch.nn.functional.cross_entropy(logits, torch.tensor([4, 8])).backward()
        for gradient in (stop_logits.grad, self.model.encoder.fold[0].weight.grad,
                         self.model.decoder.query_content.weight.grad,
                         self.model.decoder.key_content.weight.grad,
                         self.model.decoder.value.weight.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0)
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        restored = ProgressiveTreeQK("qk_learned_path", 19, 8, 8, 8, 18)
        restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
        prepared = restored.prepare_read(self.source, self.length)
        other = restored.read_array(self.state, prepared, stop_logits.sigmoid())
        reloaded, _ = restored.decode_array(torch.tensor([1, 1]), self.state, other)
        torch.testing.assert_close(logits, reloaded, rtol=0, atol=0)

    def test_full_depth_report(self):
        report = self.model.depth_report(self.source, self.length, self.target, 1, 2, 5)
        self.assertEqual([row["depth"] for row in report], [0, 1, 2, 3])
        for row in report:
            self.assertTrue(bool(torch.isfinite(row["nll"])))
            self.assertEqual(row["stop_mass"].shape, (2, 3, 15))
            self.assertEqual(row["generated"].shape[0], 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.model.depth_stop(self.prepared, 4)
        with self.assertRaises(ValueError):
            self.model.prepare_read(self.source, torch.tensor([0, 2]))
        with self.assertRaises(ValueError):
            self.model.read_array(self.state, self.prepared, torch.full((2, 15), float("nan")))
        with self.assertRaises(ValueError):
            ProgressiveTreeQK("qk_no_path", 19, 8, 8, 7, 18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path)
    args = parser.parse_args()
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(StopArrayContracts))
    print(log.getvalue(), end="")
    if args.evidence_dir:
        args.evidence_dir.mkdir(parents=True, exist_ok=True)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in Path(__file__).parent.glob("*.py")}
        summary = {
            "claim": "S3-TREE-QK-STOP-ARRAY-A01",
            "scope": "tensor contracts only; no real-corpus quality or speed claim",
            "host": socket.gethostname(), "device": "cpu", "seed": 20261018,
            "python": platform.python_version(), "torch": torch.__version__,
            "tests_run": result.testsRun, "failures": len(result.failures),
            "errors": len(result.errors), "passed": result.wasSuccessful(),
            "source_sha256": hashes,
        }
        (args.evidence_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.evidence_dir / "stdout.log").write_text(log.getvalue(), encoding="utf-8")
        (args.evidence_dir / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256((args.evidence_dir / name).read_bytes()).hexdigest()}  {name}\n"
            for name in ("summary.json", "stdout.log")), encoding="ascii")
    raise SystemExit(0 if result.wasSuccessful() else 1)
