import hashlib
import tempfile
import unittest
from pathlib import Path

from s1_pretrained_manifest import build_manifest


class ManifestTests(unittest.TestCase):
    def test_detects_changed_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "model"
            snapshot.mkdir()
            for name in ("config.json", "pytorch_model.bin", "source.spm", "vocab.json", "tokenizer_config.json"):
                (snapshot / name).write_bytes(name.encode())
            corpus, source = root / "corpus", root / "source.py"
            corpus.write_bytes(b"abc")
            source.write_bytes(b"code")
            before = build_manifest(snapshot, corpus, [source])
            self.assertEqual(before["corpus"]["sha256"], hashlib.sha256(b"abc").hexdigest())
            corpus.write_bytes(b"changed")
            after = build_manifest(snapshot, corpus, [source])
            self.assertNotEqual(before["corpus"]["sha256"], after["corpus"]["sha256"])
            self.assertEqual(before["model_files"], after["model_files"])


if __name__ == "__main__":
    unittest.main()
