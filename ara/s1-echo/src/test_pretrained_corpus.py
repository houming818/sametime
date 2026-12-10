import hashlib
import tempfile
import unittest
from pathlib import Path

from s1_pretrained_corpus import fingerprint_windows, prepare_windows, validate_windows


class FakeTokenizer:
    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [int(token) for token in text.split()]}


class CorpusTests(unittest.TestCase):
    def test_window_validation(self):
        splits = {name: [[1] * 9] for name in ("train", "valid", "test")}
        validate_windows(splits, vocab_size=2)
        splits["test"] = [[2] * 9]
        with self.assertRaises(ValueError):
            validate_windows(splits, vocab_size=2)
        splits["test"] = [[1] * 8]
        with self.assertRaises(ValueError):
            validate_windows(splits, vocab_size=2)

    def test_hash_split_and_dedup(self):
        examples = {"train": [], "valid": [], "test": []}
        for i in range(10000):
            text = " ".join(str(i * 100 + j) for j in range(10))
            bucket = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 100
            name = "test" if bucket < 10 else "valid" if bucket < 20 else "train"
            if len(examples[name]) < 3:
                examples[name].append(text)
            if all(len(v) == 3 for v in examples.values()):
                break
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.tsv"
            rows = ["source\t" + text for values in examples.values() for text in values]
            path.write_text("\n".join(rows + rows) + "\n", encoding="utf-8")
            data, _ = prepare_windows(path, FakeTokenizer(), {key: 3 for key in examples})
            self.assertEqual({key: len(value) for key, value in data.items()},
                             {"train": 3, "valid": 3, "test": 3})
            self.assertTrue(all(len(window) == 9 for values in data.values() for window in values))
            self.assertEqual(len({tuple(window) for values in data.values() for window in values}), 9)
            fingerprints = fingerprint_windows(data)
            self.assertEqual(len(set(fingerprints.values())), 3)
            changed = {key: list(value) for key, value in data.items()}
            changed["train"] = list(reversed(changed["train"]))
            self.assertNotEqual(fingerprint_windows(changed)["train"], fingerprints["train"])
            self.assertEqual(fingerprint_windows(changed)["valid"], fingerprints["valid"])


if __name__ == "__main__":
    unittest.main()
