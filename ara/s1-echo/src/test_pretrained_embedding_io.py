import unittest
from unittest.mock import patch

import torch

from s1_pretrained_embedding_io import load_frozen_marian_input, verify_freeze_and_gradient


class Tokenizer:
    def __len__(self):
        return 4


class FrozenEmbeddingTests(unittest.TestCase):
    @patch("s1_pretrained_embedding_io.torch.load")
    @patch("s1_pretrained_embedding_io.AutoTokenizer.from_pretrained")
    def test_freeze_and_vocab_guard(self, load_tokenizer, load_state):
        load_tokenizer.return_value = Tokenizer()
        weight = torch.arange(12.0).reshape(4, 3)
        load_state.return_value = {"model.shared.weight": weight,
                                   "model.encoder.embed_tokens.weight": weight.clone()}
        _, embedding = load_frozen_marian_input("unused")
        verify_freeze_and_gradient(embedding)
        load_state.return_value["model.encoder.embed_tokens.weight"] = weight + 1
        with self.assertRaises(ValueError):
            load_frozen_marian_input("unused")
        load_state.return_value["model.encoder.embed_tokens.weight"] = weight[:3]
        load_state.return_value["model.shared.weight"] = weight[:3]
        with self.assertRaises(ValueError):
            load_frozen_marian_input("unused")


if __name__ == "__main__":
    unittest.main()
