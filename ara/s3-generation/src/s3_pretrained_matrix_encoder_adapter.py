"""Fixed-width frozen embedding adapter for the historical TreeQK encoder.

Only fully populated eight-token inputs are supported: applying an unmasked
matrix permutation to padded sequences would leak padding between positions.
"""
import torch
from torch import nn


class PretrainedMatrixEmbedding(nn.Module):
    def __init__(self, pretrained_table, output_dim, matrix_view, mode, pad_id):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(pretrained_table.clone(), freeze=True)
        self.projection = nn.Linear(pretrained_table.shape[1], output_dim)
        self.matrix_view = matrix_view
        self.mode = mode
        self.pad_id = pad_id

    def forward(self, token_ids):
        if token_ids.ndim != 2 or token_ids.shape[1] != 8:
            raise ValueError("matrix adapter requires fixed eight-token windows")
        if torch.any(token_ids == self.pad_id):
            raise ValueError("padding is unsupported in matrix-view windows")
        return self.projection(self.matrix_view(self.embedding(token_ids), self.mode))


def install_frozen_input(model, pretrained_table, output_dim, matrix_view, mode):
    if model.encoder.heap_width != 8:
        raise ValueError("adapter requires heap width 8")
    model.encoder.embedding = PretrainedMatrixEmbedding(pretrained_table, output_dim, matrix_view, mode, model.encoder.pad)
    return model


class NextTokenQK(nn.Module):
    """Expose the historical teacher-forced QK decoder as an eight-token predictor."""

    def __init__(self, model, bos):
        super().__init__()
        self.model = model
        self.bos = bos

    def forward(self, source, mode):
        self.model.encoder.embedding.mode = mode
        lengths = torch.full((len(source),), 8, device=source.device, dtype=torch.long)
        # The historical decoder uses BOS as previous input for its first step;
        # the placeholder target is not read until after that step.
        placeholder = torch.zeros((len(source), 1), device=source.device, dtype=torch.long)
        logits, _ = self.model.teacher(source, lengths, placeholder, self.bos)
        return logits[:, 0]
