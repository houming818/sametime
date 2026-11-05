"""Matched fixed-window FOLD models for frozen pretrained input experiments."""
import torch
from torch import nn

from s1_pretrained_matrix_view import matrix_leaf_view


class PretrainedFoldPredictor(nn.Module):
    def __init__(self, initial_table, hidden_size=128, random_input=False):
        super().__init__()
        if initial_table.ndim != 2 or not torch.isfinite(initial_table).all():
            raise ValueError("invalid initial embedding table")
        if random_input:
            initial_table = torch.randn_like(initial_table) * initial_table.std()
        self.embedding = nn.Embedding.from_pretrained(initial_table.clone(), freeze=not random_input)
        self.projection = nn.Linear(initial_table.shape[1], hidden_size)
        self.fold = nn.Linear(2 * hidden_size, hidden_size)
        self.head = nn.Linear(hidden_size, initial_table.shape[0])

    def forward(self, token_ids, mode):
        hidden = matrix_leaf_view(self.embedding(token_ids), mode)
        hidden = self.projection(hidden)
        while hidden.shape[1] > 1:
            hidden = torch.tanh(self.fold(torch.cat((hidden[:, 0::2], hidden[:, 1::2]), dim=-1)))
        return self.head(hidden[:, 0])
