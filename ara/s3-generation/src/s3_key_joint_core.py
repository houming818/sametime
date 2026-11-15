"""Trainable single-node joint transform; not a formal experiment runner.

Writer: Trinity / Cen-01 (Codex)
"""
import math

import torch
from torch import nn


ARMS = ("identity", "fixed_mix", "uniform_keys", "qk_keys")


class JointTransform(nn.Module):
    """Map a concatenated pair of hidden states to a same-width output."""

    def __init__(self, arm, hidden_dim, key_count, seed):
        super().__init__()
        if arm not in ARMS or hidden_dim <= 0 or key_count < 2:
            raise ValueError("invalid arm, hidden dimension or key count")
        self.arm = arm
        self.hidden_dim = hidden_dim
        width = 2 * hidden_dim
        generator = torch.Generator(device="cpu").manual_seed(seed)
        identity = torch.eye(width)
        initial_keys = identity.unsqueeze(0) + 0.01 * torch.randn(
            key_count, width, width, generator=generator
        )
        self.keys = nn.Parameter(initial_keys, requires_grad=arm in ("uniform_keys", "qk_keys"))
        random_matrix = torch.randn(width, width, generator=generator)
        fixed_matrix, _ = torch.linalg.qr(random_matrix)
        self.register_buffer("fixed_matrix", fixed_matrix)
        self.query_projection = nn.Linear(width, width, bias=False)
        self.key_projection = nn.Linear(width, width, bias=False)
        self.query_projection.requires_grad_(arm == "qk_keys")
        self.key_projection.requires_grad_(arm == "qk_keys")

    def forward(self, combined_hidden):
        if combined_hidden.ndim != 2 or combined_hidden.shape[-1] != 2 * self.hidden_dim:
            raise ValueError("expected [batch, 2 * hidden_dim]")
        if self.arm == "identity":
            return combined_hidden, None
        if self.arm == "fixed_mix":
            return combined_hidden @ self.fixed_matrix.T, None
        transformed = torch.einsum("kij,bj->bki", self.keys, combined_hidden)
        if self.arm == "uniform_keys":
            weights = combined_hidden.new_full((combined_hidden.shape[0], self.keys.shape[0]), 1 / self.keys.shape[0])
        else:
            # Each matrix contributes a key descriptor; rows are the output axis.
            key_descriptors = self.keys.mean(dim=1)
            query = self.query_projection(combined_hidden)
            projected_keys = self.key_projection(key_descriptors)
            scores = query @ projected_keys.T / math.sqrt(combined_hidden.shape[-1])
            weights = torch.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * transformed).sum(dim=1), weights


class InverseReader(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        width = 2 * hidden_dim
        self.network = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, transformed):
        return self.network(transformed)
