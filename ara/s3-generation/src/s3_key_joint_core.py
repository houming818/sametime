"""Trainable single-node joint transform; not a formal experiment runner.

Writer: Trinity / Cen-01 (Codex)
Updated: Flash-01, 2026-11-15 — Owner decision: keep both score formulas as
separate arms. `qk_keys` keeps the descriptor-query score that taskd 721 ran;
the new `qk_quadratic` arm carries the smoke-registered x^T K x score. Param
counts differ between the two and must be reported, not assumed matched.
Updated: Flash-01, 2026-11-15 (registered before the medium gate) — key init
changed from `I + 0.01*N` to one orthogonal rotation per key. The old init made
both scores inert (entropy == ln key_count, std ~1e-4). Keys are now distinct at
O(1) scale while each K_i stays invertible; a separate generator keeps
`fixed_matrix` identical to earlier runs so the identity/fixed_mix baselines
remain comparable across gates.
"""
import math

import torch
from torch import nn


ARMS = ("identity", "fixed_mix", "uniform_keys", "qk_keys", "qk_quadratic")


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
        # Registered key init: one orthogonal rotation per key (see module doc).
        # Separate generator so `fixed_matrix` stays byte-identical to earlier gates.
        key_generator = torch.Generator(device="cpu").manual_seed(seed + 10007)
        rotations = [
            torch.linalg.qr(torch.randn(width, width, generator=key_generator))[0]
            for _ in range(key_count)
        ]
        initial_keys = torch.stack(rotations)
        self.keys = nn.Parameter(
            initial_keys,
            requires_grad=arm in ("uniform_keys", "qk_keys", "qk_quadratic"),
        )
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
        elif self.arm == "qk_quadratic":
            # Smoke-registered score: scores_i = x^T K_i x / sqrt(width).
            # Near-identity key init makes this score almost constant across keys;
            # record weight dispersion before treating a run as informative.
            scores = (transformed * combined_hidden[:, None, :]).sum(dim=-1) / math.sqrt(combined_hidden.shape[-1])
            weights = torch.softmax(scores, dim=-1)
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


class JointEchoModel(nn.Module):
    def __init__(self, arm, hidden_dim, key_count, seed):
        super().__init__()
        self.transform = JointTransform(arm, hidden_dim, key_count, seed)
        self.reader = InverseReader(hidden_dim)

    def forward(self, combined_hidden):
        transformed, _ = self.transform(combined_hidden)
        return self.reader(transformed)
