"""One probabilistic heap supplies both QK keys and context readout."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class PairwiseJS(torch.autograd.Function):
    """Recompute small child blocks in backward rather than retaining B*L*C."""
    @staticmethod
    def forward(ctx, p, q):
        ctx.save_for_backward(p, q)
        output = p.new_empty((len(p), len(q)))
        for start in range(0, len(q), 4):
            child = q[start:start + 4]
            middle = (p[:, None] + child[None]) / 2
            output[:, start:start + 4] = ((p[:, None] * (p[:, None].clamp_min(1e-30).log() - middle.clamp_min(1e-30).log())).sum(-1)
                                           + (child[None] * (child[None].clamp_min(1e-30).log() - middle.clamp_min(1e-30).log())).sum(-1)) / 2
        return output

    @staticmethod
    def backward(ctx, gradient):
        p, q = ctx.saved_tensors
        dp = torch.zeros_like(p) if ctx.needs_input_grad[0] else None
        dq = torch.zeros_like(q) if ctx.needs_input_grad[1] else None
        for start in range(0, len(q), 4):
            child = q[start:start + 4]
            log_middle = ((p[:, None] + child[None]) / 2).clamp_min(1e-30).log()
            weight = gradient[:, start:start + 4, None] / 2
            if dp is not None:
                dp += (weight * (p[:, None].clamp_min(1e-30).log() - log_middle)).sum(1)
            if dq is not None:
                dq[start:start + 4] = (weight * (child[None].clamp_min(1e-30).log() - log_middle)).sum(0)
        return dp, dq


class JointFallingTree(nn.Module):
    def __init__(self, initial_background, dimension=64, seed=20261020, arm="qk"):
        super().__init__()
        leaves, contexts = initial_background.shape
        if leaves < 2 or leaves & (leaves - 1):
            raise ValueError("leaf count must be a power of two >= 2")
        self.leaves, self.contexts = leaves, contexts
        self.depth, self.dimension, self.arm = leaves.bit_length() - 1, dimension, arm
        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(dimension, contexts, generator=generator)
        self.wq = nn.Parameter(projection.clone(), requires_grad=arm == "qk")
        self.wk = nn.Parameter(projection.clone(), requires_grad=arm == "qk")
        self.beta = nn.Parameter(initial_background.clamp_min(1e-30).log())
        self.prior = nn.Parameter(torch.zeros(leaves - 1), requires_grad=arm != "hash")

    def backgrounds(self):
        log_leaf = self.beta.log_softmax(-1)
        levels = [log_leaf.exp()]
        for depth in range(self.depth - 1, -1, -1):
            count = 1 << depth
            rho = self.prior[count - 1:2 * count - 1].sigmoid()[:, None]
            child = levels[-1].reshape(count, 2, self.contexts)
            levels.append((1 - rho) * child[:, 0] + rho * child[:, 1])
        return list(reversed(levels)), log_leaf

    def encode(self, x, fixed_leaf=None, retain_route_grad=False):
        backgrounds, log_leaf = self.backgrounds()
        log_mass = x.new_zeros((len(x), 1))
        masses, logits = [log_mass.exp()], []
        if self.arm == "hash":
            if fixed_leaf is None:
                raise ValueError("fixed hash leaf required")
            for depth in range(1, self.depth + 1):
                index = fixed_leaf // (self.leaves >> depth)
                mass = F.one_hot(index, 1 << depth).to(x.dtype)
                masses.append(mass)
            log_mass = torch.where(masses[-1] > 0, 0.0, -torch.inf)
            return masses, backgrounds, log_leaf, log_mass, logits
        root_query = x.clamp_min(1e-30).sqrt() @ self.wq.T
        for depth in range(self.depth):
            count = 1 << depth
            child = backgrounds[depth + 1]
            if self.arm in ("qk", "frozen_qk"):
                key = child.clamp_min(1e-30).sqrt() @ self.wk.T
                score = (root_query @ key.T).reshape(len(x), count, 2) / math.sqrt(self.dimension)
            elif self.arm == "js":
                score = -PairwiseJS.apply(x, child).reshape(len(x), count, 2)
            else:
                raise ValueError(self.arm)
            a = self.prior[count - 1:2 * count - 1]
            log_prior = torch.stack((F.logsigmoid(-a), F.logsigmoid(a)), -1)
            score = score + log_prior
            if retain_route_grad and score.requires_grad:
                score.retain_grad()
            logits.append(score)
            log_mass = (log_mass[:, :, None] + score.log_softmax(-1)).flatten(1)
            masses.append(log_mass.exp())
        return masses, backgrounds, log_leaf, log_mass, logits

    def loss(self, x, target, fixed_leaf=None, retain_route_grad=False):
        state = self.encode(x, fixed_leaf, retain_route_grad)
        log_mass, log_leaf = state[3], state[2]
        log_probability = torch.logsumexp(log_mass + log_leaf[:, target].T, dim=-1)
        return -log_probability.mean(), log_probability, state


def js(p, q):
    p, q = p.clamp_min(1e-30), q.clamp_min(1e-30)
    middle = (p + q) / 2
    return ((p * (p.log() - middle.log())).sum(-1)
            + (q * (q.log() - middle.log())).sum(-1)) / 2


def route_diagnostics(state):
    masses, backgrounds, _, _, logits = state
    result = []
    for depth, mass in enumerate(masses):
        avg = mass.detach().mean(0)
        row = {"depth": depth, "mass_error": float((mass.sum(-1) - 1).abs().max()),
               "occupancy_entropy": float(-(avg * avg.clamp_min(1e-30).log()).sum()),
               "effective_regions": float((-(avg * avg.clamp_min(1e-30).log()).sum()).exp())}
        if depth < len(logits):
            gate = logits[depth].detach().softmax(-1)
            row["saturated_fraction"] = float((gate.min(-1).values < 1e-4).float().mean())
            grad = logits[depth].grad
            row["logit_gradient_norm"] = None if grad is None else float(grad.norm())
            children = backgrounds[depth + 1].detach().reshape(-1, 2, backgrounds[0].shape[-1])
            row["child_background_js"] = float(js(children[:, 0], children[:, 1]).mean())
        result.append(row)
    return result
