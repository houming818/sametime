"""Inspectable multiresolution READ adapter; does not change the 096 baseline.

STOP probabilities are supplied explicitly, not inferred from token confidence.
All depths share the original QK/Value/decoder parameters. Soft STOP is a
differentiable observation mechanism, NOT a sparse-compute implementation.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from s3_tree_qk_path_encoding_smoke import TreeQKModel


@dataclass
class StopArray:
    states: torch.Tensor       # [batch, heap_nodes, dim]
    values: torch.Tensor       # [batch, heap_nodes, dim]
    mass: torch.Tensor         # [batch, heap_nodes]; sum = 1 per source
    valid: torch.Tensor        # [batch, heap_nodes]; source padding mask
    heap_ids: torch.Tensor     # [heap_nodes]; root = 0
    depths: torch.Tensor       # [heap_nodes]
    paths: torch.Tensor        # [heap_nodes, dim]

    def weighted_context(self):
        """096-compatible baseline; not a claim that summation is sufficient."""
        return (self.mass.unsqueeze(-1) * self.values).sum(1)


class ProgressiveTreeQK(TreeQKModel):
    """Same state_dict as 096; parent Values become explicit read candidates."""

    def __init__(self, arm, vocab, dim, hidden, heap_width, pad):
        if heap_width < 2 or heap_width & (heap_width - 1):
            raise ValueError("heap_width must be a power of two >= 2")
        super().__init__(arm, vocab, dim, hidden, heap_width, pad)

    def prepare_read(self, source, length, intervention="native"):
        if source.ndim != 2 or length.shape != (source.shape[0],):
            raise ValueError("source/length shape mismatch")
        if source.shape[1] > self.encoder.heap_width:
            raise ValueError("source exceeds heap width")
        if bool(((length <= 0) | (length > source.shape[1])).any()):
            raise ValueError("each source must contain at least one valid token")
        levels = self.levels(source, length, intervention)
        d = self.decoder
        paths = [d.path_codes(i, intervention, source.device)
                 for i in range(len(levels))]
        # Source-only projections are cached within this forward graph, never
        # across optimizer steps. Query still changes at every generated token.
        keys = []
        for (h, _), path in zip(levels, paths):
            key_h = h.roll(1, dims=0) if intervention == "key_shuffle" else h
            keys.append(d.key_content(key_h) + d.key_path(path)[None])
        return {
            "levels": levels,
            "paths": paths,
            "keys": keys,
            "parent_queries": [d.query_parent(h) + d.query_path(p)[None]
                               for (h, _), p in zip(levels, paths)],
            "values": [d.value(h) for h, _ in levels],
            "intervention": intervention,
        }

    def depth_stop(self, prepared, depth):
        if not isinstance(depth, int) or not 0 <= depth <= self.decoder.depths:
            raise ValueError("depth outside tree")
        h = prepared["levels"][0][0]
        stop = h.new_zeros((h.shape[0], 2 * self.encoder.heap_width - 1))
        start = (1 << depth) - 1
        stop[:, start:start + (1 << depth)] = 1
        return stop

    def read_array(self, state, prepared, stop_probability):
        d = self.decoder
        levels = prepared["levels"]
        batch = state.shape[0]
        expected = (batch, 2 * d.heap_width - 1)
        if stop_probability.shape != expected:
            raise ValueError(f"STOP shape must be {expected}")
        if not bool(torch.isfinite(stop_probability).all()) or bool(
            ((stop_probability < 0) | (stop_probability > 1)).any()
        ):
            raise ValueError("STOP probabilities must be finite and in [0, 1]")
        base_query = d.query_content(state)
        intervention = prepared["intervention"]
        if intervention == "query_shuffle":
            base_query = base_query.roll(1, dims=0)
        incoming = state.new_ones((batch, 1))
        masses = []
        depths = []
        for depth, (h, mask) in enumerate(levels):
            count = h.shape[1]
            start = count - 1
            gate = stop_probability[:, start:start + count]
            if depth == d.depths:
                gate = torch.ones_like(gate)  # Leaf absorbs remaining mass.
            masses.append(incoming * gate * mask)
            depths.append(torch.full((count,), depth, device=state.device))
            if depth == d.depths:
                break
            query = base_query[:, None] + prepared["parent_queries"][depth]
            key = prepared["keys"][depth + 1].reshape(batch, count, 2, d.dim)
            child_mask = levels[depth + 1][1].reshape(batch, count, 2)
            scores = (query[:, :, None] * key).sum(-1) / math.sqrt(d.dim)
            if d.arm == "uniform" or intervention == "uniform":
                scores = torch.zeros_like(scores)
            if intervention == "left_right_swap":
                scores = scores.flip(-1)
            local = F.softmax(scores.masked_fill(~child_mask, -1e9), dim=-1)
            incoming = (incoming[:, :, None] * (1 - gate[:, :, None])
                        * local * child_mask).reshape(batch, -1)
            # Do not renormalize continuing mass: previously stopped mass
            # remains in the array, and must not be counted again below.
        return StopArray(
            states=torch.cat([h for h, _ in levels], dim=1),
            values=torch.cat(prepared["values"], dim=1),
            mass=torch.cat(masses, dim=1),
            valid=torch.cat([mask for _, mask in levels], dim=1),
            heap_ids=torch.arange(expected[1], device=state.device),
            depths=torch.cat(depths),
            paths=torch.cat(prepared["paths"], dim=0),
        )

    def decode_array(self, previous, state, array):
        context = array.weighted_context()
        d = self.decoder
        next_state = d.cell(torch.cat((d.target_embedding(previous), context), -1), state)
        return d.output(torch.cat((next_state, context), -1)), next_state

    def teacher_at_depth(self, prepared, target, bos, depth, capture=False):
        """One complete teacher-forced sequence at a fixed read resolution."""
        stop = self.depth_stop(prepared, depth)
        state = prepared["levels"][0][0].new_zeros((target.shape[0], self.decoder.hidden))
        previous = torch.full_like(target[:, 0], bos)
        outputs, traces = [], []
        for t in range(target.shape[1]):
            array = self.read_array(state, prepared, stop)
            logits, state = self.decode_array(previous, state, array)
            outputs.append(logits)
            if capture:
                traces.append(array.mass)
            previous = target[:, t]
        return torch.stack(outputs, 1), torch.stack(traces, 1) if capture else None

    @torch.no_grad()
    def generate_at_depth(self, prepared, bos, eos, max_len, depth):
        """Free generation, separate from reference-conditioned NLL."""
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        stop = self.depth_stop(prepared, depth)
        state = prepared["levels"][0][0].new_zeros((stop.shape[0], self.decoder.hidden))
        previous = torch.full((stop.shape[0],), bos, device=state.device, dtype=torch.long)
        done = torch.zeros_like(previous, dtype=torch.bool)
        outputs = []
        for _ in range(max_len):
            array = self.read_array(state, prepared, stop)
            logits, state = self.decode_array(previous, state, array)
            previous = torch.where(done, eos, logits.argmax(-1))
            outputs.append(previous)
            done |= previous.eq(eos)
            if bool(done.all()):
                break
        return torch.stack(outputs, 1)

    def depth_report(self, source, length, target, bos, eos, max_len):
        """Observe every depth; never choose a deployment STOP using test loss."""
        prepared = self.prepare_read(source, length)
        valid = target.ne(self.encoder.pad)
        if not bool(valid.any()):
            raise ValueError("target contains no valid tokens")
        results = []
        for depth in range(self.decoder.depths + 1):
            logits, masses = self.teacher_at_depth(prepared, target, bos, depth, capture=True)
            losses = F.cross_entropy(logits.transpose(1, 2), target,
                                     ignore_index=self.encoder.pad, reduction="none")
            results.append({
                "depth": depth,
                "nll": losses.sum() / valid.sum(),
                "per_row_nll": losses.sum(-1) / valid.sum(-1).clamp_min(1),
                "stop_mass": masses,
                "generated": self.generate_at_depth(prepared, bos, eos, max_len, depth),
            })
        return results
