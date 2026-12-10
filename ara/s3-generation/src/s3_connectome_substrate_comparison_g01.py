#!/usr/bin/env python3
"""G01 fixed-substrate comparison using a MaleCNS connectome subgraph.

This pilot compares state dynamics, not biological cognition. The MaleCNS
weights are unsigned anatomical contact counts. Only task readout heads train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn
import torch.nn.functional as F


CLAIM = "S3-CONNECTOME-SUBSTRATE-COMPARISON-G01"
ANNOTATION_SHA256 = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"
EDGE_SHA256 = "e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1"
FULL_NODES = 166_700
FULL_EDGES = 25_582_938
FULL_CONTACTS = 124_177_617


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def normalize_rows(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    matrix = matrix.tocsr().astype(np.float32)
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    matrix.data /= np.repeat(np.maximum(sums, 1.0), np.diff(matrix.indptr))
    return matrix


def matrix_manifest(matrix: sparse.csr_matrix) -> dict:
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    return {
        "nodes": int(matrix.shape[0]),
        "directed_edges": int(matrix.nnz),
        "zero_incoming": int(np.count_nonzero(row_sum == 0)),
        "row_sum_min": float(row_sum.min()) if len(row_sum) else 0.0,
        "row_sum_max": float(row_sum.max()) if len(row_sum) else 0.0,
        "data_min": float(matrix.data.min()) if matrix.nnz else 0.0,
        "data_max": float(matrix.data.max()) if matrix.nnz else 0.0,
    }


def save_csr(path: Path, matrix: sparse.csr_matrix, ids: np.ndarray, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        data=matrix.data.astype(np.float32),
        indices=matrix.indices.astype(np.int32),
        indptr=matrix.indptr.astype(np.int32),
        shape=np.asarray(matrix.shape, dtype=np.int64),
        ids=ids.astype(np.int64),
    )
    manifest = {**manifest, **matrix_manifest(matrix), "npz_sha256": sha256(path)}
    write_json(path.with_suffix(".json"), manifest)


def load_csr(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, dict]:
    payload = np.load(path)
    shape = tuple(int(x) for x in payload["shape"])
    matrix = sparse.csr_matrix(
        (payload["data"], payload["indices"], payload["indptr"]),
        shape=shape,
        copy=False,
    )
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path) != manifest["npz_sha256"]:
        raise ValueError(f"graph hash mismatch: {path}")
    return matrix, payload["ids"].copy(), manifest


def prepare_malecns(args) -> None:
    try:
        import pyarrow as pa
        import pyarrow.feather as feather
    except ImportError as exc:
        raise RuntimeError("prepare mode requires pyarrow") from exc

    annotations_path = Path(args.annotations)
    edges_path = Path(args.edges)
    if sha256(annotations_path) != ANNOTATION_SHA256:
        raise ValueError("unexpected MaleCNS annotation file hash")
    if sha256(edges_path) != EDGE_SHA256:
        raise ValueError("unexpected MaleCNS edge file hash")

    annotations = feather.read_table(
        annotations_path, columns=["bodyId", "superclass", "status"]
    )
    ids = np.asarray(annotations["bodyId"], dtype=np.int64)
    keep = np.asarray([bool(value) for value in annotations["superclass"].to_pylist()])
    keep &= np.asarray([value != "Glia" for value in annotations["status"].to_pylist()])
    ids = np.sort(ids[keep])
    if len(ids) != FULL_NODES or len(np.unique(ids)) != FULL_NODES:
        raise ValueError(f"retained node contract failed: {len(ids)}")

    weighted_degree = np.zeros(len(ids), dtype=np.int64)
    retained_edges = 0
    retained_contacts = 0
    raw_rows = 0
    with pa.memory_map(str(edges_path), "r") as mapped:
        reader = pa.ipc.open_file(mapped)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            pre, post, weight = [
                np.asarray(batch.column(batch.schema.get_field_index(name)))
                for name in ("body_pre", "body_post", "weight")
            ]
            pre_index = np.searchsorted(ids, pre)
            post_index = np.searchsorted(ids, post)
            valid = (pre_index < len(ids)) & (post_index < len(ids))
            valid &= ids[np.minimum(pre_index, len(ids) - 1)] == pre
            valid &= ids[np.minimum(post_index, len(ids) - 1)] == post
            pi = pre_index[valid]
            qi = post_index[valid]
            wi = weight[valid].astype(np.int64)
            np.add.at(weighted_degree, pi, wi)
            np.add.at(weighted_degree, qi, wi)
            retained_edges += len(pi)
            retained_contacts += int(wi.sum(dtype=np.int64))
            raw_rows += len(pre)
    if retained_edges != FULL_EDGES or retained_contacts != FULL_CONTACTS:
        raise ValueError(
            f"full graph contract failed: edges={retained_edges}, contacts={retained_contacts}"
        )

    node_count = args.nodes
    if node_count < 3 or (node_count + 1) & node_count:
        raise ValueError("--nodes must equal 2^k-1")
    order = np.lexsort((ids, -weighted_degree))
    selected_global = np.sort(order[:node_count])
    selected_ids = ids[selected_global]

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    with pa.memory_map(str(edges_path), "r") as mapped:
        reader = pa.ipc.open_file(mapped)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            pre, post, weight = [
                np.asarray(batch.column(batch.schema.get_field_index(name)))
                for name in ("body_pre", "body_post", "weight")
            ]
            pre_local = np.searchsorted(selected_ids, pre)
            post_local = np.searchsorted(selected_ids, post)
            valid = (pre_local < node_count) & (post_local < node_count)
            valid &= selected_ids[np.minimum(pre_local, node_count - 1)] == pre
            valid &= selected_ids[np.minimum(post_local, node_count - 1)] == post
            rows.append(post_local[valid].astype(np.int32))
            cols.append(pre_local[valid].astype(np.int32))
            values.append(weight[valid].astype(np.float32))

    row = np.concatenate(rows)
    col = np.concatenate(cols)
    value = np.concatenate(values)
    raw_subgraph_edges = len(row)
    fly = sparse.coo_matrix((value, (row, col)), shape=(node_count, node_count)).tocsr()
    fly.sum_duplicates()
    fly = normalize_rows(fly)

    rng = np.random.default_rng(args.graph_seed)
    permuted = rng.permutation(len(row))
    rewired_row = row[permuted]
    rewired_value = value[permuted]
    rewired = sparse.coo_matrix(
        (rewired_value, (rewired_row, col)), shape=(node_count, node_count)
    ).tocsr()
    rewired.sum_duplicates()
    rewired = normalize_rows(rewired)

    output = Path(args.graph_dir)
    common = {
        "claim": CLAIM,
        "source_release": "MaleCNS v1.0",
        "source_annotation_sha256": ANNOTATION_SHA256,
        "source_edge_sha256": EDGE_SHA256,
        "retention": "nonempty superclass, status != Glia, both endpoints retained",
        "full_nodes": FULL_NODES,
        "full_directed_edges": retained_edges,
        "full_synaptic_contacts": retained_contacts,
        "raw_edge_rows": raw_rows,
        "selection": "top weighted total contact degree; ties by ascending exact bodyId",
        "selection_weighted_degree_min": int(weighted_degree[selected_global].min()),
        "selection_weighted_degree_max": int(weighted_degree[selected_global].max()),
        "raw_induced_edge_rows": raw_subgraph_edges,
        "matrix_orientation": "row=postsynaptic, column=presynaptic",
        "normalization": "unsigned contact count divided by incoming row sum",
        "biological_dynamics": False,
    }
    save_csr(output / "fly.npz", fly, selected_ids, {**common, "arm": "fly"})
    save_csr(
        output / "rewired.npz",
        rewired,
        selected_ids,
        {
            **common,
            "arm": "rewired",
            "rewire": "global permutation of (post endpoint, weight) pairs before duplicate aggregation",
            "graph_seed": args.graph_seed,
        },
    )
    write_json(output / "prepare_summary.json", {
        "claim": CLAIM,
        "fly": json.loads((output / "fly.json").read_text(encoding="utf-8")),
        "rewired": json.loads((output / "rewired.json").read_text(encoding="utf-8")),
    })


def prepare_synthetic(args) -> None:
    """Create tiny deterministic graph files for implementation smoke only."""
    matrix = make_treeheap_graph(args.nodes)
    coo = matrix.tocoo()
    rng = np.random.default_rng(args.graph_seed)
    permutation = rng.permutation(matrix.nnz)
    rewired = sparse.coo_matrix(
        (coo.data[permutation], (coo.row[permutation], coo.col)),
        shape=matrix.shape,
    ).tocsr()
    rewired.sum_duplicates()
    rewired = normalize_rows(rewired)
    ids = np.arange(args.nodes, dtype=np.int64)
    output = Path(args.graph_dir)
    save_csr(output / "fly.npz", matrix, ids, {
        "claim": CLAIM,
        "arm": "synthetic_fly",
        "implementation_smoke_only": True,
    })
    save_csr(output / "rewired.npz", rewired, ids, {
        "claim": CLAIM,
        "arm": "synthetic_rewired",
        "implementation_smoke_only": True,
        "graph_seed": args.graph_seed,
    })


def make_treeheap_graph(nodes: int) -> sparse.csr_matrix:
    leaves = (nodes + 1) // 2
    leaf_start = leaves - 1
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []

    def add(dst: int, src: int, weight: float = 1.0) -> None:
        rows.append(dst)
        cols.append(src)
        values.append(weight)

    for parent in range(leaf_start):
        for child in (2 * parent + 1, 2 * parent + 2):
            add(parent, child)
            add(child, parent)
    stages = int(math.log2(leaves))
    for stage in range(stages):
        bit = 1 << stage
        for left in range(leaves):
            if left & bit:
                continue
            right = left ^ bit
            add(leaf_start + left, leaf_start + right)
            add(leaf_start + right, leaf_start + left)
    graph = sparse.coo_matrix((values, (rows, cols)), shape=(nodes, nodes)).tocsr()
    graph.sum_duplicates()
    return normalize_rows(graph)


class FixedReservoir:
    def __init__(
        self,
        matrix: sparse.csr_matrix,
        vocab: int,
        embedding_dim: int,
        feature_dim: int,
        seed: int,
        device: str,
    ):
        self.nodes = matrix.shape[0]
        self.feature_dim = feature_dim
        self.device = torch.device(device)
        coo = matrix.tocoo()
        indices = torch.from_numpy(np.stack([coo.row, coo.col]).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32))
        self.matrix = torch.sparse_coo_tensor(indices, values, coo.shape).coalesce().to(self.device)
        rng = np.random.default_rng(seed)
        embeddings = rng.standard_normal((vocab, embedding_dim)).astype(np.float32)
        embeddings /= np.sqrt(np.mean(embeddings * embeddings, axis=1, keepdims=True) + 1e-6)
        self.embeddings = torch.from_numpy(embeddings).to(self.device)
        projection = rng.standard_normal((embedding_dim, feature_dim)).astype(np.float32)
        projection /= np.sqrt(embedding_dim)
        self.input_projection = torch.from_numpy(projection).to(self.device)
        self.input_bins = torch.from_numpy(
            rng.integers(0, feature_dim, self.nodes, dtype=np.int64)
        ).to(self.device)
        self.input_sign = torch.from_numpy(
            rng.choice(np.asarray([-1.0, 1.0], np.float32), self.nodes)
        ).to(self.device)
        self.output_bins = torch.from_numpy(
            rng.integers(0, feature_dim, self.nodes, dtype=np.int64)
        ).to(self.device)
        self.output_sign = torch.from_numpy(
            rng.choice(np.asarray([-1.0, 1.0], np.float32), self.nodes)
        ).to(self.device)
        counts = torch.bincount(self.output_bins, minlength=feature_dim).float().sqrt().clamp_min(1.0)
        self.output_scale = counts

    def _pool(self, state: torch.Tensor) -> torch.Tensor:
        batch = state.shape[0]
        pooled = torch.zeros((batch, self.feature_dim), device=self.device)
        index = self.output_bins.unsqueeze(0).expand(batch, -1)
        pooled.scatter_add_(1, index, state * self.output_sign)
        pooled /= self.output_scale
        pooled /= pooled.square().mean(1, keepdim=True).add(1e-6).sqrt()
        return pooled

    @torch.no_grad()
    def encode(
        self,
        tokens: torch.Tensor,
        delays: tuple[int, ...],
        mode: str = "intact",
    ) -> dict[int, torch.Tensor]:
        if mode not in {"intact", "no_edges"}:
            raise ValueError(f"unknown reservoir mode: {mode}")
        tokens = tokens.to(self.device)
        batch = tokens.shape[0]
        state = torch.zeros((batch, self.nodes), device=self.device)
        for position in range(tokens.shape[1]):
            embedding = self.embeddings[tokens[:, position]]
            code = embedding @ self.input_projection
            code /= code.square().mean(1, keepdim=True).add(1e-6).sqrt()
            drive = 0.6 * state + 0.4 * code[:, self.input_bins] * self.input_sign
            if mode == "no_edges":
                state.zero_()
            else:
                state = torch.tanh(torch.sparse.mm(self.matrix, drive.T).T)
        outputs = {0: self._pool(state).cpu()}
        for step in range(1, max(delays) + 1):
            if mode == "no_edges":
                state.zero_()
            else:
                state = torch.tanh(torch.sparse.mm(self.matrix, (0.6 * state).T).T)
            if step in delays:
                outputs[step] = self._pool(state).cpu()
        return outputs


class DirectFeatures:
    def __init__(self, vocab: int, length: int, embedding_dim: int, feature_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        embeddings = rng.standard_normal((vocab, embedding_dim)).astype(np.float32)
        embeddings /= np.sqrt(np.mean(embeddings * embeddings, axis=1, keepdims=True) + 1e-6)
        projection = rng.standard_normal((length * embedding_dim, feature_dim)).astype(np.float32)
        projection /= np.sqrt(length * embedding_dim)
        self.embeddings = torch.from_numpy(embeddings)
        self.projection = torch.from_numpy(projection)

    def encode(self, tokens: torch.Tensor, delays: tuple[int, ...]) -> dict[int, torch.Tensor]:
        flat = self.embeddings[tokens].reshape(len(tokens), -1)
        feature = flat @ self.projection
        feature /= feature.square().mean(1, keepdim=True).add(1e-6).sqrt()
        return {delay: feature.clone() for delay in delays}


def extract_features(encoder, tokens: torch.Tensor, delays: tuple[int, ...], batch: int) -> dict[int, torch.Tensor]:
    chunks = {delay: [] for delay in delays}
    for start in range(0, len(tokens), batch):
        result = encoder.encode(tokens[start:start + batch], delays)
        for delay in delays:
            chunks[delay].append(result[delay])
    return {delay: torch.cat(values) for delay, values in chunks.items()}


def split_indices(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(count, generator=generator)
    train_end = int(0.8 * count)
    valid_end = int(0.9 * count)
    return order[:train_end], order[train_end:valid_end], order[valid_end:]


def fit_echo_head(
    features: torch.Tensor,
    targets: torch.Tensor,
    split: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    vocab: int,
    seed: int,
    epochs: int,
    lr: float,
    device: str,
) -> tuple[nn.Module, dict]:
    train_index, valid_index, test_index = split
    torch.manual_seed(seed)
    head = nn.Linear(features.shape[1], targets.shape[1] * vocab).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    train_x = features[train_index].to(device)
    train_y = targets[train_index].to(device)
    best_state = None
    best_valid = float("inf")
    trace = []
    for epoch in range(epochs):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_x).view(len(train_x), targets.shape[1], vocab)
        loss = F.cross_entropy(logits.reshape(-1, vocab), train_y.reshape(-1))
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0:
            head.eval()
            with torch.no_grad():
                valid_logits = head(features[valid_index].to(device)).view(
                    len(valid_index), targets.shape[1], vocab
                )
                valid_loss = F.cross_entropy(
                    valid_logits.reshape(-1, vocab), targets[valid_index].to(device).reshape(-1)
                )
            valid_value = float(valid_loss.detach())
            trace.append({
                "epoch": epoch + 1,
                "train_nll": float(loss.detach()),
                "valid_nll": valid_value,
            })
            if valid_value < best_valid:
                best_valid = valid_value
                best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()

    def metrics(index: torch.Tensor, shuffled: bool = False) -> dict:
        x = features[index]
        if shuffled:
            x = x[torch.roll(torch.arange(len(x)), 1)]
        with torch.no_grad():
            logits = head(x.to(device)).view(len(index), targets.shape[1], vocab)
            y = targets[index].to(device)
            nll = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            prediction = logits.argmax(-1)
        return {
            "nll": float(nll),
            "token_accuracy": float((prediction == y).float().mean()),
            "exact_accuracy": float((prediction == y).all(1).float().mean()),
        }

    result = {
        "trainable_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "best_valid_nll": best_valid,
        "trace": trace,
        "test": metrics(test_index),
        "test_feature_shift": metrics(test_index, shuffled=True),
    }
    return head.cpu(), result


def fit_presence_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    split: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    seed: int,
    epochs: int,
    lr: float,
    device: str,
) -> tuple[nn.Module, dict]:
    train_index, valid_index, test_index = split
    torch.manual_seed(seed)
    head = nn.Linear(features.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    best_state = None
    best_valid = float("inf")
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features[train_index].to(device)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, labels[train_index].to(device))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            valid_loss = F.binary_cross_entropy_with_logits(
                head(features[valid_index].to(device)).squeeze(1), labels[valid_index].to(device)
            )
        valid_value = float(valid_loss.detach())
        if valid_value < best_valid:
            best_valid = valid_value
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    with torch.no_grad():
        logits = head(features[test_index].to(device)).squeeze(1)
        predictions = logits >= 0
        accuracy = float(
            (predictions == labels[test_index].to(device).bool()).float().mean()
        )
    return head.cpu(), {"best_valid_bce": best_valid, "test_accuracy": accuracy}


def run(args) -> None:
    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fly, ids, fly_manifest = load_csr(Path(args.graph_dir) / "fly.npz")
    rewired, rewired_ids, rewired_manifest = load_csr(Path(args.graph_dir) / "rewired.npz")
    if not np.array_equal(ids, rewired_ids):
        raise ValueError("fly and rewired node IDs differ")
    treeheap = make_treeheap_graph(len(ids))

    generator = torch.Generator().manual_seed(args.seed + 1)
    tokens = torch.randint(0, args.vocab, (args.samples, args.length), generator=generator)
    split = split_indices(args.samples, args.seed + 2)
    delays = tuple(sorted(set(args.delays)))
    arms = {
        "fly": FixedReservoir(
            fly, args.vocab, args.embedding_dim, args.feature_dim,
            args.interface_seed, args.device,
        ),
        "rewired": FixedReservoir(
            rewired, args.vocab, args.embedding_dim, args.feature_dim,
            args.interface_seed, args.device,
        ),
        "treeheap": FixedReservoir(
            treeheap, args.vocab, args.embedding_dim, args.feature_dim,
            args.interface_seed, args.device,
        ),
        "direct": DirectFeatures(
            args.vocab, args.length, args.embedding_dim, args.feature_dim,
            args.interface_seed,
        ),
    }
    graph_manifests = {
        "fly": fly_manifest,
        "rewired": rewired_manifest,
        "treeheap": matrix_manifest(treeheap),
        "direct": {"nodes": 0, "directed_edges": 0},
    }
    arm_results = {}
    for arm_index, (name, encoder) in enumerate(arms.items()):
        features = extract_features(encoder, tokens, delays, args.feature_batch)
        no_edges_exact_zero = None
        if isinstance(encoder, FixedReservoir):
            disconnected = encoder.encode(tokens[:4], delays, mode="no_edges")
            no_edges_exact_zero = all(
                torch.count_nonzero(value).item() == 0 for value in disconnected.values()
            )
            if not no_edges_exact_zero:
                raise RuntimeError(f"{name} disconnected state was not exactly zero")
        delay_results = {}
        for delay in delays:
            _, metrics = fit_echo_head(
                features[delay], tokens, split, args.vocab,
                args.seed + 100, args.head_epochs,
                args.lr, args.device,
            )
            delay_results[str(delay)] = metrics

        presence_generator = torch.Generator().manual_seed(args.seed + 200)
        presence_tokens = torch.randint(
            1, args.vocab, (args.presence_samples, args.length), generator=presence_generator
        )
        labels = torch.arange(args.presence_samples).remainder(2).float()
        positive = labels.bool()
        presence_tokens[positive, 0] = 0
        presence_features = extract_features(
            encoder, presence_tokens, (0,), args.feature_batch
        )[0]
        presence_split = split_indices(args.presence_samples, args.seed + 201)
        presence_head, presence_metrics = fit_presence_head(
            presence_features, labels, presence_split,
            args.seed + 300, args.head_epochs,
            args.lr, args.device,
        )
        repeat_probe = {}
        with torch.no_grad():
            for repeats in (0, 1, 2, 4, 8):
                probe = torch.randint(
                    1, args.vocab, (args.repeat_probe_samples, args.length),
                    generator=torch.Generator().manual_seed(args.seed + 400 + repeats),
                )
                probe[:, :min(repeats, args.length)] = 0
                probe_features = extract_features(
                    encoder, probe, (0,), args.feature_batch
                )[0]
                logits = presence_head(probe_features).squeeze(1)
                repeat_probe[str(repeats)] = {
                    "mean_logit": float(logits.mean()),
                    "std_logit": float(logits.std(unbiased=False)),
                    "positive_rate": float((logits >= 0).float().mean()),
                }
        finite = all(torch.isfinite(value).all().item() for value in features.values())
        variance = {str(delay): float(value.var(unbiased=False)) for delay, value in features.items()}
        arm_results[name] = {
            "graph": graph_manifests[name],
            "features_finite": finite,
            "feature_variance": variance,
            "no_edges_exact_zero": no_edges_exact_zero,
            "echo_by_delay": delay_results,
            "presence": presence_metrics,
            "repeat_probe": repeat_probe,
        }

    causality = {
        name: result["echo_by_delay"]["0"]["test"]["token_accuracy"]
        - result["echo_by_delay"]["0"]["test_feature_shift"]["token_accuracy"]
        for name, result in arm_results.items()
    }
    repeat_monotonic = {
        name: all(
            result["repeat_probe"][str(right)]["mean_logit"]
            >= result["repeat_probe"][str(left)]["mean_logit"]
            for left, right in zip((0, 1, 2, 4), (1, 2, 4, 8))
        )
        for name, result in arm_results.items()
    }
    summary = {
        "claim": CLAIM,
        "status": "pilot_observation",
        "seed": args.seed,
        "interface_seed": args.interface_seed,
        "device": args.device,
        "config": {
            "samples": args.samples,
            "presence_samples": args.presence_samples,
            "repeat_probe_samples": args.repeat_probe_samples,
            "vocab": args.vocab,
            "length": args.length,
            "embedding_dim": args.embedding_dim,
            "feature_dim": args.feature_dim,
            "delays": delays,
            "head_epochs": args.head_epochs,
            "lr": args.lr,
        },
        "arms": arm_results,
        "input_causality_token_accuracy_drop": causality,
        "repeat_mean_logit_monotonic": repeat_monotonic,
        "elapsed_seconds": time.time() - started,
        "limitations": [
            "single data seed and interface seed",
            "top-degree induced MaleCNS subgraph",
            "treeheap arm is a fixed graph recurrence, not reversible FOLD/UNFOLD",
            "direct arm is an information upper bound, not an edge-compute-matched control",
            "synthetic tokens do not establish language or semantics",
        ],
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({
        "claim": CLAIM,
        "elapsed_seconds": summary["elapsed_seconds"],
        "delay0_token_accuracy": {
            name: result["echo_by_delay"]["0"]["test"]["token_accuracy"]
            for name, result in arm_results.items()
        },
        "delay8_token_accuracy": {
            name: result["echo_by_delay"].get("8", {}).get("test", {}).get("token_accuracy")
            for name, result in arm_results.items()
        },
        "causality_drop": causality,
        "repeat_monotonic": repeat_monotonic,
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--annotations", required=True)
    prepare.add_argument("--edges", required=True)
    prepare.add_argument("--graph-dir", required=True)
    prepare.add_argument("--nodes", type=int, default=4095)
    prepare.add_argument("--graph-seed", type=int, default=13101)

    synthetic = subparsers.add_parser("synthetic")
    synthetic.add_argument("--graph-dir", required=True)
    synthetic.add_argument("--nodes", type=int, default=31)
    synthetic.add_argument("--graph-seed", type=int, default=13101)

    experiment = subparsers.add_parser("run")
    experiment.add_argument("--graph-dir", required=True)
    experiment.add_argument("--out", required=True)
    experiment.add_argument("--samples", type=int, default=2048)
    experiment.add_argument("--presence-samples", type=int, default=2048)
    experiment.add_argument("--repeat-probe-samples", type=int, default=256)
    experiment.add_argument("--vocab", type=int, default=64)
    experiment.add_argument("--length", type=int, default=8)
    experiment.add_argument("--embedding-dim", type=int, default=64)
    experiment.add_argument("--feature-dim", type=int, default=128)
    experiment.add_argument("--delays", type=int, nargs="+", default=[0, 2, 4, 8])
    experiment.add_argument("--feature-batch", type=int, default=64)
    experiment.add_argument("--head-epochs", type=int, default=120)
    experiment.add_argument("--lr", type=float, default=0.01)
    experiment.add_argument("--seed", type=int, default=13101)
    experiment.add_argument("--interface-seed", type=int, default=13102)
    experiment.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.command == "prepare":
        prepare_malecns(arguments)
    elif arguments.command == "synthetic":
        prepare_synthetic(arguments)
    else:
        run(arguments)
