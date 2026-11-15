"""Short real-text throughput probe; not a formal training runner."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from s3_key_joint_echo_smoke import prepare_pairs
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_gpu_health import read_health


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshot', required=True)
    p.add_argument('--corpus', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=100)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    health = read_health()
    if abs(health['power_limit_w'] - 270.) > .1:
        raise RuntimeError('power limit is not 270W')
    torch.manual_seed(20261115)
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    embedding = embedding.cuda().eval()
    pairs, split_hashes, scanned = prepare_pairs(args.corpus, tokenizer, {'train': 512, 'valid': 128, 'test': 128})
    train_ids = pairs['train'].cuda()
    frozen_table = F.normalize(embedding.weight.float(), dim=1)
    eye = torch.eye(1024, device='cuda')
    generator = torch.Generator(device='cuda').manual_seed(20261115)
    basis = eye[None] + .01 * torch.randn(4, 1024, 1024, device='cuda', generator=generator)
    fixed, _ = torch.linalg.qr(torch.randn(1024, 1024, device='cuda', generator=generator))
    results = {}
    for arm in ['identity', 'fixed_mix', 'uniform_keys', 'qk_keys']:
        torch.manual_seed(20261115)
        keys = nn.Parameter(basis.clone(), requires_grad=arm in ('uniform_keys', 'qk_keys'))
        query = nn.Linear(1024, 1024, bias=False, device='cuda')
        key_projection = nn.Linear(1024, 1024, bias=False, device='cuda')
        query.requires_grad_(arm == 'qk_keys')
        key_projection.requires_grad_(arm == 'qk_keys')
        reader = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)).cuda()
        params = list(reader.parameters()) + ([keys] if keys.requires_grad else [])
        if arm == 'qk_keys':
            params += list(query.parameters()) + list(key_projection.parameters())
        optimizer = torch.optim.AdamW(params, lr=.001)
        batchgen = torch.Generator(device='cuda').manual_seed(20261116)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(args.steps):
            batch = train_ids[torch.randint(len(train_ids), (8,), generator=batchgen, device='cuda')]
            x = embedding(batch).reshape(8, 1024).detach()
            if arm == 'identity':
                y = x
            elif arm == 'fixed_mix':
                y = x @ fixed.T
            else:
                transformed = torch.einsum('kij,bj->bki', keys, x)
                if arm == 'uniform_keys':
                    weights = torch.full((8, 4), .25, device='cuda')
                else:
                    key_descriptors = keys.mean(dim=1)
                    weights = torch.softmax(query(x) @ key_projection(key_descriptors).T / math.sqrt(1024), dim=-1)
                y = (weights[..., None] * transformed).sum(1)
            recovered = reader(y)
            token_scores = F.normalize(recovered.reshape(-1, 512), dim=-1) @ frozen_table.T / .1
            loss = F.mse_loss(recovered, x) + F.cross_entropy(token_scores, batch.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or any(v.grad is not None and not torch.isfinite(v.grad).all() for v in params):
                raise RuntimeError('nonfinite loss/gradient')
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        results[arm] = {'steps': args.steps, 'seconds': elapsed, 'steps_per_second': args.steps / elapsed,
                        'peak_mib': torch.cuda.max_memory_allocated() / (1024**2), 'last_loss': float(loss),
                        'trainable_parameters': sum(v.numel() for v in params), 'health': read_health()}
        print(json.dumps({'arm': arm, **results[arm]}), flush=True)
        del optimizer, reader, keys, query, key_projection
        torch.cuda.empty_cache()
    result = {'status': 'throughput_only', 'results': results, 'split_hashes': split_hashes, 'scanned': scanned,
              'limitations': ['prototype objective and attention are not yet an agreed formal contract', 'no validation, held-out evaluation, checkpoint or resume test', 'seeded samples may overlap the previous smoke']}
    (out / 'throughput.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
