"""GPU engineering gate, not the ten-day formal training contract.

Writer: Trinity / Cen-01 (Codex)
Updated: Flash-01, 2026-11-15 — record post-hoc attention diagnostics so a
five-arm run shows whether each input-dependent arm is inert (near-uniform
weights) or actually input-dependent. Diagnostics are observations on the
validation inputs, not a pass/fail gate and not evidence of usefulness.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from s1_pretrained_embedding_io import load_frozen_marian_input
from s1_pretrained_gpu_health import read_health
from s1_pretrained_checkpoint import restore_checkpoint
from s1_pretrained_manifest import sha256_file
from s3_key_joint_core import ARMS, JointEchoModel
from s3_key_joint_echo_smoke import prepare_pairs
from s3_key_joint_train_loop import train_arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--steps', type=int, default=10000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    read_health()
    tokenizer, embedding = load_frozen_marian_input(args.snapshot)
    embedding = embedding.cuda().eval()
    pairs, split_hashes, scanned = prepare_pairs(args.corpus, tokenizer, {'train':512, 'valid':128, 'test':128})
    # Test split is intentionally not evaluated or used for model selection.
    table = F.normalize(embedding.weight.detach().float(), dim=-1)
    sample_ids = pairs['valid'].cuda()
    with torch.no_grad():
        sample_x = embedding(sample_ids).reshape(-1, 1024).float()
    evidence = {'kind':'engineering_gate_not_ten_day_formal', 'steps_per_arm':args.steps,
                'scanned':scanned, 'split_hashes':split_hashes, 'arms':{},
                'source_sha256': {p.name:sha256_file(p) for p in [Path(__file__), Path(__file__).parent/'s3_key_joint_core.py', Path(__file__).parent/'s3_key_joint_train_loop.py']},
                'limitations':['512 training pairs only', 'validation overlaps prior smoke', 'test not evaluated', 'no independent review', 'no matched-capacity control']}
    for arm in ARMS:
        torch.manual_seed(20261115)
        model = JointEchoModel(arm, 512, 4, 20261115).cuda()
        optimizer = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad), lr=.001)
        metadata = {'arm':arm, 'steps':args.steps, 'split_hashes':split_hashes, 'source_sha256':evidence['source_sha256']}
        records = []
        def progress(step, elapsed, mse, ce, health):
            record = {'step':step, 'elapsed':elapsed, 'mse':mse, 'echo_ce':ce, 'health':health}
            records.append(record)
            print(json.dumps({'arm':arm, **record}), flush=True)
        checkpoint = out / (arm + '.pt')
        train_arm(model, optimizer, embedding, pairs['train'], 0, args.steps, 8, 20261116,
                  checkpoint, metadata, read_health, checkpoint_seconds=60, progress=progress)
        model.eval()
        with torch.no_grad():
            recovered = model(sample_x)
            logits = F.normalize(recovered.reshape(-1, 512), dim=-1) @ table.T
            targets = sample_ids.reshape(-1)
            top1 = float((logits.argmax(-1) == targets).float().mean())
            rmse = float((recovered - sample_x).square().mean().sqrt())
            _, weights = model.transform(sample_x)
        attention = None
        if weights is not None:
            attention = {
                'weight_mean': [round(v, 6) for v in weights.mean(0).tolist()],
                'std_within_sample': float(weights.std(dim=-1).mean()),
                'std_across_inputs': float(weights.std(dim=0).mean()),
                'entropy': float(-(weights * weights.clamp_min(1e-30).log()).sum(-1).mean()),
            }
        restored = JointEchoModel(arm, 512, 4, 20261115).cuda()
        restored_optimizer = torch.optim.AdamW((v for v in restored.parameters() if v.requires_grad), lr=.001)
        step, cursor, _ = restore_checkpoint(checkpoint, restored, restored_optimizer, metadata)
        restored.eval()
        with torch.no_grad():
            reload_error = float((restored(sample_x) - recovered).abs().max())
        if step != args.steps or cursor != args.steps or reload_error != 0:
            raise RuntimeError('checkpoint verification failed')
        evidence['arms'][arm] = {'steps':step, 'valid_top1':top1, 'valid_rmse':rmse,
                                 'reload_max_abs':reload_error, 'progress':records,
                                 'attention': attention,
                                 'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        (out / 'partial.json').write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding='utf-8')
        del model, optimizer, restored, restored_optimizer
        torch.cuda.empty_cache()
    evidence['status'] = 'completed_engineering_gate'
    evidence['finished_unix'] = time.time()
    (out / 'summary.json').write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
