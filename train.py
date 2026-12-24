#!/usr/bin/env python3
"""Four-stage curriculum training script for CoastWM (CoastWMModel)."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from coastwm.checkpoint import export_pt_to_safetensors, fingerprint_module, save_tensor_checkpoint
from coastwm.common import require
from coastwm.frontend import LightFCObservation
from coastwm.models.world_model import CoastWMModel
from coastwm.training.losses import stage_loss
from coastwm.training.math_utils import apply_short_history_mask_np


def _lr_scale(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total - warmup, 1))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))


def _load_npz_dataset(npz_path: Path) -> dict:
    require(npz_path.is_file(), f'Training cache not found: {npz_path}')
    raw = np.load(str(npz_path), allow_pickle=False)
    return {k: raw[k] for k in raw.files}


def _build_batch(pack: dict, idxs: np.ndarray, device: torch.device, cfg: dict, rng: np.random.Generator, is_train: bool):
    sub = {k: (v[idxs].copy() if isinstance(v, np.ndarray) and len(v) > 0 else v) for k, v in pack.items()}
    if is_train and 'curriculum' in cfg:
        cur = cfg['curriculum']
        sh_prob = float(cur.get('short_history_prob', 0.35))
        choices = list(cur.get('short_k_choices', [1, 2, 3, 4, 5, 6, 7]))
        probs = np.asarray(cur.get('short_k_probs', [1.0 / len(choices)] * len(choices)), dtype=np.float64)
        probs = probs / probs.sum()
        for i in range(len(idxs)):
            if rng.random() < sh_prob:
                k_keep = int(rng.choice(choices, p=probs))
                c_i, fv_i, tv_i, fu_i, to_i, cs_i = apply_short_history_mask_np(
                    sub['conditions'][i],
                    sub['feature_valid'][i],
                    sub['token_valid'][i],
                    sub['fusion'][i],
                    sub['time_offsets'][i],
                    sub['crop_scale'][i],
                    k_keep=k_keep,
                )
                sub['conditions'][i] = c_i
                sub['feature_valid'][i] = fv_i
                sub['token_valid'][i] = tv_i
                sub['fusion'][i] = fu_i
                sub['time_offsets'][i] = to_i
                sub['crop_scale'][i] = cs_i

    inp_keys = (
        'feature_valid', 'token_positions', 'reference_positions', 'conditions',
        'origin', 'time_offsets', 'crop_scale', 'fusion', 'token_valid',
    )
    geom_keys = ('current_raw', 'delta_valid')
    inputs = {k: torch.as_tensor(sub[k], device=device) for k in inp_keys}
    geometry = {k: torch.as_tensor(sub[k], device=device) for k in geom_keys if k in sub}
    labels = {
        k: torch.as_tensor(sub[k], device=device)
        for k in sub
        if k not in inp_keys and k not in geom_keys and isinstance(sub[k], np.ndarray)
    }
    return inputs, geometry, labels


def build_parser():
    p = argparse.ArgumentParser(description='Train CoastWM CoastWMModel with 4-stage curriculum')
    p.add_argument('--train-npz', type=str, required=True, help='Path to prepared training windows .npz')
    p.add_argument('--val-npz', type=str, default=None, help='Optional validation windows .npz')
    p.add_argument('--base-ckpt', type=str, required=True, help='Path to frozen LightFC-X weights (RGBTer_lightfc_ep0045.pth.tar)')
    p.add_argument('--model-config', type=str, default='configs/model_config.json')
    p.add_argument('--normalization', type=str, default='configs/normalization.json')
    p.add_argument('--variant', type=str, default='chain', choices=['chain', 'direct_aux', 'direct'])
    p.add_argument('--out-dir', type=str, default='outputs/train_coastwm')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='cuda')
    return p


def main():
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(Path(args.model_config).read_text(encoding='utf-8'))
    norm = json.loads(Path(args.normalization).read_text(encoding='utf-8'))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu')

    frontend = LightFCObservation(weights=args.base_ckpt, device=str(device))
    head_ref = frontend.network.head
    hann_ref = frontend.output_window.detach().clone().contiguous()

    model = CoastWMModel(cfg, norm, args.variant, head_ref, hann_ref).to(device)
    train_pack = _load_npz_dataset(Path(args.train_npz))
    n_train = len(train_pack['origin'])
    bs = int(cfg['training']['batch_size'])

    global_step = 0
    t0 = time.perf_counter()
    for stg in cfg['training']['stages']:
        sname = stg['name']
        steps = int(stg['steps'])
        lr = float(stg['lr'])
        grad_scale = float(stg['state_grad_scale'])
        with_spatial = bool(stg['with_spatial'])

        if sname == 'geom':
            param_groups = [{'params': model.geom_parameters(), 'lr': lr}]
        elif sname == 'future':
            param_groups = [
                {'params': model.geom_parameters(), 'lr': lr * float(stg.get('geom_lr_scale', 0.25))},
                {'params': model.future_parameters(), 'lr': lr},
            ]
        elif sname == 'readout':
            param_groups = [{'params': model.readout_parameters(), 'lr': lr}]
        else:
            param_groups = [
                {'params': model.world_parameters(), 'lr': lr * float(stg.get('world_lr_scale', 0.25))},
                {'params': model.readout_parameters(), 'lr': lr},
            ]

        opt = torch.optim.AdamW(param_groups, weight_decay=float(cfg['weight_decay']))
        base_lrs = [g['lr'] for g in opt.param_groups]
        model.train()

        for local_step in range(steps):
            scale = _lr_scale(
                local_step, steps, int(cfg['training']['warmup_steps']), float(cfg['training']['min_lr_ratio'])
            )
            for g, blr in zip(opt.param_groups, base_lrs):
                g['lr'] = blr * scale

            idxs = rng.integers(0, n_train, size=min(bs, n_train))
            inputs, geometry, labels = _build_batch(train_pack, idxs, device, cfg, rng, is_train=True)
            out = model(
                inputs,
                geometry=geometry if with_spatial else None,
                state_grad_scale=grad_scale,
                with_spatial=with_spatial,
            )
            total_loss, _ = stage_loss(sname, out, inputs, labels, args.variant, norm, cfg)

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g['params']],
                float(cfg['gradient_clip']),
            )
            opt.step()
            global_step += 1

            if (local_step + 1) % int(cfg['training']['log_every']) == 0 or (local_step + 1) == steps:
                elapsed = time.perf_counter() - t0
                print(
                    f'[stage={sname}] step={local_step + 1}/{steps} (global={global_step}) '
                    f'loss={float(total_loss):.4f} elapsed={elapsed:.1f}s',
                    flush=True,
                )

    model.eval()
    pt_path = out_dir / 'best_dev_inference.pt'
    meta = {
        'variant': args.variant,
        'seed': args.seed,
        'global_step': global_step,
        'model_fingerprint': fingerprint_module(model),
    }
    save_tensor_checkpoint(torch, pt_path, model.state_dict(), metadata=meta)

    try:
        st_info = export_pt_to_safetensors(pt_path, out_dir / 'CoastWM.safetensors', strip_frozen_head=True, dtype='fp32')
        print('[train] Exported safetensors:', json.dumps(st_info, ensure_ascii=False))
    except ImportError:
        print('[train] safetensors not installed; run scripts/convert_checkpoint.py later to export .safetensors')


if __name__ == '__main__':
    main()
