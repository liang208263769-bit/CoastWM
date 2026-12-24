"""Checkpoint I/O, SHA-256 fingerprinting, and safetensors export utilities."""

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .common import require, sha256

FORMAT = 'tensor_weights_json_v1'


def fingerprint_module(module) -> str:
    """Compute a deterministic SHA-256 digest of a module's state_dict."""
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        h.update(name.encode('utf-8'))
        h.update(str(arr.dtype).encode('utf-8'))
        h.update(str(arr.shape).encode('utf-8'))
        h.update(arr.tobytes())
    return h.hexdigest()


def _plain_metadata(value):
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _plain_metadata(k)
            _plain_metadata(v)
        return
    if isinstance(value, (list, tuple)):
        for v in value:
            _plain_metadata(v)
        return
    raise RuntimeError('Unsupported state_dict metadata type: ' + type(value).__name__)


def _split(value, tensors, torch_mod):
    if torch_mod.is_tensor(value):
        key = 't' + str(len(tensors))
        tensors[key] = value
        return dict(kind='tensor', key=key)
    if isinstance(value, Mapping):
        return dict(
            kind='dict',
            items=[[_split(k, tensors, torch_mod), _split(v, tensors, torch_mod)] for k, v in value.items()],
        )
    if isinstance(value, (list, tuple)):
        return dict(
            kind='tuple' if isinstance(value, tuple) else 'list',
            items=[_split(v, tensors, torch_mod) for v in value],
        )
    require(value is None or isinstance(value, (str, bool, int, float)), 'Unsupported scalar type: ' + type(value).__name__)
    require(not isinstance(value, float) or math.isfinite(value), 'Non-finite scalar in metadata')
    return dict(kind='scalar', value=value)


def _join(node, tensors):
    kind = node['kind']
    if kind == 'tensor':
        return tensors[node['key']]
    if kind == 'scalar':
        return node['value']
    if kind == 'dict':
        return {_join(k, tensors): _join(v, tensors) for k, v in node['items']}
    if kind in ('list', 'tuple'):
        values = [_join(v, tensors) for v in node['items']]
        return tuple(values) if kind == 'tuple' else values
    raise RuntimeError('Unknown optimizer node kind: ' + kind)


def save_tensor_checkpoint(torch_mod, path, state_dict, metadata, optimizer=None):
    """Save a tensor-only PyTorch checkpoint paired with a JSON SHA-256 sidecar."""
    path = Path(path)
    require(
        isinstance(state_dict, Mapping) and all(isinstance(k, str) and torch_mod.is_tensor(v) for k, v in state_dict.items()),
        'state_dict must map strings to tensors',
    )
    _plain_metadata(getattr(state_dict, '_metadata', {}))
    payload = dict(format_version=1, state_dict=state_dict)
    side = dict(format=FORMAT, checkpoint_file=path.name, metadata=metadata)
    if optimizer is not None:
        tensors = {}
        side['optimizer_structure'] = _split(optimizer.state_dict(), tensors, torch_mod)
        payload['optimizer_tensors'] = tensors
    json.dumps(side, ensure_ascii=False, allow_nan=False)
    temporary = path.with_name(path.name + '.tensor_tmp')
    torch_mod.save(payload, temporary, pickle_protocol=2)
    os.replace(temporary, path)
    side['checkpoint_sha256'] = sha256(path)
    metadata_path = path.with_name(path.name + '.json')
    temporary_json = metadata_path.with_name(metadata_path.name + '.tmp')
    temporary_json.write_text(json.dumps(side, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary_json, metadata_path)
    return metadata_path


def load_coastwm_state_dict(path, map_location='cpu', verify_sidecar: bool = True) -> dict:
    """Load a CoastWM checkpoint from either .safetensors or .pt format."""
    import torch

    ckpt_path = Path(path)
    require(ckpt_path.is_file(), f'Checkpoint file not found: {ckpt_path}')

    if ckpt_path.suffix == '.safetensors':
        try:
            from safetensors import safe_open
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError('Reading .safetensors requires the safetensors package: pip install safetensors') from exc
        state_dict = load_file(str(ckpt_path), device=str(map_location))
        with safe_open(str(ckpt_path), framework='pt', device='cpu') as f:
            metadata = dict(f.metadata() or {})
        return {'state_dict': state_dict, 'metadata': metadata}

    sidecar = ckpt_path.with_name(ckpt_path.name + '.json')
    metadata = {}
    if verify_sidecar and sidecar.is_file():
        side = json.loads(sidecar.read_text(encoding='utf-8'))
        require(
            side.get('format') == FORMAT and side.get('checkpoint_sha256') == sha256(ckpt_path),
            f'Checkpoint SHA-256 mismatch against sidecar metadata: {ckpt_path}',
        )
        metadata = dict(side.get('metadata', {}))

    try:
        payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    except TypeError:
        payload = torch.load(str(ckpt_path), map_location=map_location)

    if isinstance(payload, Mapping) and 'state_dict' in payload:
        state_dict = payload['state_dict']
    elif isinstance(payload, Mapping):
        state_dict = dict(payload)
    else:
        raise RuntimeError(f'Unrecognized checkpoint format: {ckpt_path}')

    return {'state_dict': state_dict, 'metadata': metadata}


def load_weights_into_model(model, checkpoint_path, device='cuda', verify_sidecar: bool = True):
    """Load .safetensors or .pt weights into CoastWMModel, handling stripped localization_head keys."""
    loaded = load_coastwm_state_dict(checkpoint_path, map_location=device, verify_sidecar=verify_sidecar)
    sd = loaded['state_dict']

    has_head_keys = any(k.startswith('localization_head.') for k in sd)
    if has_head_keys:
        model.load_state_dict(sd, strict=True)
    else:
        result = model.load_state_dict(sd, strict=False)
        non_head_missing = [k for k in result.missing_keys if not k.startswith('localization_head.')]
        require(
            not non_head_missing and not result.unexpected_keys,
            f'Weight key mismatch: missing={non_head_missing}, unexpected={result.unexpected_keys}',
        )
    return loaded['metadata']


def export_pt_to_safetensors(
    pt_path,
    out_safetensors_path,
    strip_frozen_head: bool = True,
    dtype: str = 'fp32',
    extra_metadata: dict = None,
) -> dict:
    """Export a .pt checkpoint to .safetensors, optionally stripping frozen localization_head weights."""
    import torch
    from safetensors.torch import save_file

    loaded = load_coastwm_state_dict(pt_path, map_location='cpu', verify_sidecar=True)
    raw_sd = loaded['state_dict']

    dtype_map = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}
    require(dtype in dtype_map, f'Unsupported export dtype: {dtype}')
    target_dtype = dtype_map[dtype]

    export_sd = {}
    for k, v in raw_sd.items():
        if strip_frozen_head and k.startswith('localization_head.'):
            continue
        t = v.detach().cpu().contiguous()
        if t.is_floating_point():
            t = t.to(target_dtype)
        export_sd[k] = t

    meta = {
        'model': 'CoastWM',
        'architecture': 'CoastWMModel',
        'variant': 'chain',
        'source_pt_sha256': sha256(pt_path),
        'strip_frozen_head': str(bool(strip_frozen_head)).lower(),
        'export_dtype': dtype,
    }
    if extra_metadata:
        for mk, mv in extra_metadata.items():
            meta[str(mk)] = str(mv)

    out_path = Path(out_safetensors_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(export_sd, str(out_path), metadata=meta)

    buf_suffixes = ('feature_std', 'state_scale', 'head_hann', 'cond_mean', 'cond_std')
    num_params = sum(int(t.numel()) for k, t in export_sd.items() if not k.endswith(buf_suffixes))
    return {
        'output_path': str(out_path),
        'output_sha256': sha256(out_path),
        'source_pt_sha256': meta['source_pt_sha256'],
        'num_tensors': len(export_sd),
        'num_wm_params': num_params,
        'size_mb': round(out_path.stat().st_size / (1024 * 1024), 3),
    }
