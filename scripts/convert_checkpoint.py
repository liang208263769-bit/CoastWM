#!/usr/bin/env python3
"""Convert a CoastWM .pt checkpoint into safetensors format and refresh SHA256SUMS.txt."""

import argparse
import json
from pathlib import Path

from coastwm.checkpoint import export_pt_to_safetensors
from coastwm.common import sha256

UPSTREAM_LIGHTFCX_SHA256 = '27799f26b166568bc412d285b2c718a0ca72323846b3f5b22d5b98602991c9eb'


def main():
    p = argparse.ArgumentParser(description='Convert CoastWM .pt checkpoint to .safetensors')
    p.add_argument('--input', type=str, required=True, help='Input CoastWM .pt checkpoint path')
    p.add_argument('--output', type=str, required=True, help='Output .safetensors file path')
    p.add_argument('--dtype', type=str, default='fp32', choices=['fp32', 'bf16', 'fp16'], help='Export precision')
    p.add_argument('--keep-frozen-head', action='store_true', help='Keep frozen localization_head.* keys')
    p.add_argument('--expected-sha256', type=str, default=None, help='Optional expected SHA-256 of input .pt')
    p.add_argument('--update-checksums', action='store_true', help='Refresh SHA256SUMS.txt in output directory')
    args = p.parse_args()

    in_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()

    if args.expected_sha256:
        actual = sha256(in_path)
        if actual != args.expected_sha256:
            raise RuntimeError(f'Input SHA-256 mismatch: expected {args.expected_sha256}, got {actual}')

    info = export_pt_to_safetensors(
        pt_path=in_path,
        out_safetensors_path=out_path,
        strip_frozen_head=(not args.keep_frozen_head),
        dtype=args.dtype,
        extra_metadata={'repo': 'liang208263769-bit/CoastWM'},
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if args.update_checksums:
        out_dir = out_path.parent
        lines = ['# CoastWM Model Weights Checksums (SHA-256)']
        for f in sorted(out_dir.iterdir()):
            if f.is_file() and f.name != 'SHA256SUMS.txt':
                lines.append(f'{sha256(f)}  {f.name}')
        lines.append('')
        lines.append('# Upstream External Prerequisite (not bundled; download from LiYunfengLYF/LightFC-X):')
        lines.append(f'# {UPSTREAM_LIGHTFCX_SHA256}  RGBTer_lightfc_ep0045.pth.tar')
        (out_dir / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        print(f'Updated {out_dir / "SHA256SUMS.txt"}')


if __name__ == '__main__':
    main()
