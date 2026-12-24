#!/usr/bin/env python3
"""Single-sequence RGB-T tracking inference entry point."""

import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from coastwm import VARIANT_SPECS, CoastWMTracker
from coastwm.degradation import save_boxes_txt
from coastwm.visualize import render_tracking_video

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _natural_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', path.name)]


def _list_images(folder: Path) -> list:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort(key=_natural_key)
    return files


def _parse_box_file(path: Path) -> list:
    boxes = []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        s = line.strip()
        if not s:
            continue
        vals = [float(x) for x in re.split(r'[\s,;]+', s) if x]
        if len(vals) >= 4:
            boxes.append(vals[:4])
    return boxes


class RGBTFolderSequence:
    """Generic paired RGB and thermal frame folder reader."""

    def __init__(self, rgb_dir: Path, ir_dir: Path, init_box: list, name: str = 'demo', gt_boxes: list = None):
        self.name = name
        self.rgb_files = _list_images(rgb_dir)
        self.ir_files = _list_images(ir_dir)
        if not self.rgb_files or not self.ir_files:
            raise RuntimeError(f'No image frames found under {rgb_dir} or {ir_dir}')
        self.n_frames = min(len(self.rgb_files), len(self.ir_files))
        self.rgb_files = self.rgb_files[: self.n_frames]
        self.ir_files = self.ir_files[: self.n_frames]

        first = cv2.imread(str(self.rgb_files[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f'Failed to decode initial frame: {self.rgb_files[0]}')
        self.hw = (int(first.shape[0]), int(first.shape[1]))
        self.initial_box = [float(v) for v in init_box]
        self.gt_boxes = gt_boxes

    def __len__(self):
        return self.n_frames

    def frame(self, t: int):
        rgb = cv2.imread(str(self.rgb_files[t]), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(self.ir_files[t]), cv2.IMREAD_COLOR)
        if rgb is None or ir is None:
            raise RuntimeError(f'Failed to decode frame {t}: {self.rgb_files[t]}')
        if ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        img6 = np.concatenate([cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)], axis=2)
        return self.rgb_files[t].stem, img6


def build_parser():
    p = argparse.ArgumentParser(description='CoastWM RGB-T tracking inference')
    p.add_argument('--seq-dir', type=str, default=None, help='Sequence directory containing visible/ and infrared/')
    p.add_argument('--rgb-dir', type=str, default=None, help='Path to visible (RGB) image directory')
    p.add_argument('--ir-dir', type=str, default=None, help='Path to thermal infrared (TIR) image directory')
    p.add_argument('--init-box', type=str, default=None, help='Initial target box "x,y,w,h" on frame 0')
    p.add_argument('--gt-file', type=str, default=None, help='Optional ground-truth .txt file (x,y,w,h per line)')
    p.add_argument('--checkpoint', type=str, default=None, help='Path to CoastWM world model weights (.safetensors or .pt)')
    p.add_argument('--base-ckpt', type=str, required=True, help='Path to frozen LightFC-X weights (RGBTer_lightfc_ep0045.pth.tar)')
    p.add_argument('--lightfcx-source', type=str, default=None, help='Optional override for LightFC-X source directory')
    p.add_argument('--model-config', type=str, default=None, help='Path to model_config.json')
    p.add_argument('--normalization', type=str, default=None, help='Path to normalization.json')
    p.add_argument('--gate-config', type=str, default=None, help='Path to gate_config.json')
    p.add_argument('--variant', type=str, default='coastwm', choices=sorted(VARIANT_SPECS.keys()), help='Tracker variant')
    p.add_argument('--degradation', type=str, default='none', choices=['none', 'both', 'rgb_only', 'nuc_blank', 'nuc_hold'])
    p.add_argument('--deg-start', type=int, default=40, help='Start frame index for continuous outage')
    p.add_argument('--deg-duration', type=int, default=20, help='Duration in frames for continuous outage')
    p.add_argument('--max-frames', type=int, default=0, help='Optional frame cap (0 = full sequence)')
    p.add_argument('--no-fp16', action='store_true', help='Disable FP16 autocast during rollout')
    p.add_argument('--device', type=str, default='cuda', help='Inference device (cuda or cpu)')
    p.add_argument('--out-dir', type=str, default='outputs/demo', help='Output directory')
    p.add_argument('--save-video', action='store_true', help='Render side-by-side RGB-T tracking video')
    p.add_argument('--save-raw', action='store_true', help='Export internal flow, pointmap, and readout logits (.npz)')
    return p


def main():
    args = build_parser().parse_args()

    if args.seq_dir:
        seq_root = Path(args.seq_dir)
        rgb_dir = Path(args.rgb_dir) if args.rgb_dir else (seq_root / 'visible')
        ir_dir = Path(args.ir_dir) if args.ir_dir else (seq_root / 'infrared')
        seq_name = seq_root.name
    else:
        if not args.rgb_dir or not args.ir_dir:
            raise ValueError('Provide --seq-dir, or both --rgb-dir and --ir-dir')
        rgb_dir, ir_dir = Path(args.rgb_dir), Path(args.ir_dir)
        seq_name = rgb_dir.parent.name

    gt_boxes = None
    init_box = None
    if args.gt_file:
        gt_boxes = _parse_box_file(Path(args.gt_file))
    elif args.seq_dir:
        for cand in ('visible.txt', 'groundtruth.txt', 'init.txt'):
            cp = Path(args.seq_dir) / cand
            if cp.is_file():
                parsed = _parse_box_file(cp)
                if parsed:
                    if cand != 'init.txt':
                        gt_boxes = parsed
                    if args.init_box is None:
                        init_box = parsed[0]
                    break

    if args.init_box is not None:
        init_box = [float(v) for v in re.split(r'[\s,;]+', args.init_box.strip()) if v]
        if len(init_box) != 4:
            raise ValueError('--init-box must contain 4 numbers: x,y,w,h')
    elif init_box is None:
        if gt_boxes:
            init_box = gt_boxes[0]
        else:
            raise ValueError('Initial box not found; specify --init-box "x,y,w,h"')

    seq = RGBTFolderSequence(rgb_dir, ir_dir, init_box=init_box, name=seq_name, gt_boxes=gt_boxes)
    tracker = CoastWMTracker(
        base_ckpt=args.base_ckpt,
        wm_ckpt=args.checkpoint,
        model_config=args.model_config,
        normalization=args.normalization,
        gate_config=args.gate_config,
        lightfcx_source=args.lightfcx_source,
        device=args.device,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    deg_mode = None if args.degradation == 'none' else args.degradation
    deg_range = (args.deg_start, args.deg_start + args.deg_duration - 1) if deg_mode in ('both', 'rgb_only') else None

    result = tracker.track_sequence(
        seq=seq,
        variant=args.variant,
        degradation_mode=deg_mode,
        deg_range=deg_range,
        max_frames=args.max_frames,
        use_fp16=(not args.no_fp16),
        dump_internals_dir=(out_dir / 'internals') if args.save_raw else None,
        return_candidates=args.save_video,
    )

    txt_path = out_dir / f'{seq_name}_{args.variant}.txt'
    save_boxes_txt(txt_path, result['committed_boxes_rgb_xywh'])

    summary = {
        'sequence': seq_name,
        'variant': args.variant,
        'degradation': args.degradation,
        'stats': result['stats'],
        'trajectory_txt': str(txt_path),
    }

    if args.save_video:
        vid_path = out_dir / f'{seq_name}_{args.variant}_vis.mp4'
        render_tracking_video(
            seq=seq,
            committed_boxes_rgb_xywh=result['committed_boxes_rgb_xywh'],
            branches=result['branches'],
            out_video_path=vid_path,
            candidates_per_frame=result.get('candidates_per_frame'),
            gt_boxes=gt_boxes,
        )
        summary['visualization_video'] = str(vid_path)

    (out_dir / f'{seq_name}_{args.variant}_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
