#!/usr/bin/env python3
"""Benchmark evaluation entry point for LasHeR and VTUAV RGB-T protocols."""

import argparse
import json
from pathlib import Path

from coastwm import VARIANT_SPECS, CoastWMTracker
from coastwm.datasets.lasher import (
    LasHeRSequence,
    aggregate_benchmark_summary,
    build_lasher_catalog,
    evaluate_lasher_sequence,
    resolve_deg_range,
)
from coastwm.datasets.vtuav import VTUAVSequence, discover_vtuav_sequences
from coastwm.degradation import aggregate_vtuav_records, atomic_write_json, eval_vtuav_sequence, save_boxes_txt

LASHER_PROTOCOLS = {
    'clean_full': dict(degradation_mode=None, start_frame=0, duration_frames=0, max_frames_per_seq=0),
    'occ20': dict(degradation_mode='both', start_frame=40, duration_frames=20, max_frames_per_seq=200),
    'rgb_drop20': dict(degradation_mode='rgb_only', start_frame=40, duration_frames=20, max_frames_per_seq=200),
    'nuc_blank': dict(degradation_mode='nuc_blank', nuc_period=60, nuc_duration=8, nuc_start=30, max_frames_per_seq=200),
    'nuc_hold': dict(degradation_mode='nuc_hold', nuc_period=60, nuc_duration=8, nuc_start=30, max_frames_per_seq=200),
}

VTUAV_PROTOCOLS = {
    'clean_150': dict(degradation_mode=None, start_frame=0, duration_frames=0, max_frames_per_seq=150),
    'occ10': dict(degradation_mode='both', start_frame=40, duration_frames=10, max_frames_per_seq=150),
    'occ20': dict(degradation_mode='both', start_frame=40, duration_frames=20, max_frames_per_seq=150),
    'rgb_drop20': dict(degradation_mode='rgb_only', start_frame=40, duration_frames=20, max_frames_per_seq=150),
    'nuc_blank': dict(degradation_mode='nuc_blank', nuc_period=60, nuc_duration=8, nuc_start=30, max_frames_per_seq=150),
    'nuc_hold': dict(degradation_mode='nuc_hold', nuc_period=60, nuc_duration=8, nuc_start=30, max_frames_per_seq=150),
}


def build_parser():
    all_protos = sorted(set(LASHER_PROTOCOLS) | set(VTUAV_PROTOCOLS))
    p = argparse.ArgumentParser(description='Evaluate CoastWM on LasHeR and VTUAV benchmarks')
    p.add_argument('--dataset', type=str, default='lasher', choices=['lasher', 'vtuav'], help='Benchmark dataset')
    p.add_argument('--dataset-root', type=str, required=True, help='Path to dataset root directory')
    p.add_argument('--seq-list', type=str, default=None, help='Optional sequence list .txt file')
    p.add_argument('--checkpoint', type=str, required=True, help='Path to CoastWM world model weights (.safetensors or .pt)')
    p.add_argument('--base-ckpt', type=str, required=True, help='Path to frozen LightFC-X weights (RGBTer_lightfc_ep0045.pth.tar)')
    p.add_argument('--lightfcx-source', type=str, default=None, help='Optional override for LightFC-X source directory')
    p.add_argument('--protocols', nargs='+', default=None, choices=all_protos, help='Evaluation protocols')
    p.add_argument('--variants', nargs='+', default=['coastwm'], choices=sorted(VARIANT_SPECS.keys()))
    p.add_argument('--sparse-stride', type=int, default=10, help='Annotation stride for VTUAV (default: 10)')
    p.add_argument('--max-seqs', type=int, default=0, help='Optional cap on number of sequences (0 = all)')
    p.add_argument('--no-fp16', action='store_true', help='Disable FP16 autocast')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--out-dir', type=str, default='outputs/eval_benchmark')
    return p


def _eval_lasher(args, tracker: CoastWMTracker, out_root: Path):
    protocols = args.protocols or ['occ20', 'nuc_blank', 'clean_full']
    cfg = {
        'dataset_search_roots': [args.dataset_root],
        'sequence_list_candidates': [args.seq_list] if args.seq_list else [],
    }
    _, catalog = build_lasher_catalog(cfg, root_override=args.dataset_root)
    if args.max_seqs > 0:
        catalog = catalog[: args.max_seqs]
    print(f'[Eval:LasHeR] Loaded {len(catalog)} sequences from {args.dataset_root}', flush=True)

    overall = {}
    for variant in args.variants:
        overall[variant] = {}
        for proto_name in protocols:
            if proto_name not in LASHER_PROTOCOLS:
                raise ValueError(f'Unsupported LasHeR protocol: {proto_name}')
            pcfg = LASHER_PROTOCOLS[proto_name]
            traj_dir = out_root / 'trajectories' / proto_name / variant
            per_seq = {}

            for idx, (seq_name, seq_dir) in enumerate(catalog, 1):
                seq = LasHeRSequence(seq_name, seq_dir)
                max_f = int(pcfg.get('max_frames_per_seq', 0))
                n_eval = min(len(seq), max_f) if max_f > 0 else len(seq)
                deg_mode = pcfg.get('degradation_mode')
                deg_range = resolve_deg_range(pcfg, n_eval) if deg_mode in ('both', 'rgb_only') else None

                res = tracker.track_sequence(
                    seq=seq,
                    variant=variant,
                    degradation_mode=deg_mode,
                    deg_range=deg_range,
                    max_frames=max_f,
                    nuc_period=pcfg.get('nuc_period', 60),
                    nuc_duration=pcfg.get('nuc_duration', 8),
                    nuc_start=pcfg.get('nuc_start', 30),
                    use_fp16=(not args.no_fp16),
                )
                boxes = res['committed_boxes_rgb_xywh']
                save_boxes_txt(traj_dir / f'{seq.name}.txt', boxes)

                ev = evaluate_lasher_sequence(
                    boxes,
                    seq.gt_boxes[: len(boxes)],
                    deg_range=deg_range,
                    branches=res['branches'],
                )
                per_seq[seq.name] = dict(evaluation=ev, stats=res['stats'])

                if idx % 25 == 0 or idx == len(catalog):
                    print(
                        f'  [LasHeR | {variant} | {proto_name}] {idx}/{len(catalog)} '
                        f'{seq.name}: PR={ev["pr"]:.2f} SR={ev["sr_auc"]:.2f} '
                        f'FPS={res["stats"]["fps"]:.1f} WM%={res["stats"]["wm_call_rate_pct"]:.1f}%',
                        flush=True,
                    )

            agg = aggregate_benchmark_summary(per_seq, is_degraded=(deg_mode in ('both', 'rgb_only')))
            overall[variant][proto_name] = agg
            atomic_write_json(
                out_root / f'summary_lasher_{variant}_{proto_name}.json',
                dict(dataset='lasher', variant=variant, protocol=proto_name, aggregate=agg, per_sequence=per_seq),
            )
    return overall


def _eval_vtuav(args, tracker: CoastWMTracker, out_root: Path):
    protocols = args.protocols or ['clean_150', 'occ10', 'occ20', 'rgb_drop20', 'nuc_blank', 'nuc_hold']
    seq_dirs = discover_vtuav_sequences(args.dataset_root, seq_list_file=args.seq_list)
    if args.max_seqs > 0:
        seq_dirs = seq_dirs[: args.max_seqs]
    print(f'[Eval:VTUAV] Loaded {len(seq_dirs)} sequences from {args.dataset_root}', flush=True)

    overall = {}
    for variant in args.variants:
        overall[variant] = {}
        for proto_name in protocols:
            if proto_name not in VTUAV_PROTOCOLS:
                raise ValueError(f'Unsupported VTUAV protocol: {proto_name}')
            pcfg = VTUAV_PROTOCOLS[proto_name]
            traj_dir = out_root / 'trajectories' / proto_name / variant
            per_seq_records = []

            for idx, sd in enumerate(seq_dirs, 1):
                seq = VTUAVSequence(sd)
                max_f = int(pcfg.get('max_frames_per_seq', 150))
                deg_mode = pcfg.get('degradation_mode')
                deg_range = (
                    (pcfg['start_frame'], pcfg['start_frame'] + pcfg['duration_frames'] - 1)
                    if deg_mode in ('both', 'rgb_only')
                    else None
                )

                res = tracker.track_sequence(
                    seq=seq,
                    variant=variant,
                    degradation_mode=deg_mode,
                    deg_range=deg_range,
                    max_frames=max_f,
                    nuc_period=pcfg.get('nuc_period', 60),
                    nuc_duration=pcfg.get('nuc_duration', 8),
                    nuc_start=pcfg.get('nuc_start', 30),
                    use_fp16=(not args.no_fp16),
                )
                boxes = res['committed_boxes_rgb_xywh']
                save_boxes_txt(traj_dir / f'{seq.name}.txt', boxes)

                rec = eval_vtuav_sequence(
                    boxes,
                    seq.gt_v,
                    seq.gt_i,
                    sparse_stride=args.sparse_stride,
                    deg_range=deg_range,
                )
                rec['sequence'] = seq.name
                rec['fps'] = res['stats']['fps']
                rec['wm_call_rate_pct'] = res['stats']['wm_call_rate_pct']
                per_seq_records.append(rec)

                if idx % 10 == 0 or idx == len(seq_dirs):
                    print(
                        f'  [VTUAV | {variant} | {proto_name}] {idx}/{len(seq_dirs)} '
                        f'{seq.name}: MPR={rec["mpr"]:.2f} MSR={rec["msr"]:.2f} FPS={rec["fps"]:.1f}',
                        flush=True,
                    )

            agg = aggregate_vtuav_records(per_seq_records)
            overall[variant][proto_name] = agg
            atomic_write_json(
                out_root / f'summary_vtuav_{variant}_{proto_name}.json',
                dict(dataset='vtuav', variant=variant, protocol=proto_name, aggregate=agg, per_sequence=per_seq_records),
            )
    return overall


def main():
    args = build_parser().parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tracker = CoastWMTracker(
        base_ckpt=args.base_ckpt,
        wm_ckpt=args.checkpoint,
        lightfcx_source=args.lightfcx_source,
        device=args.device,
    )

    overall = _eval_vtuav(args, tracker, out_root) if args.dataset == 'vtuav' else _eval_lasher(args, tracker, out_root)
    atomic_write_json(out_root / f'summary_{args.dataset}_all.json', overall)
    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
