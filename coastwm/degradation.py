"""Flag-free RGB-T outage simulation and VTUAV sparse evaluation utilities."""

import json
from pathlib import Path
import numpy as np


def atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def save_boxes_txt(txt_path: Path, boxes: list):
    """Save per-frame tracking boxes in x,y,w,h comma-separated format."""
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'{b[0]:.3f},{b[1]:.3f},{b[2]:.3f},{b[3]:.3f}' for b in boxes]
    txt_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def is_periodic_nuc_frame(frame_idx: int, period: int = 60, duration: int = 8, start_offset: int = 30) -> bool:
    """Return True if frame_idx falls inside a periodic thermal NUC shutter window."""
    if frame_idx < start_offset:
        return False
    phase = (frame_idx - start_offset) % max(int(period), 1)
    return phase < int(duration)


def apply_outage_degradation(raw_img: np.ndarray, mode: str, is_active: bool, last_healthy_ir: np.ndarray = None) -> np.ndarray:
    """Apply pixel-only degradation without exposing external outage flags."""
    if (not is_active) or (mode is None) or (mode == 'clean'):
        return raw_img
    if mode in ('both', 'nuc_blank'):
        return np.zeros_like(raw_img)
    if mode == 'rgb_only':
        out = raw_img.copy()
        out[:, :, :3] = 0
        return out
    if mode == 'nuc_hold':
        out = np.zeros_like(raw_img)
        if last_healthy_ir is not None:
            out[:, :, 3:6] = last_healthy_ir
        else:
            out[:, :, 3:6] = raw_img[:, :, 3:6]
        return out
    raise ValueError(f'Unknown degradation mode: {mode}')


def compute_error_quantiles(errors: np.ndarray) -> dict:
    """Compute mean and P50/P75/P90/P95 center location error quantiles (px)."""
    arr = np.asarray(errors, dtype=np.float64)
    if arr.size == 0:
        return dict(mean_err_px=999.0, p50_px=999.0, p75_px=999.0, p90_px=999.0, p95_px=999.0)
    return dict(
        mean_err_px=round(float(np.mean(arr)), 2),
        p50_px=round(float(np.percentile(arr, 50)), 2),
        p75_px=round(float(np.percentile(arr, 75)), 2),
        p90_px=round(float(np.percentile(arr, 90)), 2),
        p95_px=round(float(np.percentile(arr, 95)), 2),
    )


def box_iou_and_dist(p: np.ndarray, g: np.ndarray):
    ix1 = np.maximum(g[:, 0], p[:, 0])
    iy1 = np.maximum(g[:, 1], p[:, 1])
    ix2 = np.minimum(g[:, 0] + g[:, 2], p[:, 0] + p[:, 2])
    iy2 = np.minimum(g[:, 1] + g[:, 3], p[:, 1] + p[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = g[:, 2] * g[:, 3] + p[:, 2] * p[:, 3] - inter + 1e-9
    iou = inter / union
    gcx, gcy = g[:, 0] + 0.5 * g[:, 2], g[:, 1] + 0.5 * g[:, 3]
    pcx, pcy = p[:, 0] + 0.5 * p[:, 2], p[:, 1] + 0.5 * p[:, 3]
    dist = np.hypot(pcx - gcx, pcy - gcy)
    return iou, dist


def eval_vtuav_sequence(pred_boxes, gt_v, gt_i, sparse_stride=10, mpr_thresh_px=20.0, deg_range=None):
    """Evaluate VTUAV sequence under sparse annotation protocol (stride=10, no interpolation)."""
    p_all = np.asarray(pred_boxes, dtype=np.float64)
    gv = np.asarray(gt_v, dtype=np.float64)
    gi = np.asarray(gt_i, dtype=np.float64)

    idxs = np.arange(len(gv)) * int(sparse_stride)
    mask_in = idxs < len(p_all)
    idxs = idxs[mask_in]
    gv = gv[mask_in]
    gi = gi[mask_in]
    p = p_all[idxs]

    valid_v = (gv[:, 2] > 0.0) & (gv[:, 3] > 0.0)
    valid_i = (gi[:, 2] > 0.0) & (gi[:, 3] > 0.0)
    valid_any = valid_v | valid_i
    if not np.any(valid_any):
        return dict(
            mpr=0.0,
            msr=0.0,
            mean_iou=0.0,
            occlusion_mean_iou=0.0,
            post_occlusion_mean_iou=0.0,
            post_occlusion_recovered=False,
            eval_frames=0,
            **compute_error_quantiles(np.array([])),
        )

    iou_v, dist_v = box_iou_and_dist(p, gv)
    iou_i, dist_i = box_iou_and_dist(p, gi)

    eff_iou_v = np.where(valid_v, iou_v, -1.0)
    eff_iou_i = np.where(valid_i, iou_i, -1.0)
    max_iou_all = np.maximum(eff_iou_v, eff_iou_i)

    eff_dist_v = np.where(valid_v, dist_v, 1e9)
    eff_dist_i = np.where(valid_i, dist_i, 1e9)
    min_dist_all = np.minimum(eff_dist_v, eff_dist_i)

    max_iou = max_iou_all[valid_any]
    min_dist = min_dist_all[valid_any]

    th_sr = np.linspace(0.0, 1.0, 21)
    mpr = float(np.mean(min_dist <= float(mpr_thresh_px))) * 100.0
    msr = float(np.mean([(max_iou > t).mean() for t in th_sr])) * 100.0

    occ_iou = 0.0
    post_iou = 0.0
    recovered = False
    if deg_range is not None:
        lo, hi = int(deg_range[0]), int(deg_range[1])
        m_occ = valid_any & (idxs >= lo) & (idxs <= hi)
        m_post = valid_any & (idxs > hi)
        if np.any(m_occ):
            occ_iou = float(np.mean(max_iou_all[m_occ]))
        if np.any(m_post):
            post_iou = float(np.mean(max_iou_all[m_post]))
            recovered = bool(np.any(max_iou_all[m_post] >= 0.50))

    return dict(
        mpr=round(mpr, 2),
        msr=round(msr, 2),
        mean_iou=round(float(np.mean(max_iou)), 4),
        occlusion_mean_iou=round(occ_iou, 4),
        post_occlusion_mean_iou=round(post_iou, 4),
        post_occlusion_recovered=bool(recovered),
        eval_frames=int(np.sum(valid_any)),
        raw_dists=min_dist.tolist(),
        **compute_error_quantiles(min_dist),
    )


def aggregate_vtuav_records(records: list) -> dict:
    """Aggregate per-sequence VTUAV metrics, recovery rate, and error quantiles."""
    if not records:
        return {}
    all_dists = []
    for r in records:
        all_dists.extend(r.get('raw_dists', []))
    q = compute_error_quantiles(np.asarray(all_dists, dtype=np.float64))
    n = len(records)
    rec_cnt = sum(1 for r in records if r.get('post_occlusion_recovered', False))
    return dict(
        num_sequences=n,
        mpr=round(float(np.mean([r['mpr'] for r in records])), 2),
        msr=round(float(np.mean([r['msr'] for r in records])), 2),
        mean_iou=round(float(np.mean([r['mean_iou'] for r in records])), 4),
        occlusion_mean_iou=round(float(np.mean([r['occlusion_mean_iou'] for r in records])), 4),
        post_occlusion_mean_iou=round(float(np.mean([r['post_occlusion_mean_iou'] for r in records])), 4),
        recovered_count=int(rec_cnt),
        recovery_rate_pct=round(rec_cnt / max(n, 1) * 100.0, 2),
        fps=round(float(np.mean([r['fps'] for r in records])), 1),
        wm_call_rate_pct=round(float(np.mean([r.get('wm_call_rate_pct', 0.0) for r in records])), 1),
        **q,
    )
