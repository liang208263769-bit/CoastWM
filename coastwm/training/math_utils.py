"""Training window preprocessing, geometry helpers, and short-history curriculum masking."""
import math
import numpy as np

H = 10


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def parse_box_line(text):
    parts = [s.strip() for s in text.strip().replace(',', ' ').split() if s.strip()]
    require(len(parts) == 4, f'Invalid box format: {text!r}')
    vals = [float(v) for v in parts]
    require(all(math.isfinite(v) for v in vals), f'Non-finite box values: {text!r}')
    return vals


def read_box_file(path):
    lines = [ln for ln in open(path, 'r', encoding='utf-8').read().splitlines() if ln.strip()]
    return [parse_box_line(ln) for ln in lines]


def legal_gt(box, image_hw):
    if box is None or len(box) != 4:
        return False
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return False
    ih, iw = map(float, image_hw)
    return w > 0.0 and h > 0.0 and 0.0 <= x <= iw - w and 0.0 <= y <= ih - h


def box_iou(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    inter = np.maximum(0.0, np.minimum(a[:2] + a[2:], b[:2] + b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = a[2:].prod() + b[2:].prod() - inter
    return float(inter / max(union, 1e-12))


def box_to_state(box, image_hw):
    x, y, w, h = map(float, box)
    ih, iw = map(float, image_hw)
    require(w > 0 and h > 0 and ih > 0 and iw > 0 and all(math.isfinite(v) for v in (x, y, w, h)), 'Invalid pixel box')
    return np.array([(x + w / 2.0) / iw, (y + h / 2.0) / ih, math.log(w / iw), math.log(h / ih)], dtype=np.float32)


def mask16(padding, all_valid=True):
    a = np.asarray(padding, dtype=bool)
    require(a.shape[-2:] == (256, 256), 'padding_mask must have shape (256, 256)')
    blocks = a.reshape(*a.shape[:-2], 16, 16, 16, 16)
    return ~blocks.any(axis=(-3, -1)) if all_valid else ~blocks.all(axis=(-3, -1))


def token_positions(origins, sides, image_hw):
    """Compute normalized 16x16 half-pixel token center coordinates."""
    u = (np.arange(16, dtype=np.float32) + 0.5) / 16.0
    yy, xx = np.meshgrid(u, u, indexing='ij')
    xy = np.stack([xx, yy], -1)
    orig = np.asarray(origins, dtype=np.float32)
    sd = np.asarray(sides, dtype=np.float32)
    scale = np.asarray(image_hw, dtype=np.float32)[..., ::-1]
    while scale.ndim < orig.ndim:
        scale = scale[..., None, :]
    return ((orig[..., None, None, :] + sd[..., None, None, None] * xy - 0.5)
            / scale[..., None, None, :]).astype(np.float32)


def make_reference_window(anchor_xywh, image_hw, factor=4.0, output_size=256):
    """Construct fixed reference crop metadata matching CropSpec.make."""
    x, y, w, h = map(float, anchor_xywh)
    ih, iw = int(image_hw[0]), int(image_hw[1])
    side = math.ceil(math.sqrt(w * h) * float(factor))
    require(side >= 1, 'Invalid crop side length')
    cx, cy = x + 0.5 * w, y + 0.5 * h
    ox, oy = round(cx - 0.5 * side), round(cy - 0.5 * side)
    pads = [max(0, -ox), max(ox + side - iw + 1, 0), max(0, -oy), max(oy + side - ih + 1, 0)]
    resize_factor = float(output_size) / float(side)
    legacy_ox = cx - 0.5 * side
    legacy_oy = cy - 0.5 * side
    return dict(
        anchor_xywh=[x, y, w, h],
        image_hw=[ih, iw],
        factor=float(factor),
        output_size=int(output_size),
        side=int(side),
        origin_xy=[int(ox), int(oy)],
        padding_lrtb=[int(v) for v in pads],
        resize_factor=resize_factor,
        legacy_origin_xy=[legacy_ox, legacy_oy],
        legacy_minus_raster_xy=[legacy_ox - ox, legacy_oy - oy],
        box_readout='upstream_continuous',
        box_coordinates='RGB full-image xywh edges',
        pixel_sampling='(u+0.5)/resize_factor-0.5+raster_origin',
        ir_mapping='same numerical crop, baseline compatibility; registration not verified',
    )


def crop_fixed_reference(image, reference, output_size):
    """Crop an RGB frame using fixed reference crop metadata, returning (rgb_uint8, padding_bool)."""
    import cv2
    require(list(image.shape[:2]) == list(reference['image_hw']), 'Image resolution mismatch')
    x, y, w, h = reference['anchor_xywh']
    side = math.ceil(math.sqrt(w * h) * reference['factor'])
    ox, oy = round(x + w / 2.0 - side / 2.0), round(y + h / 2.0 - side / 2.0)
    ih, iw = image.shape[:2]
    pads = [max(0, -ox), max(ox + side - iw + 1, 0), max(0, -oy), max(oy + side - ih + 1, 0)]
    require(side == reference['side'] and [ox, oy] == reference['origin_xy'] and pads == reference['padding_lrtb'],
            'Reference crop metadata mismatch')
    left, right, top, bottom = pads
    require(left + right < side and top + bottom < side, 'Crop has no valid image support')
    raw = image[oy + top:oy + side - bottom, ox + left:ox + side - right]
    padded = cv2.copyMakeBorder(raw, top, bottom, left, right, cv2.BORDER_CONSTANT)
    require(padded.shape[:2] == (side, side), 'Unexpected crop shape')
    mask = np.ones((side, side), dtype=np.float64)
    mask[top:side - bottom, left:side - right] = 0.0
    pixels = cv2.resize(padded, (output_size, output_size))
    padding = cv2.resize(mask, (output_size, output_size)).astype(np.bool_)
    return pixels, padding


def flow_valid_masks(valid512):
    """Support masks for 512->256 bilinear downsampling excluding padded borders."""
    import cv2
    return np.stack([cv2.resize(m.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) >= 0.999
                     for m in valid512])


def flow_quality_strict(forward, backward, first, second, first_valid, second_valid, reference_pixels=256):
    """Forward-backward optical flow consistency and endpoint validity mask."""
    import cv2
    h, w = forward.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    qx = (xx + forward[..., 0]).astype(np.float32)
    qy = (yy + forward[..., 1]).astype(np.float32)
    reverse = cv2.remap(backward, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    next_valid = cv2.remap(second_valid.astype(np.float32), qx, qy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    support = cv2.remap(second_valid.astype(np.float32), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    observed = cv2.remap(second.astype(np.float32), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    factor = np.array([reference_pixels / w, reference_pixels / h])
    fb = np.linalg.norm((forward + reverse) * factor, axis=-1)
    magnitude = np.linalg.norm(forward * factor, axis=-1)
    in_view = (qx >= 0) & (qx <= w - 1) & (qy >= 0) & (qy <= h - 1)
    usable = (in_view & (first_valid > 0) & (next_valid > 0) & (support >= 0.999)
              & np.isfinite(forward).all(-1) & (fb <= 1.0 + 0.05 * magnitude))
    residual = np.mean(np.abs(first.astype(float) - observed), axis=-1)
    return usable, fb, residual


def resize_intrinsics(intrinsics, old_hw, new_hw):
    matrix = np.asarray(intrinsics, np.float64).copy()
    sy, sx = new_hw[0] / old_hw[0], new_hw[1] / old_hw[1]
    matrix[..., 0, 0] *= sx
    matrix[..., 1, 1] *= sy
    matrix[..., 0, 2] = (matrix[..., 0, 2] + 0.5) * sx - 0.5
    matrix[..., 1, 2] = (matrix[..., 1, 2] + 0.5) * sy - 0.5
    return matrix


def pointmap_unproject(depth, intrinsics):
    depth = np.asarray(depth, float)
    matrix = np.asarray(intrinsics, float)
    yy, xx = np.meshgrid(np.arange(depth.shape[-2]), np.arange(depth.shape[-1]), indexing='ij')
    return np.stack([
        (xx - matrix[..., 0, 2, None, None]) * depth / matrix[..., 0, 0, None, None],
        (yy - matrix[..., 1, 2, None, None]) * depth / matrix[..., 1, 1, None, None],
        depth,
    ], axis=-1)


def select_clean_windows(committed_boxes, padding_masks, gt_boxes, image_hw,
                         max_per_seq=7, min_stride=12, min_start_iou=0.25,
                         min_future_valid=8, min_valid_tokens=16, allow_low_iou_fallback=False):
    """Sample evenly spaced valid training/dev windows within [7, T-11] of a sequence."""
    n_frames = len(committed_boxes)
    if n_frames < 18:
        return []
    eligible_clean = []
    eligible_any = []
    for t in range(7, n_frames - H):
        # Anchor reference crop at previous committed box
        ref = make_reference_window(committed_boxes[t - 1], image_hw, 4.0, 256)
        left, right, top, bottom = ref['padding_lrtb']
        if left + right >= ref['side'] or top + bottom >= ref['side']:
            continue
        if int(mask16(padding_masks[t]).sum()) < min_valid_tokens:
            continue
        fut_valid = sum(1 for h in range(1, H + 1) if legal_gt(gt_boxes[t + h], image_hw))
        if fut_valid < min_future_valid:
            continue
        init_iou = box_iou(committed_boxes[t], gt_boxes[t]) if legal_gt(gt_boxes[t], image_hw) else 0.0
        item = (t, init_iou, fut_valid)
        eligible_any.append(item)
        if init_iou >= min_start_iou:
            eligible_clean.append(item)

    pool = eligible_clean
    if allow_low_iou_fallback and len(pool) < max_per_seq:
        pool = eligible_any
    if not pool:
        return []

    # Greedily select evenly spaced windows respecting min_stride
    ts = [x[0] for x in pool]
    if len(pool) <= max_per_seq:
        chosen = []
        for item in pool:
            if not chosen or item[0] - chosen[-1][0] >= min_stride:
                chosen.append(item)
        return chosen

    targets = np.linspace(ts[0], ts[-1], max_per_seq)
    chosen = []
    used = set()
    for tg in targets:
        best = None
        best_dist = 1e18
        for item in pool:
            t_cand = item[0]
            if t_cand in used:
                continue
            if any(abs(t_cand - c[0]) < min_stride for c in chosen):
                continue
            dist = abs(t_cand - tg)
            if dist < best_dist:
                best_dist = dist
                best = item
        if best is not None:
            chosen.append(best)
            used.add(best[0])
    chosen.sort(key=lambda x: x[0])
    return chosen


def grid_axes(reference_positions):
    p = np.asarray(reference_positions, np.float64)
    x0, y0 = p[:, 0, 0, 0], p[:, 0, 0, 1]
    dx, dy = p[:, 0, 1, 0] - x0, p[:, 1, 0, 1] - y0
    require(np.all(dx > 0) and np.all(dy > 0), 'Invalid reference grid ordering')
    return x0, dx, y0, dy


def target_supervision(target, valid, reference_positions, sigma_cells=1.0):
    """Build target token masks and center Gaussian heatmaps from future ground-truth boxes."""
    target = np.asarray(target, np.float64)
    p = np.asarray(reference_positions, np.float64)
    n, h = target.shape[:2]
    x0, dx, y0, dy = grid_axes(p)
    mask = np.zeros((n, h, 16, 16), bool)
    heat = np.zeros((n, h, 16, 16), np.float32)
    heat_valid = np.zeros((n, h), bool)
    for i in range(n):
        xs, ys = p[i, ..., 0], p[i, ..., 1]
        for k in range(h):
            if not valid[i, k]:
                continue
            cx, cy = target[i, k, :2]
            w, hh = np.exp(target[i, k, 2:])
            inside = (np.abs(xs - cx) <= w / 2.0) & (np.abs(ys - cy) <= hh / 2.0)
            ix, iy = (cx - x0[i]) / dx[i], (cy - y0[i]) / dy[i]
            in_window = (-0.5 <= ix <= 15.5) and (-0.5 <= iy <= 15.5)
            if in_window:
                inside[int(np.clip(round(iy), 0, 15)), int(np.clip(round(ix), 0, 15))] = True
                gy, gx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')
                g = np.exp(-((gx - ix) ** 2 + (gy - iy) ** 2) / (2.0 * sigma_cells ** 2))
                heat[i, k] = (g / g.sum()).astype(np.float32)
                heat_valid[i, k] = True
            mask[i, k] = inside
    return mask, heat, heat_valid


def state_boxes(states, image_hw):
    s = np.asarray(states, np.float64)
    wh = np.asarray(image_hw, np.float64)[..., ::-1]
    while wh.ndim < s.ndim:
        wh = wh[..., None, :]
    size = np.exp(np.clip(s[..., 2:], -12.0, 4.0)) * wh
    xy = s[..., :2] * wh - size / 2.0
    lo = np.minimum(np.maximum(xy, 0.0), wh - 10.0)
    hi = np.minimum(np.maximum(xy + size, 10.0), wh)
    return np.concatenate([lo, np.maximum(10.0, hi - lo)], -1)


def truth_boxes(states, image_hw):
    wh = np.asarray(image_hw, np.float64)[..., ::-1]
    while wh.ndim < np.asarray(states).ndim:
        wh = wh[..., None, :]
    size = np.exp(np.asarray(states, np.float64)[..., 2:]) * wh
    return np.concatenate([np.asarray(states, np.float64)[..., :2] * wh - size / 2.0, size], -1)


def crop_boxes(crop_norm, windows):
    """Map normalized localization-head crop boxes back to full-image xywh pixels."""
    out = np.zeros((len(windows), H, 4), dtype=np.float64)
    for i, w in enumerate(windows):
        ref = w['reference_window']
        ox, oy = ref['legacy_origin_xy']
        ih, iw = ref['image_hw']
        rf = float(ref['resize_factor'])
        for k in range(H):
            cx, cy, bw, bh = (np.asarray(crop_norm[i, k], np.float64) * 256.0 / rf).tolist()
            x1 = min(max(cx + ox - bw / 2.0, 0.0), iw - 10.0)
            y1 = min(max(cy + oy - bh / 2.0, 0.0), ih - 10.0)
            x2 = min(max(cx + ox + bw / 2.0, 10.0), iw)
            y2 = min(max(cy + oy + bh / 2.0, 10.0), ih)
            out[i, k] = [x1, y1, max(10.0, x2 - x1), max(10.0, y2 - y1)]
    return out


def baselines(origin, raw_hist_states):
    origin = np.asarray(origin, np.float32)
    hold = np.repeat(origin[:, None], H, 1)
    velocity = np.asarray(raw_hist_states, np.float32)[:, -1, :2] - np.asarray(raw_hist_states, np.float32)[:, -2, :2]
    cv = hold.copy()
    cv[..., :2] += velocity[:, None] * np.arange(1, H + 1, dtype=np.float32)[None, :, None]
    return dict(hold=hold, constant_velocity=cv)


def window_rows(pred_states, ids, labels, image_hw, origin, windows, method):
    boxes = state_boxes(pred_states, image_hw[ids])
    truth = truth_boxes(labels['target'][ids], image_hw[ids])
    start = state_boxes(np.asarray(origin)[ids][:, None], image_hw[ids])[:, 0]
    rows = []
    for k, j in enumerate(ids):
        for h in range(H):
            if not labels['valid'][j, h]:
                continue
            b, g = boxes[k, h], truth[k, h]
            area = np.maximum(0.0, np.minimum(b[:2] + b[2:], g[:2] + g[2:]) - np.maximum(b[:2], g[:2])).prod()
            iou = float(area / max(b[2:].prod() + g[2:].prod() - area, 1e-12))
            bc, gc, sc = b[:2] + b[2:] / 2.0, g[:2] + g[2:] / 2.0, start[k, :2] + start[k, 2:] / 2.0
            err = float(np.linalg.norm(bc - gc))
            rows.append(dict(
                method=method,
                window_id=windows[j]['window_id'],
                sequence=windows[j]['sequence'],
                horizon=h + 1,
                iou=iou,
                center_error_pixels=err,
                center_error_over_diagonal=err / max(float(np.linalg.norm(g[2:])), 1.0),
                predicted_displacement_pixels=float(np.linalg.norm(bc - sc)),
                truth_displacement_pixels=float(np.linalg.norm(gc - sc)),
            ))
    return rows


def summarize(rows):
    if not rows:
        return None
    keys = ['iou', 'center_error_pixels', 'center_error_over_diagonal']
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out['samples'] = len(rows)
    out['windows'] = len({r['window_id'] for r in rows})
    out['sequences'] = len({r['sequence'] for r in rows})
    out['by_horizon'] = {
        str(h): {k: float(np.mean([r[k] for r in rows if r['horizon'] == h])) for k in keys}
        for h in [1, 2, 5, 10] if any(r['horizon'] == h for r in rows)
    }
    by_window = {}
    for r in rows:
        by_window.setdefault(r['window_id'], []).append(r)
    low = [w for w, rs in by_window.items() if np.mean([r['truth_displacement_pixels'] for r in rs]) < 10.0]
    if low:
        lr = [r for w in low for r in by_window[w]]
        out['low_motion_windows'] = len(low)
        out['low_motion_predicted_displacement_pixels'] = float(np.mean([r['predicted_displacement_pixels'] for r in lr]))
        out['low_motion_truth_displacement_pixels'] = float(np.mean([r['truth_displacement_pixels'] for r in lr]))
    high = [w for w, rs in by_window.items() if np.mean([r['truth_displacement_pixels'] for r in rs]) >= 10.0]
    if high:
        hr = [r for w in high for r in by_window[w]]
        out['moving_windows'] = len(high)
        out['moving_iou'] = float(np.mean([r['iou'] for r in hr]))
        out['moving_center_error_pixels'] = float(np.mean([r['center_error_pixels'] for r in hr]))
    return out


def apply_short_history_mask_np(raw_cond, feature_valid, token_valid, fusion, time_offsets, crop_scale, k_keep):
    """Apply right-aligned causal short-history truncation keeping the rightmost k_keep slots."""
    k = int(k_keep)
    require(1 <= k <= 8, f'Invalid short-history length: {k}')
    if k == 8:
        return raw_cond, feature_valid, token_valid, fusion, time_offsets, crop_scale
    pad_n = 8 - k
    rc = raw_cond.copy()
    fv = feature_valid.copy()
    tv = token_valid.copy()
    fu = fusion.copy()
    to = time_offsets.copy()
    cs = crop_scale.copy()

    # Mask left pad_n slots and repeat earliest valid state to keep prefix velocity zero
    fv[:pad_n] = False
    tv[:pad_n] = False
    fu[:pad_n] = 0.0
    rc[:pad_n, :4] = rc[pad_n, :4]
    rc[:pad_n, 4:8] = 0.0    # state_delta = 0
    rc[:pad_n, 8:17] = 0.0   # background = 0
    rc[:pad_n, 17:19] = 0.0  # modality_valid = 0
    rc[:pad_n, 19] = 0.0     # fv_col = 0
    rc[:pad_n, 20] = 0.0     # delta_steps = 0
    if k == 1:
        rc[pad_n, 4:8] = 0.0
        rc[pad_n, 8:17] = 0.0
    to[:pad_n] = -1.0
    cs[:pad_n] = 0.0
    return rc, fv, tv, fu, to, cs
