"""Observed RGB background similarity. Never transforms a target state."""
import copy

import cv2
import numpy as np


SETTINGS = {
    'long_edge': 960, 'target_exclusion_factor': 1.5, 'min_tracks': 20,
    'min_inlier_ratio': .5, 'min_hull_fraction': .1, 'min_grid_fraction': .25,
    'max_median_residual_working_px': 2., 'ransac_threshold_working_px': 3.,
    'scale_range': [.5, 2.], 'seed': 20261130, 'history_length': 8,
}
CONDITION_FIELDS = ['tx/W', 'ty/H', 'sin_theta', 'cos_theta', 'log_scale',
                    'inlier_ratio', 'median_residual/image_diagonal',
                    'inlier_hull_fraction', 'valid']


def valid_box(box):
    return (np.asarray(box).shape == (4,) and np.isfinite(box).all()
            and box[2] > 0 and box[3] > 0)


def working_to_original(points, scale_xy):
    # LK points denote pixel centers, with cv2.resize half-pixel sampling.
    return (np.asarray(points, dtype=np.float64) + .5) / scale_xy - .5


def estimate(previous, current, previous_box, current_box, *, return_tracks=False):
    invalid = {'valid': False, 'condition': None, 'matrix_previous_to_current': None,
               'reason': None, 'quality': {}, 'calibrated_probability': False,
               'condition_fields': CONDITION_FIELDS, 'translation_origin': 'RGB pixel center (0,0)'}
    tracks = {'previous': np.empty((0, 2)), 'current': np.empty((0, 2)),
              'inlier': np.empty(0, dtype=bool)}

    def fail(reason):
        invalid['reason'] = reason
        return (invalid, tracks) if return_tracks else invalid
    if (previous.shape != current.shape or previous.ndim != 3 or previous.shape[2] != 3
            or previous.dtype != np.uint8 or current.dtype != np.uint8):
        return fail('image_shape_or_dtype')
    if not valid_box(previous_box) or not valid_box(current_box):
        return fail('invalid_exclusion_box')
    h, w = previous.shape[:2]
    if min(h, w) < 32:
        return fail('image_too_small')
    scale = min(1., SETTINGS['long_edge'] / max(h, w))
    size = (round(w * scale), round(h * scale))
    scale_xy = np.array([size[0] / w, size[1] / h])
    sx, sy = scale_xy
    images = [cv2.cvtColor(cv2.resize(im, size), cv2.COLOR_RGB2GRAY)
              for im in (previous, current)]
    masks = []
    for box in (previous_box, current_box):
        mask = np.full((size[1], size[0]), 255, np.uint8)
        x, y, bw, bh = box
        # Exclude an expanded predicted region, not a GT-derived mask.
        x0, y0 = max(0, int(np.floor((x - .25*bw)*sx))), max(0, int(np.floor((y - .25*bh)*sy)))
        x1, y1 = min(size[0], int(np.ceil((x+1.25*bw)*sx))), min(size[1], int(np.ceil((y+1.25*bh)*sy)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 0
        masks.append(mask)
    p = cv2.goodFeaturesToTrack(images[0], 1000, .01, 10, mask=masks[0])
    if p is None or len(p) < SETTINGS['min_tracks']:
        return fail('too_few_corners')
    q, status, _ = cv2.calcOpticalFlowPyrLK(images[0], images[1], p, None)
    if q is None or status is None:
        return fail('forward_lk')
    # Failed LK outputs are undefined; never pass them to the backward call.
    forward_ok = np.isfinite(q[:, 0]).all(1) & (status[:, 0] == 1)
    forward_ok &= ((q[:, 0, 0] >= 0) & (q[:, 0, 0] < size[0])
                   & (q[:, 0, 1] >= 0) & (q[:, 0, 1] < size[1]))
    p, q = p[forward_ok], q[forward_ok]
    if len(p) < SETTINGS['min_tracks']:
        return fail('too_few_forward_tracks')
    back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(images[1], images[0], q, None)
    if back is None or reverse_status is None:
        return fail('backward_lk')
    a, b = p[:, 0], q[:, 0]
    finite = np.isfinite(b).all(1) & np.isfinite(back[:, 0]).all(1)
    keep = finite & (reverse_status[:, 0] == 1)
    keep &= np.linalg.norm(a-back[:, 0], axis=1) <= 1.
    keep &= (b[:, 0] >= 0) & (b[:, 0] < size[0]) & (b[:, 1] >= 0) & (b[:, 1] < size[1])
    ids = np.flatnonzero(keep)
    ids = ids[masks[1][b[ids, 1].astype(int), b[ids, 0].astype(int)] != 0]
    invalid['quality']['tracked_points'] = len(ids)
    if len(ids) < SETTINGS['min_tracks']:
        return fail('too_few_consistent_tracks')
    a, b = working_to_original(a[ids], scale_xy), working_to_original(b[ids], scale_xy)
    tracks.update(previous=a, current=b, inlier=np.zeros(len(a), dtype=bool))
    cv2.setRNGSeed(SETTINGS['seed'])
    matrix, inlier = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
        ransacReprojThreshold=SETTINGS['ransac_threshold_working_px']/min(scale_xy),
        maxIters=2000, confidence=.99, refineIters=10)
    if matrix is None or inlier is None or not np.isfinite(matrix).all():
        return fail('ransac_failed')
    good = inlier[:, 0].astype(bool)
    tracks['inlier'] = good
    residual = np.linalg.norm(a @ matrix[:, :2].T + matrix[:, 2] - b, axis=1)
    n = int(good.sum())
    hull = cv2.convexHull(a[good].astype(np.float32)) if n >= 3 else None
    coverage = float(cv2.contourArea(hull) / (w*h)) if hull is not None else 0.
    cells = np.clip((a[good] / [w, h] * 4).astype(int), 0, 3)
    grid = len(set(map(tuple, cells))) / 16.
    ratio = n / len(a)
    median = float(np.median(residual[good])) if n else None
    invalid['quality'].update(inliers=n, inlier_ratio=ratio, inlier_hull_fraction=coverage,
        occupied_4x4_grid_fraction=grid, median_residual_original_px=median,
        p90_residual_original_px=float(np.percentile(residual[good], 90)) if n else None,
        working_scale_xy=scale_xy.tolist())
    zoom = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if (n < SETTINGS['min_tracks'] or ratio < SETTINGS['min_inlier_ratio']
            or coverage < SETTINGS['min_hull_fraction'] or grid < SETTINGS['min_grid_fraction']
            or median * max(scale_xy) > SETTINGS['max_median_residual_working_px']
            or not SETTINGS['scale_range'][0] <= zoom <= SETTINGS['scale_range'][1]):
        return fail('quality_gate')
    theta = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    result = {**invalid, 'valid': True, 'reason': None,
        'matrix_previous_to_current': matrix.tolist(),
        'condition': [float(matrix[0, 2]/w), float(matrix[1, 2]/h),
                      float(np.sin(theta)), float(np.cos(theta)), float(np.log(zoom)),
                      ratio, median/np.hypot(w, h), coverage, 1.]}
    return (result, tracks) if return_tracks else result


class BackgroundHistory:
    """Observed history only; invalid entries remain invalid, never forward-filled."""
    def __init__(self):
        self.entries = []

    def append(self, previous_time, current_time, estimate_result, delta_seconds=None):
        if current_time != previous_time + 1 or (self.entries and self.entries[-1]['to'] != previous_time):
            raise ValueError('Contiguous observed frame pair required')
        if delta_seconds is not None and (not np.isfinite(delta_seconds) or delta_seconds <= 0):
            raise ValueError('Invalid physical time interval')
        self.entries.append({'from': previous_time, 'to': current_time, 'delta_steps': 1,
            'delta_seconds': delta_seconds, 'observed_through': current_time,
            'estimate': copy.deepcopy(estimate_result)})
        self.entries = self.entries[-SETTINGS['history_length']:]

    def as_of(self, time):
        if self.entries and self.entries[-1]['to'] > time:
            raise ValueError('Background was not available at requested time')
        return copy.deepcopy(self.entries)
