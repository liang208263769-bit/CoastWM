"""Motion prior baselines (Kalman filter, constant velocity) and OPE metrics."""

import numpy as np

from .gate_utils import box_to_state, require
from .history import OnlineShortHistoryBuffer


def apply_frame_degradation(img_6ch, mode):
    """Apply controlled modality blackout to a 6-channel RGB-T image."""
    if mode is None:
        return img_6ch, (True, True)
    if mode == 'both':
        return np.zeros_like(img_6ch), (False, False)
    if mode == 'rgb_only':
        out = img_6ch.copy()
        out[:, :, :3] = 0
        return out, (False, True)
    if mode == 'ir_only':
        out = img_6ch.copy()
        out[:, :, 3:6] = 0
        return out, (True, False)
    raise RuntimeError(f'Unknown degradation mode: {mode}')


def scale_gate_cfg(base_gate_cfg, factor):
    """Scale core gate score thresholds uniformly for sensitivity studies."""
    cfg = dict(base_gate_cfg)
    keys = [
        'u_min_score',
        'u_min_rel_score',
        'relock_min_score',
        'relock_min_rel_score',
        'soft_relock_min_score',
        'rescue_min_score',
    ]
    for k in keys:
        if k in cfg:
            cfg[k] = float(np.clip(float(cfg[k]) * float(factor), 0.05, 0.95))
    return cfg


class KalmanStateTracker:
    """8-D constant-velocity Kalman filter in normalized [cx, cy, log_w, log_h] space."""

    def __init__(self, image_hw):
        self.image_hw = tuple(int(v) for v in image_hw)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0
        self.Q = np.diag([1e-4, 1e-4, 2e-5, 2e-5, 5e-4, 5e-4, 1e-4, 1e-4])
        self.R = np.diag([4e-4, 4e-4, 4e-4, 4e-4])
        self.x = None
        self.P = None
        self.updates = 0

    def init_box(self, box_xywh):
        st = box_to_state(box_xywh, self.image_hw).astype(np.float64)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = st
        self.P = np.diag([1e-3, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-2])
        self.updates = 1

    def step_predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4].astype(np.float32)

    def update_box(self, box_xywh, after_gap=False):
        z = box_to_state(box_xywh, self.image_hw).astype(np.float64)
        if after_gap:
            self.x[:4] = z
            self.x[4:] = 0.0
            self.P = np.diag([1e-3, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-2])
            self.updates += 1
            return
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I8 = np.eye(8, dtype=np.float64)
        self.P = (I8 - K @ self.H) @ self.P
        self.updates += 1

    def predict_rollout_states(self, horizon=10):
        require(self.x is not None, 'Kalman filter is not initialized')
        cur = self.x.copy()
        out = []
        for _ in range(horizon):
            cur = self.F @ cur
            out.append(cur[:4].astype(np.float32))
        return np.stack(out, axis=0)


def predict_cv_from_short_history(history: OnlineShortHistoryBuffer, horizon=10):
    """Extrapolate constant-velocity states from the last two history slots."""
    if len(history.slots) < 2:
        st = history.predict_hold_state()
        return np.repeat(st[None, :], horizon, axis=0)
    s_last = history.slots[-1]['state']
    s_prev = history.slots[-2]['state']
    vel = s_last[:2] - s_prev[:2]
    states = []
    for k in range(1, horizon + 1):
        st = s_last.copy()
        st[:2] = s_last[:2] + vel * float(k)
        states.append(st)
    return np.stack(states, axis=0)


def compute_ope_metrics(pred_boxes, gt_boxes):
    """Compute standard OPE metrics: PR@20px, NPR@0.20, and SR-AUC (21 thresholds)."""
    p = np.asarray(pred_boxes, dtype=np.float64)
    g = np.asarray(gt_boxes, dtype=np.float64)
    n = min(len(p), len(g))
    p, g = p[:n], g[:n]
    valid = (g[:, 2] > 0.0) & (g[:, 3] > 0.0)
    if not np.any(valid):
        return dict(pr=None, npr=None, sr_auc=None)
    p, g = p[valid], g[valid]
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
    ndist = np.hypot((pcx - gcx) / g[:, 2], (pcy - gcy) / g[:, 3])
    th_sr = np.linspace(0.0, 1.0, 21)
    return dict(
        pr=float(np.mean(dist <= 20.0)) * 100.0,
        npr=float(np.mean(ndist <= 0.20)) * 100.0,
        sr_auc=float(np.mean([(iou > t).mean() for t in th_sr])) * 100.0,
    )
