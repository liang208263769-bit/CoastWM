"""NumPy box geometry, feature sampling, and auxiliary gating utilities."""
import math
import numpy as np


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def box_to_state(box, image_hw):
    x, y, w, h = map(float, box)
    ih, iw = map(float, image_hw)
    require(w > 0 and h > 0 and ih > 0 and iw > 0 and np.isfinite([x, y, w, h]).all(), 'Invalid pixel box')
    return np.array([(x + w / 2.0) / iw, (y + h / 2.0) / ih, math.log(w / iw), math.log(h / ih)], dtype=np.float32)


def state_to_clipped_box(state, image_hw):
    s = np.asarray(state, dtype=np.float64)
    require(s.shape == (4,) and np.isfinite(s).all(), 'Invalid predicted state')
    ih, iw = map(float, image_hw)
    w = math.exp(float(np.clip(s[2], -12.0, 4.0))) * iw
    h = math.exp(float(np.clip(s[3], -12.0, 4.0))) * ih
    cx = float(s[0]) * iw
    cy = float(s[1]) * ih
    x1 = min(max(cx - w / 2.0, 0.0), iw - 10.0)
    y1 = min(max(cy - h / 2.0, 0.0), ih - 10.0)
    x2 = min(max(cx + w / 2.0, 10.0), iw)
    y2 = min(max(cy + h / 2.0, 10.0), ih)
    return [float(x1), float(y1), float(max(10.0, x2 - x1)), float(max(10.0, y2 - y1))]


def clip_box_xywh(box, image_hw):
    x, y, w, h = map(float, box)
    ih, iw = map(float, image_hw)
    x1 = min(max(x, 0.0), iw - 10.0)
    y1 = min(max(y, 0.0), ih - 10.0)
    x2 = min(max(x + w, 10.0), iw)
    y2 = min(max(y + h, 10.0), ih)
    return [float(x1), float(y1), float(max(10.0, x2 - x1)), float(max(10.0, y2 - y1))]


def blend_box_scale(cand_box, prior_box, keep_ratio, image_hw):
    """Blend box scale with prior during soft-relock while keeping candidate center."""
    cx = float(cand_box[0]) + 0.5 * float(cand_box[2])
    cy = float(cand_box[1]) + 0.5 * float(cand_box[3])
    w = keep_ratio * float(prior_box[2]) + (1.0 - keep_ratio) * float(cand_box[2])
    h = keep_ratio * float(prior_box[3]) + (1.0 - keep_ratio) * float(cand_box[3])
    return clip_box_xywh([cx - 0.5 * w, cy - 0.5 * h, w, h], image_hw)


def is_near_border(box, image_hw, margin=15.0):
    ih, iw = map(float, image_hw)
    x, y, w, h = map(float, box)
    return (x <= margin) or (y <= margin) or (x + w >= iw - margin) or (y + h >= ih - margin)


def extend_rollout_box(plan_states, coast_k, image_hw, gate_cfg):
    """Return H-branch prior box at coast_k using neural rollout up to 10 steps, then damped extrapolation."""
    n_plan = len(plan_states)
    if coast_k < n_plan:
        return state_to_clipped_box(plan_states[coast_k], image_hw)
    # Estimate terminal velocity from the second half of the plan to reduce noise
    s_end = np.asarray(plan_states[-1], dtype=np.float64)
    idx_ref = max(0, n_plan - 5)
    denom = float(max(1, (n_plan - 1) - idx_ref))
    v_term = (s_end[:2] - np.asarray(plan_states[idx_ref], dtype=np.float64)[:2]) / denom
    max_step = float(gate_cfg.get('post_horizon_max_step_norm', 0.04))
    v_norm = float(math.hypot(v_term[0], v_term[1]))
    if v_norm > max_step and v_norm > 1e-8:
        v_term = v_term * (max_step / v_norm)
    gamma = float(gate_cfg.get('post_horizon_vel_damping', 0.85))
    m = int(coast_k - (n_plan - 1))
    factor = gamma * (1.0 - (gamma ** m)) / max(1.0 - gamma, 1e-6)
    st = s_end.copy()
    st[:2] = s_end[:2] + v_term * factor
    return state_to_clipped_box(st, image_hw)


def mask16(padding):
    a = np.asarray(padding, dtype=bool)
    require(a.shape[-2:] == (256, 256), 'padding_mask must have shape (256, 256)')
    blocks = a.reshape(*a.shape[:-2], 16, 16, 16, 16)
    return ~blocks.any(axis=(-3, -1))


def token_positions(origins, sides, image_hw):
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


def legal_gt(box, image_hw):
    if box is None or len(box) != 4 or not np.isfinite(box).all():
        return False
    x, y, w, h = map(float, box)
    ih, iw = map(float, image_hw)
    return w > 0 and h > 0 and 0.0 <= x <= iw - w and 0.0 <= y <= ih - h


def box_center_dist(a, b):
    return float(math.hypot((a[0] + a[2] * 0.5) - (b[0] + b[2] * 0.5),
                            (a[1] + a[3] * 0.5) - (b[1] + b[3] * 0.5)))


def box_diag(b):
    return float(math.hypot(max(float(b[2]), 1.0), max(float(b[3]), 1.0)))


def box_area(b):
    return float(max(float(b[2]), 1.0) * max(float(b[3]), 1.0))


def sample_box_feature(norm_feat_416x16x16, box_xywh, crop_origin_xy, crop_side):
    """Sample a 3x3 L2-normalized feature vector around box center on a 416x16x16 map."""
    cx = float(box_xywh[0]) + 0.5 * float(box_xywh[2])
    cy = float(box_xywh[1]) + 0.5 * float(box_xywh[3])
    ox, oy = float(crop_origin_xy[0]), float(crop_origin_xy[1])
    side = max(float(crop_side), 1.0)
    gx = (cx - ox) / side * 16.0 - 0.5
    gy = (cy - oy) / side * 16.0 - 0.5
    ix = int(np.clip(round(gx), 0, 15))
    iy = int(np.clip(round(gy), 0, 15))
    x0, x1 = max(0, ix - 1), min(16, ix + 2)
    y0, y1 = max(0, iy - 1), min(16, iy + 2)
    vec = norm_feat_416x16x16[:, y0:y1, x0:x1].mean(axis=(1, 2)).astype(np.float64)
    nrm = float(np.linalg.norm(vec))
    return (vec / max(nrm, 1e-8)).astype(np.float32)


def cosine_sim(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)))


def apply_frame_degradation(img_6ch, mode):
    """Apply controlled sensor blackout (both or rgb_only) to a 6-channel RGB-T image."""
    if mode is None:
        return img_6ch, (True, True)
    if mode == 'both':
        return np.zeros_like(img_6ch), (False, False)
    if mode == 'rgb_only':
        out = img_6ch.copy()
        out[:, :, :3] = 0
        return out, (False, True)
    raise RuntimeError(f'Unknown degradation mode: {mode}')


class OnlineHistoryBuffer:
    """Fixed-length 8-slot online observation history queue."""
    def __init__(self, image_hw, history_length=8):
        self.image_hw = tuple(int(v) for v in image_hw)
        self.history_length = int(history_length)
        self.slots = []

    @property
    def latest_time(self):
        return self.slots[-1]['time'] if self.slots else None

    def ready(self):
        return len(self.slots) >= self.history_length

    def push_init(self, initial_box):
        require(len(self.slots) == 0, 'Already initialized')
        st = box_to_state(initial_box, self.image_hw)
        self.slots.append(dict(
            time=0,
            committed_box=[float(v) for v in initial_box],
            state=st,
            state_delta=np.zeros(4, dtype=np.float32),
            background=np.zeros(9, dtype=np.float32),
            modality_valid=np.array([True, True], dtype=bool),
            feature_valid=False,
            delta_steps=0,
            crop_origin=[0, 0],
            crop_side=0,
            fusion=np.zeros((416, 16, 16), dtype=np.float32),
            token_valid=np.zeros((16, 16), dtype=bool),
        ))

    def push_step(self, time_idx, committed_box, fusion_pre_head, padding_mask,
                  search_meta, bg_estimate, after_gap=False, modality_valid=(True, True)):
        require(len(self.slots) > 0 and time_idx > self.slots[-1]['time'], 'Frame index must increase')
        prev_state = self.slots[-1]['state']
        st = box_to_state(committed_box, self.image_hw)
        f = np.asarray(fusion_pre_head, dtype=np.float32)
        if f.shape == (1, 416, 16, 16):
            f = f[0]
        require(f.shape == (416, 16, 16) and np.isfinite(f).all(), 'Invalid fusion feature tensor')
        tv = mask16(padding_mask)
        bg = np.asarray(bg_estimate['condition'] if (not after_gap and bg_estimate.get('valid')) else [0.0] * 9,
                        dtype=np.float32)
        s_delta = np.zeros(4, dtype=np.float32) if after_gap else (st - prev_state).astype(np.float32)
        self.slots.append(dict(
            time=int(time_idx),
            committed_box=[float(v) for v in committed_box],
            state=st,
            state_delta=s_delta,
            background=bg,
            modality_valid=np.asarray(modality_valid, dtype=bool),
            feature_valid=True,
            delta_steps=1,
            crop_origin=[int(v) for v in search_meta['origin_xy']],
            crop_side=int(search_meta['side']),
            fusion=f.copy(),
            token_valid=tv.copy(),
        ))
        if len(self.slots) > self.history_length:
            self.slots = self.slots[-self.history_length:]

    def predict_hold_state(self):
        return self.slots[-1]['state'].copy()

    def predict_hold_box(self):
        return list(self.slots[-1]['committed_box'])

    def predict_cv_rollout_states(self, horizon=10):
        require(self.ready(), 'History buffer not ready for constant-velocity rollout')
        s_last = self.slots[-1]['state']
        s_prev = self.slots[-2]['state']
        vel = s_last[:2] - s_prev[:2]
        states = []
        for k in range(1, horizon + 1):
            st = s_last.copy()
            st[:2] = s_last[:2] + vel * float(k)
            states.append(st)
        return np.stack(states, axis=0)

    def assemble_wm_inputs(self, norm):
        require(self.ready(), 'History buffer not ready for world-model rollout')
        win = self.slots[-self.history_length:]
        require(win[-1]['feature_valid'] and bool(win[-1]['token_valid'].any()), 'Latest slot has no valid tokens')

        f_mean = np.asarray(norm['feature_mean'], dtype=np.float32)[None, :, None, None]
        f_std = np.asarray(norm['feature_std'], dtype=np.float32)[None, :, None, None]
        c_mean = np.asarray(norm['condition_mean'], dtype=np.float32)[None, :]
        c_std = np.asarray(norm['condition_std'], dtype=np.float32)[None, :]

        raw_fusion = np.stack([s['fusion'] for s in win], axis=0)
        t_valid = np.stack([s['token_valid'] for s in win], axis=0)
        f_valid = np.asarray([s['feature_valid'] for s in win], dtype=bool)
        eff_valid = t_valid & f_valid[:, None, None]
        norm_fusion = np.where(eff_valid[:, None], (raw_fusion - f_mean) / f_std, np.float32(0.0)).astype(np.float32)

        states = np.stack([s['state'] for s in win], axis=0)
        deltas = np.stack([s['state_delta'] for s in win], axis=0)
        bgs = np.stack([s['background'] for s in win], axis=0)
        m_valid = np.stack([s['modality_valid'] for s in win], axis=0).astype(np.float32)
        fv_col = f_valid.astype(np.float32)[:, None]
        d_steps = np.asarray([s['delta_steps'] for s in win], dtype=np.float32)[:, None]
        raw_cond = np.concatenate([states, deltas, bgs, m_valid, fv_col, d_steps], axis=-1).astype(np.float32)
        norm_cond = ((raw_cond - c_mean) / c_std).astype(np.float32)

        c_origins = np.asarray([s['crop_origin'] for s in win], dtype=np.float32)
        c_sides = np.asarray([s['crop_side'] for s in win], dtype=np.float32)
        hw_arr = np.asarray(self.image_hw, dtype=np.float32)
        tok_pos = token_positions(c_origins[None], c_sides[None], hw_arr[None])
        ref_pos = tok_pos[:, -1].copy()

        t_offsets = np.linspace(-1.0, 0.0, self.history_length, dtype=np.float32)[None, :]
        crop_scale = (c_sides[:, None] / hw_arr[None, ::-1]).astype(np.float32)[None]

        return dict(
            feature_valid=f_valid[None],
            token_positions=tok_pos,
            reference_positions=ref_pos,
            conditions=norm_cond[None],
            origin=states[-1][None].copy(),
            time_offsets=t_offsets,
            crop_scale=crop_scale,
            fusion=norm_fusion[None],
            token_valid=eff_valid[None],
        )


def decide_hu_gate(mode, coast_k, prior_box, default_u_box, raw_score_max, candidates,
                      score_ema, gate_cfg, image_hw, cand_feat_cos=None, pending_state=None):
    """Stateless H/U gating arbiter supporting rescue, relock, soft-relock, and escape."""
    diag = max(box_diag(prior_box), 20.0)
    p_area = max(box_area(prior_box), 100.0)
    ema_ref = max(float(score_ema), 0.25)
    pend = pending_state if pending_state is not None else {}
    empty_pend = dict(soft_prev_box=None, escape_prev_box=None)

    def feat_cos_of(rank_idx):
        if cand_feat_cos is None:
            return None
        return cand_feat_cos.get(rank_idx)

    if mode == 'U':
        u_dist = box_center_dist(default_u_box, prior_box) / diag
        u_ar = box_area(default_u_box) / p_area
        u_rel = float(raw_score_max) / ema_ref
        fcos0 = feat_cos_of(0)
        u_score_ok = (raw_score_max >= gate_cfg['u_min_score']) and (u_rel >= gate_cfg['u_min_rel_score'])
        u_area_ok = (gate_cfg['u_min_area_ratio'] <= u_ar <= gate_cfg['u_max_area_ratio'])

        # Distractor-aware jump gating
        has_local_competitor = False
        for idx, c in enumerate(candidates):
            if idx == 0:
                continue
            sc = float(c['raw_response'])
            if sc < gate_cfg['local_continuity_min_score']:
                continue
            cbox = clip_box_xywh(c['box_rgb_xywh'], image_hw)
            cd = box_center_dist(cbox, prior_box) / diag
            car = box_area(cbox) / p_area
            fcos = feat_cos_of(idx)
            if (cd <= gate_cfg['local_continuity_max_jump_diag']
                    and gate_cfg['relock_min_area_ratio'] <= car <= gate_cfg['relock_max_area_ratio']
                    and (fcos is None or fcos >= gate_cfg['local_continuity_min_feat_cos'])):
                has_local_competitor = True
                break

        if u_dist <= gate_cfg['u_max_jump_diag']:
            u_jump_ok = True
        else:
            u_jump_ok = (
                (not has_local_competitor)
                and (raw_score_max >= gate_cfg['u_high_score_override'])
                and (u_dist <= gate_cfg['u_override_max_jump_diag'])
                and (fcos0 is None or fcos0 >= gate_cfg['u_override_min_feat_cos'])
            )

        if u_score_ok and u_area_ok and u_jump_ok:
            return dict(branch='U', chosen_box=list(default_u_box), reason='u_trusted',
                        chosen_rank=0, chosen_score=float(raw_score_max), chosen_feat_cos=fcos0,
                        next_pending=empty_pend)

        # Top-K candidate rescue using spatial continuity and latent cosine similarity
        best_rescue = None
        for idx, c in enumerate(candidates):
            if idx == 0:
                continue
            sc = float(c['raw_response'])
            cbox = clip_box_xywh(c['box_rgb_xywh'], image_hw)
            cd = box_center_dist(cbox, prior_box) / diag
            car = box_area(cbox) / p_area
            fcos = feat_cos_of(idx)
            if sc < gate_cfg['rescue_min_score']:
                continue
            if not (gate_cfg['relock_min_area_ratio'] <= car <= gate_cfg['relock_max_area_ratio']):
                continue
            if cd > gate_cfg['rescue_max_jump_diag']:
                continue
            if fcos is not None and fcos < gate_cfg['rescue_min_feat_cos']:
                continue
            jscore = sc + (0.25 * fcos if fcos is not None else 0.0) - 0.15 * cd
            if best_rescue is None or jscore > best_rescue[0]:
                best_rescue = (jscore, idx, cbox, sc, fcos)

        if best_rescue is not None:
            _, ridx, rbox, rsc, rcos = best_rescue
            return dict(branch='U_rescue', chosen_box=rbox, reason=f'candidate_rescue_r{ridx}',
                        chosen_rank=ridx, chosen_score=rsc, chosen_feat_cos=rcos,
                        next_pending=empty_pend)

        reasons = []
        if not u_score_ok:
            reasons.append('low_score')
        if not u_area_ok:
            reasons.append('area_anomaly')
        if not u_jump_ok:
            reasons.append('jump_competitor' if has_local_competitor else 'jump_anomaly')
        return dict(branch='H', chosen_box=list(prior_box), reason='enter_H:' + '+'.join(reasons),
                    chosen_rank=None, chosen_score=float(raw_score_max), chosen_feat_cos=fcos0,
                    next_pending=empty_pend)

    # mode == 'H' (coasting, relock, soft-relock, and escape)
    pool = [(0, default_u_box, float(raw_score_max))]
    for idx, c in enumerate(candidates):
        if idx == 0:
            continue
        pool.append((idx, clip_box_xywh(c['box_rgb_xywh'], image_hw), float(c['raw_response'])))

    # Direct high-confidence relock with coast-step adaptive radius
    min_sc = max(gate_cfg['relock_min_score'], gate_cfg['relock_min_rel_score'] * ema_ref)
    max_relock_jump = (gate_cfg['relock_base_max_jump_diag']
                       + gate_cfg['relock_jump_expand_per_step'] * min(coast_k, gate_cfg['max_rollout_steps']))
    best_relock = None
    for idx, cbox, sc in pool:
        if sc < min_sc:
            continue
        car = box_area(cbox) / p_area
        if not (gate_cfg['relock_min_area_ratio'] <= car <= gate_cfg['relock_max_area_ratio']):
            continue
        cd = box_center_dist(cbox, prior_box) / diag
        if cd > max_relock_jump:
            continue
        fcos = feat_cos_of(idx)
        if (fcos is not None and coast_k <= gate_cfg['max_rollout_steps']
                and sc < gate_cfg['u_high_score_override'] and fcos < gate_cfg['relock_min_feat_cos']):
            continue
        jscore = sc + (0.25 * fcos if fcos is not None else 0.0) - 0.10 * cd
        if best_relock is None or jscore > best_relock[0]:
            best_relock = (jscore, idx, list(cbox), sc, fcos)

    if best_relock is not None:
        _, ridx, rbox, rsc, rcos = best_relock
        return dict(branch='U_relock', chosen_box=rbox, reason=f'relock_from_H_r{ridx}',
                    chosen_rank=ridx, chosen_score=rsc, chosen_feat_cos=rcos,
                    next_pending=empty_pend)

    next_pend = dict(soft_prev_box=None, escape_prev_box=None)

    # Two-frame confirmed soft-relock for low-contrast re-acquisition
    if coast_k >= gate_cfg['soft_relock_min_coast_steps']:
        best_soft = None
        for idx, cbox, sc in pool:
            if sc < gate_cfg['soft_relock_min_score']:
                continue
            car = box_area(cbox) / p_area
            if not (gate_cfg['relock_min_area_ratio'] <= car <= gate_cfg['relock_max_area_ratio']):
                continue
            cd = box_center_dist(cbox, prior_box) / diag
            if cd > gate_cfg['soft_relock_max_jump_diag']:
                continue
            fcos = feat_cos_of(idx)
            if fcos is not None:
                if fcos < gate_cfg['soft_relock_min_feat_cos']:
                    continue
            else:
                # Require slightly higher score when latent feature cosine is unavailable
                if sc < max(gate_cfg['soft_relock_min_score'] + 0.05, 0.25):
                    continue
            jscore = sc + (0.30 * fcos if fcos is not None else 0.0) - 0.20 * cd
            if best_soft is None or jscore > best_soft[0]:
                best_soft = (jscore, idx, list(cbox), sc, fcos)

        if best_soft is not None:
            _, sidx, sbox, ssc, scos = best_soft
            prev_s = pend.get('soft_prev_box')
            if prev_s is not None and (box_center_dist(sbox, prev_s) / diag) <= gate_cfg['soft_relock_pair_max_dist_diag']:
                blended = blend_box_scale(sbox, prior_box, gate_cfg['soft_relock_scale_keep'], image_hw)
                return dict(branch='U_soft_relock', chosen_box=blended, reason=f'soft_relock_r{sidx}',
                            chosen_rank=sidx, chosen_score=ssc, chosen_feat_cos=scos,
                            next_pending=empty_pend)
            next_pend['soft_prev_box'] = sbox

    # Two-frame confirmed anti-deadlock escape after prolonged coasting
    if coast_k >= gate_cfg['escape_min_coast_steps']:
        best_esc = None
        for idx, cbox, sc in pool:
            thr = (gate_cfg['escape_border_min_score'] if is_near_border(cbox, image_hw)
                   else gate_cfg['escape_min_score'])
            if sc < thr:
                continue
            car = box_area(cbox) / p_area
            if not (gate_cfg['relock_min_area_ratio'] <= car <= gate_cfg['relock_max_area_ratio']):
                continue
            if best_esc is None or sc > best_esc[0]:
                best_esc = (sc, idx, list(cbox), sc, feat_cos_of(idx))

        if best_esc is not None:
            _, eidx, ebox, esc_sc, ecos = best_esc
            prev_e = pend.get('escape_prev_box')
            if prev_e is not None and (box_center_dist(ebox, prev_e) / diag) <= gate_cfg['escape_pair_max_dist_diag']:
                return dict(branch='U_escape', chosen_box=ebox, reason=f'escape_deadlock_r{eidx}',
                            chosen_rank=eidx, chosen_score=esc_sc, chosen_feat_cos=ecos,
                            next_pending=empty_pend)
            next_pend['escape_prev_box'] = ebox

    return dict(branch='H', chosen_box=list(prior_box), reason=f'coast_H_step{coast_k}',
                chosen_rank=None, chosen_score=float(raw_score_max), chosen_feat_cos=feat_cos_of(0),
                next_pending=next_pend)


def evaluate_sequence_boxes(committed_boxes, gt_boxes, image_hw, occlusion_range=None):
    """Evaluate sequence IoU, center error, outage IoU, and post-outage recovery."""
    per_frame = []
    valid_ious, valid_errs = [], []
    occ_ious, post_ious = [], []
    occ_lo, occ_hi = occlusion_range if occlusion_range is not None else (-1, -1)

    for t, box in enumerate(committed_boxes):
        if t == 0:
            per_frame.append(dict(frame_id=0, is_initialization=True, gt_valid=legal_gt(gt_boxes[0], image_hw),
                                  iou=None, center_error_pixels=None))
            continue
        gt = gt_boxes[t] if t < len(gt_boxes) else None
        if not legal_gt(gt, image_hw):
            per_frame.append(dict(frame_id=t, is_initialization=False, gt_valid=False,
                                  iou=None, center_error_pixels=None))
            continue
        b = np.asarray(box, dtype=np.float64)
        g = np.asarray(gt, dtype=np.float64)
        inter = np.maximum(0.0, np.minimum(b[:2] + b[2:], g[:2] + g[2:]) - np.maximum(b[:2], g[:2])).prod()
        iou = float(inter / max(b[2:].prod() + g[2:].prod() - inter, 1e-12))
        err = float(np.linalg.norm((b[:2] + b[2:] / 2.0) - (g[:2] + g[2:] / 2.0)))
        valid_ious.append(iou)
        valid_errs.append(err)
        if occ_lo <= t <= occ_hi:
            occ_ious.append(iou)
        elif occ_hi >= 0 and t > occ_hi:
            post_ious.append(iou)
        per_frame.append(dict(frame_id=t, is_initialization=False, gt_valid=True,
                              iou=iou, center_error_pixels=err))

    summary = dict(
        total_frames=len(committed_boxes),
        evaluated_non_init_frames=len(valid_ious),
        mean_iou=float(np.mean(valid_ious)) if valid_ious else None,
        mean_center_error_pixels=float(np.mean(valid_errs)) if valid_errs else None,
        ratio_iou_ge_05=float(np.mean([v >= 0.5 for v in valid_ious])) if valid_ious else None,
        frames_iou_lt_01=int(sum(v < 0.1 for v in valid_ious)),
    )
    if occlusion_range is not None:
        summary['occlusion_mean_iou'] = float(np.mean(occ_ious)) if occ_ious else None
        summary['post_occlusion_mean_iou'] = float(np.mean(post_ious)) if post_ious else None
        summary['post_occlusion_recovered'] = bool(summary['post_occlusion_mean_iou'] is not None
                                                   and summary['post_occlusion_mean_iou'] >= 0.5)
    return summary, per_frame


def aggregate_by_attribute(per_sequence, seq_attributes, report_attributes, methods):
    """Aggregate sequence IoU and center error grouped by official LasHeR attributes."""
    out = {}
    for attr in report_attributes:
        matched = [s for s in per_sequence.keys() if attr in seq_attributes.get(s, [])]
        if not matched:
            continue
        row = dict(num_sequences=len(matched), sequences=matched, methods={})
        for m in methods:
            ious = [per_sequence[s][m]['evaluation']['mean_iou'] for s in matched
                    if per_sequence[s][m]['evaluation']['mean_iou'] is not None]
            errs = [per_sequence[s][m]['evaluation']['mean_center_error_pixels'] for s in matched
                    if per_sequence[s][m]['evaluation']['mean_center_error_pixels'] is not None]
            row['methods'][m] = dict(
                mean_iou=float(np.mean(ious)) if ious else None,
                mean_err_px=float(np.mean(errs)) if errs else None,
            )
        out[attr] = row
    return out
