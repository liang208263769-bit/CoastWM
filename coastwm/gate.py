"""Pixel-level modality self-detection and Anti-Deadlock State-Machine Gate (AD-Gate)."""

import numpy as np


def require(ok: bool, message: str):
    if not ok:
        raise RuntimeError(message)


def clip_box_xywh(box, image_hw) -> list:
    """Clip [x, y, w, h] to valid image bounds."""
    h, w = int(image_hw[0]), int(image_hw[1])
    x, y, bw, bh = [float(v) for v in box]
    bw = float(np.clip(bw, 2.0, float(w)))
    bh = float(np.clip(bh, 2.0, float(h)))
    x = float(np.clip(x, 0.0, max(0.0, float(w) - bw)))
    y = float(np.clip(y, 0.0, max(0.0, float(h) - bh)))
    return [x, y, bw, bh]


def box_to_state(box, image_hw) -> np.ndarray:
    """Convert [x, y, w, h] box to normalized [cx/W, cy/H, log(w/W), log(h/H)] state."""
    h, w = float(image_hw[0]), float(image_hw[1])
    x, y, bw, bh = clip_box_xywh(box, image_hw)
    cx = (x + 0.5 * bw) / max(w, 1.0)
    cy = (y + 0.5 * bh) / max(h, 1.0)
    lw = np.log(max(bw / max(w, 1.0), 1e-4))
    lh = np.log(max(bh / max(h, 1.0), 1e-4))
    return np.array([cx, cy, lw, lh], dtype=np.float32)


def state_to_clipped_box(state, image_hw) -> list:
    """Convert normalized state back to a clipped [x, y, w, h] pixel box."""
    h, w = float(image_hw[0]), float(image_hw[1])
    cx, cy, lw, lh = [float(v) for v in state[:4]]
    bw = float(np.exp(np.clip(lw, -9.0, 0.5))) * w
    bh = float(np.exp(np.clip(lh, -9.0, 0.5))) * h
    x = cx * w - 0.5 * bw
    y = cy * h - 0.5 * bh
    return clip_box_xywh([x, y, bw, bh], image_hw)


def box_center_dist(a, b) -> float:
    acx, acy = float(a[0]) + 0.5 * float(a[2]), float(a[1]) + 0.5 * float(a[3])
    bcx, bcy = float(b[0]) + 0.5 * float(b[2]), float(b[1]) + 0.5 * float(b[3])
    return float(np.hypot(acx - bcx, acy - bcy))


def box_diag(b) -> float:
    return float(np.hypot(float(b[2]), float(b[3])))


def box_area(b) -> float:
    return float(max(0.0, float(b[2])) * max(0.0, float(b[3])))


def blend_box_scale(cand_box, prior_box, keep_ratio: float, image_hw) -> list:
    """Keep candidate center while blending box scale with prior during soft-relock."""
    cx = float(cand_box[0]) + 0.5 * float(cand_box[2])
    cy = float(cand_box[1]) + 0.5 * float(cand_box[3])
    kr = float(np.clip(keep_ratio, 0.0, 1.0))
    bw = kr * float(prior_box[2]) + (1.0 - kr) * float(cand_box[2])
    bh = kr * float(prior_box[3]) + (1.0 - kr) * float(cand_box[3])
    return clip_box_xywh([cx - 0.5 * bw, cy - 0.5 * bh, bw, bh], image_hw)


def is_near_border(box, image_hw, margin: float = 15.0) -> bool:
    h, w = float(image_hw[0]), float(image_hw[1])
    x, y, bw, bh = [float(v) for v in box]
    return (x <= margin) or (y <= margin) or (x + bw >= w - margin) or (y + bh >= h - margin)


def extend_rollout_box(plan_states: np.ndarray, coast_k: int, image_hw, gate_cfg: dict,
                       neural_horizon: int = 10) -> list:
    """Read neural rollout for the first neural_horizon steps, then damped velocity extrapolation."""
    H_avail = min(int(neural_horizon), len(plan_states))
    require(H_avail >= 2, 'plan_states requires at least 2 steps')
    if coast_k < H_avail:
        return state_to_clipped_box(plan_states[coast_k], image_hw)
    last_st = plan_states[H_avail - 1].astype(np.float64)
    prev_st = plan_states[H_avail - 2].astype(np.float64)
    vel = last_st[:2] - prev_st[:2]
    damping = float(gate_cfg.get('post_horizon_vel_damping', 0.85))
    extra = int(coast_k - (H_avail - 1))
    cur = last_st.copy()
    step_v = vel.copy()
    for _ in range(extra):
        step_v *= damping
        cur[:2] += step_v
    return state_to_clipped_box(cur.astype(np.float32), image_hw)


def sample_box_feature(norm_feat_416x16x16: np.ndarray, box_xywh, crop_origin_xy, crop_side: float) -> np.ndarray:
    """Pool normalized 16x16 fusion features inside box_xywh for cosine verification."""
    side = max(float(crop_side), 1.0)
    ox, oy = float(crop_origin_xy[0]), float(crop_origin_xy[1])
    x, y, bw, bh = [float(v) for v in box_xywh]
    u0 = np.clip((x - ox) / side * 16.0, 0.0, 15.0)
    v0 = np.clip((y - oy) / side * 16.0, 0.0, 15.0)
    u1 = np.clip((x + bw - ox) / side * 16.0, u0 + 0.5, 16.0)
    v1 = np.clip((y + bh - oy) / side * 16.0, v0 + 0.5, 16.0)
    ix0, iy0 = int(np.floor(u0)), int(np.floor(v0))
    ix1, iy1 = max(ix0 + 1, int(np.ceil(u1))), max(iy0 + 1, int(np.ceil(v1)))
    ix1, iy1 = min(16, ix1), min(16, iy1)
    patch = norm_feat_416x16x16[:, iy0:iy1, ix0:ix1]
    return patch.mean(axis=(1, 2)).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Pixel-only outage simulation helpers
# ---------------------------------------------------------------------------
def apply_pixel_degradation(img_6ch: np.ndarray, mode: str = None) -> np.ndarray:
    """Apply pixel-level modality blackout without returning external validity flags."""
    if mode is None:
        return img_6ch
    if mode == 'both':
        return np.zeros_like(img_6ch)
    if mode == 'rgb_only':
        out = img_6ch.copy()
        out[:, :, :3] = 0
        return out
    if mode == 'ir_only':
        out = img_6ch.copy()
        out[:, :, 3:6] = 0
        return out
    raise ValueError(f'Unknown pixel degradation mode: {mode}')


def is_periodic_nuc_frame(frame_idx: int, period: int = 60, duration: int = 8, start_offset: int = 30) -> bool:
    """Return True on periodic thermal NUC shutter blanking frames."""
    if frame_idx < start_offset:
        return False
    phase = (frame_idx - start_offset) % max(int(period), 1)
    return phase < int(duration)


# ---------------------------------------------------------------------------
# Online pixel-level modality and glare diagnostics
# ---------------------------------------------------------------------------
def inspect_frame_modalities_and_glare(img_6ch: np.ndarray, ref_box=None) -> dict:
    """Infer modality validity and visible glare state from single-frame pixel statistics."""
    H, W = img_6ch.shape[:2]
    # 4x subsampled global intensity and variance statistics
    sub = img_6ch[::4, ::4, :]
    rgb_sub = sub[:, :, :3].astype(np.float32)
    ir_sub = sub[:, :, 3:6].astype(np.float32)

    rgb_std = float(rgb_sub.std())
    rgb_max = float(rgb_sub.max()) if rgb_sub.size > 0 else 0.0
    ir_std = float(ir_sub.std())
    ir_max = float(ir_sub.max()) if ir_sub.size > 0 else 0.0

    rgb_valid = (rgb_std > 1.2) or (rgb_max > 6.0)
    ir_valid = (ir_std > 1.2) or (ir_max > 6.0)

    # Local 3.5x neighborhood glare ratio and thermal contrast
    if ref_box is not None and len(ref_box) == 4:
        cx = float(ref_box[0]) + 0.5 * float(ref_box[2])
        cy = float(ref_box[1]) + 0.5 * float(ref_box[3])
        half_s = max(float(max(ref_box[2], ref_box[3])) * 1.75, 32.0)
        x0 = int(max(0, np.floor(cx - half_s)))
        y0 = int(max(0, np.floor(cy - half_s)))
        x1 = int(min(W, np.ceil(cx + half_s)))
        y1 = int(min(H, np.ceil(cy + half_s)))
        roi = img_6ch[y0:y1:2, x0:x1:2, :] if (y1 - y0 >= 8 and x1 - x0 >= 8) else sub
    else:
        roi = sub

    rgb_roi = roi[:, :, :3].astype(np.float32)
    ir_roi = roi[:, :, 3:6].astype(np.float32)

    rgb_roi_max_ch = rgb_roi.max(axis=2) if rgb_roi.size > 0 else np.zeros((1, 1), dtype=np.float32)
    sat_ratio_local = float((rgb_roi_max_ch >= 238.0).mean())
    rgb_mean_local = float(rgb_roi.mean()) if rgb_roi.size > 0 else 0.0
    ir_std_local = float(ir_roi.std()) if ir_roi.size > 0 else 0.0

    rgb_global_max_ch = rgb_sub.max(axis=2) if rgb_sub.size > 0 else np.zeros((1, 1), dtype=np.float32)
    sat_ratio_global = float((rgb_global_max_ch >= 238.0).mean())

    # Detect visible saturation or washed-out high-luminance glare
    rgb_overexposed = rgb_valid and (
        (sat_ratio_local >= 0.18)
        or (sat_ratio_global >= 0.22)
        or (rgb_mean_local >= 182.0 and sat_ratio_local >= 0.08)
    )

    # Enable glare adaptation when TIR texture is healthy while RGB is saturated or absent
    ir_healthy = ir_valid and (ir_std_local >= 5.0 or ir_std >= 6.5)
    glare_or_single_deg = ir_healthy and (rgb_overexposed or (not rgb_valid))

    return dict(
        modality_valid=(bool(rgb_valid), bool(ir_valid)),
        rgb_valid=bool(rgb_valid),
        ir_valid=bool(ir_valid),
        rgb_overexposed=bool(rgb_overexposed),
        ir_healthy=bool(ir_healthy),
        glare_active=bool(glare_or_single_deg),
        sat_ratio_local=round(sat_ratio_local, 4),
        ir_std_local=round(ir_std_local, 3),
    )


# ---------------------------------------------------------------------------
# Anti-Deadlock State-Machine Gate (AD-Gate)
# ---------------------------------------------------------------------------
def decide_ad_gate(
    mode: str,
    coast_k: int,
    prior_box: list,
    default_u_box: list,
    raw_score_max: float,
    candidates: list,
    score_ema: float,
    gate_cfg: dict,
    image_hw: tuple,
    cand_feat_cos: dict = None,
    pending_state: dict = None,
    glare_info: dict = None,
    ablation_flags: dict = None,
) -> dict:
    """Four-state AD-Gate arbiter (Track / Coast / Soft-Relock / Escape) with glare adaptation."""
    ab = ablation_flags or {}
    disable_glare = bool(ab.get('disable_glare_adapt', False))
    disable_soft = bool(ab.get('disable_soft_relock', False))
    disable_escape = bool(ab.get('disable_escape', False))
    fixed_thr_only = bool(ab.get('fixed_threshold_only', False))

    glare_on = (not disable_glare) and bool(glare_info and glare_info.get('glare_active', False))
    both_dead = bool(glare_info and (not glare_info.get('rgb_valid', True)) and (not glare_info.get('ir_valid', True)))

    diag = max(box_diag(prior_box), 20.0)
    p_area = max(box_area(prior_box), 100.0)
    ema_ref = max(float(score_ema), 0.25)
    pend = pending_state if pending_state is not None else {}
    empty_pend = dict(soft_prev_box=None, escape_prev_box=None)

    def feat_cos_of(rank_idx):
        if cand_feat_cos is None:
            return None
        return cand_feat_cos.get(rank_idx)

    # Ablation mode: fixed single-threshold hard gate
    if fixed_thr_only:
        if (not both_dead) and float(raw_score_max) >= float(gate_cfg['u_min_score']):
            return dict(
                branch='U' if mode == 'U' else 'U_relock',
                chosen_box=clip_box_xywh(default_u_box, image_hw),
                reason='fixed_thr_accept',
                chosen_rank=0,
                chosen_score=float(raw_score_max),
                chosen_feat_cos=feat_cos_of(0),
                next_pending=empty_pend,
            )
        return dict(
            branch='H',
            chosen_box=list(prior_box),
            reason='fixed_thr_coast',
            chosen_rank=None,
            chosen_score=float(raw_score_max),
            chosen_feat_cos=feat_cos_of(0),
            next_pending=empty_pend,
        )

    # Enter or remain in Coast immediately when both modalities are blank
    if both_dead:
        return dict(
            branch='H',
            chosen_box=list(prior_box),
            reason='dual_modality_blackout_detected',
            chosen_rank=None,
            chosen_score=float(raw_score_max),
            chosen_feat_cos=feat_cos_of(0),
            next_pending=empty_pend,
        )

    # State 1: Track (mode == 'U')
    if mode == 'U':
        u_dist = box_center_dist(default_u_box, prior_box) / diag
        u_ar = box_area(default_u_box) / p_area
        u_rel = float(raw_score_max) / ema_ref
        fcos0 = feat_cos_of(0)
        u_area_ok = (gate_cfg['u_min_area_ratio'] <= u_ar <= gate_cfg['u_max_area_ratio'])

        # Relax peak threshold under RGB glare/loss when TIR is healthy and motion is smooth
        g_sc = float(gate_cfg.get('glare_score_scale', 0.58))
        g_rel = float(gate_cfg.get('glare_rel_scale', min(g_sc + 0.04, 0.85)))
        if glare_on and u_area_ok and (u_dist <= 0.55 * float(gate_cfg['u_max_jump_diag'])):
            eff_min_score = max(0.11, float(gate_cfg['u_min_score']) * g_sc)
            eff_min_rel = max(0.28, float(gate_cfg['u_min_rel_score']) * g_rel)
        else:
            eff_min_score = float(gate_cfg['u_min_score'])
            eff_min_rel = float(gate_cfg['u_min_rel_score'])

        u_score_ok = (float(raw_score_max) >= eff_min_score) and (u_rel >= eff_min_rel)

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
            rsn = 'u_trusted_glare_adapted' if (glare_on and raw_score_max < gate_cfg['u_min_score']) else 'u_trusted'
            return dict(
                branch='U',
                chosen_box=clip_box_xywh(default_u_box, image_hw),
                reason=rsn,
                chosen_rank=0,
                chosen_score=float(raw_score_max),
                chosen_feat_cos=fcos0,
                next_pending=empty_pend,
            )

        # Local multi-peak candidate rescue
        best_rescue = None
        rescue_thr = float(gate_cfg['rescue_min_score']) * (0.75 if glare_on else 1.0)
        for idx, c in enumerate(candidates):
            if idx == 0:
                continue
            sc = float(c['raw_response'])
            if sc < rescue_thr:
                continue
            cbox = clip_box_xywh(c['box_rgb_xywh'], image_hw)
            cd = box_center_dist(cbox, prior_box) / diag
            car = box_area(cbox) / p_area
            fcos = feat_cos_of(idx)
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
            return dict(
                branch='U_rescue',
                chosen_box=rbox,
                reason=f'candidate_rescue_r{ridx}',
                chosen_rank=ridx,
                chosen_score=rsc,
                chosen_feat_cos=rcos,
                next_pending=empty_pend,
            )

        reasons = []
        if not u_score_ok:
            reasons.append('low_score')
        if not u_area_ok:
            reasons.append('area_anomaly')
        if not u_jump_ok:
            reasons.append('jump_competitor' if has_local_competitor else 'jump_anomaly')
        return dict(
            branch='H',
            chosen_box=list(prior_box),
            reason='enter_H:' + '+'.join(reasons),
            chosen_rank=None,
            chosen_score=float(raw_score_max),
            chosen_feat_cos=fcos0,
            next_pending=empty_pend,
        )

    # States 2/3/4: Coast / Soft-Relock / Escape (mode == 'H')
    pool = [(0, clip_box_xywh(default_u_box, image_hw), float(raw_score_max))]
    for idx, c in enumerate(candidates):
        if idx == 0:
            continue
        pool.append((idx, clip_box_xywh(c['box_rgb_xywh'], image_hw), float(c['raw_response'])))

    # Direct relock
    glare_relock_scale = float(gate_cfg.get('glare_relock_scale', 0.72)) if glare_on else 1.0
    min_sc = max(
        float(gate_cfg['relock_min_score']) * glare_relock_scale,
        float(gate_cfg['relock_min_rel_score']) * glare_relock_scale * ema_ref,
    )
    max_relock_jump = (
        gate_cfg['relock_base_max_jump_diag']
        + gate_cfg['relock_jump_expand_per_step'] * min(coast_k, gate_cfg['max_rollout_steps'])
    )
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
        return dict(
            branch='U_relock',
            chosen_box=rbox,
            reason=f'relock_from_H_r{ridx}',
            chosen_rank=ridx,
            chosen_score=rsc,
            chosen_feat_cos=rcos,
            next_pending=empty_pend,
        )

    next_pend = dict(soft_prev_box=None, escape_prev_box=None)

    # State 3: Soft-Relock (two-frame spatial and latent-feature confirmation)
    if (not disable_soft) and (coast_k >= gate_cfg['soft_relock_min_coast_steps']):
        soft_min_sc = float(gate_cfg['soft_relock_min_score']) * (0.75 if glare_on else 1.0)
        best_soft = None
        for idx, cbox, sc in pool:
            if sc < soft_min_sc:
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
                if sc < max(soft_min_sc + 0.05, 0.25):
                    continue
            jscore = sc + (0.30 * fcos if fcos is not None else 0.0) - 0.20 * cd
            if best_soft is None or jscore > best_soft[0]:
                best_soft = (jscore, idx, list(cbox), sc, fcos)

        if best_soft is not None:
            _, sidx, sbox, ssc, scos = best_soft
            prev_s = pend.get('soft_prev_box')
            if prev_s is not None and (box_center_dist(sbox, prev_s) / diag) <= gate_cfg['soft_relock_pair_max_dist_diag']:
                blended = blend_box_scale(sbox, prior_box, gate_cfg['soft_relock_scale_keep'], image_hw)
                return dict(
                    branch='U_soft_relock',
                    chosen_box=blended,
                    reason=f'soft_relock_r{sidx}',
                    chosen_rank=sidx,
                    chosen_score=ssc,
                    chosen_feat_cos=scos,
                    next_pending=empty_pend,
                )
            next_pend['soft_prev_box'] = sbox

    # State 4: Escape (two-frame anti-deadlock escape after extended coasting)
    if (not disable_escape) and (coast_k >= gate_cfg['escape_min_coast_steps']):
        best_esc = None
        for idx, cbox, sc in pool:
            thr = (
                gate_cfg['escape_border_min_score']
                if is_near_border(cbox, image_hw)
                else gate_cfg['escape_min_score']
            )
            if glare_on:
                thr *= 0.78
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
                return dict(
                    branch='U_escape',
                    chosen_box=ebox,
                    reason=f'escape_deadlock_r{eidx}',
                    chosen_rank=eidx,
                    chosen_score=esc_sc,
                    chosen_feat_cos=ecos,
                    next_pending=empty_pend,
                )
            next_pend['escape_prev_box'] = ebox

    return dict(
        branch='H',
        chosen_box=list(prior_box),
        reason=f'coast_H_step{coast_k}',
        chosen_rank=None,
        chosen_score=float(raw_score_max),
        chosen_feat_cos=feat_cos_of(0),
        next_pending=next_pend,
    )
