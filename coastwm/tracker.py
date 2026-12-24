"""Online RGB-T tracking engine coupling LightFC-X, CoastWMModel, and AD-Gate."""

import json
from pathlib import Path
import time

import numpy as np

from . import background as bg_mod
from . import candidates as cand_mod
from .baselines import KalmanStateTracker, predict_cv_from_short_history, scale_gate_cfg
from .checkpoint import fingerprint_module, load_weights_into_model
from .common import require
from .degradation import apply_outage_degradation, is_periodic_nuc_frame
from .frontend import LightFCObservation
from .gate import (
    box_area,
    box_center_dist,
    box_diag,
    clip_box_xywh,
    cosine_sim,
    decide_ad_gate,
    extend_rollout_box,
    inspect_frame_modalities_and_glare,
    sample_box_feature,
    state_to_clipped_box,
)
from .geometry import CropSpec
from .history import OnlineShortHistoryBuffer
from .models.world_model import CoastWMModel
from .state import StateOwner, TrackingState, tree_fingerprint


VARIANT_SPECS = {
    'coastwm': dict(label='CoastWM (On-Demand, 17.69M)', prior='wm', lazy=True),
    'coastwm_dense': dict(label='CoastWM (Dense Per-Frame, 17.69M)', prior='wm', lazy=False),
    'lightfcx': dict(label='LightFC-X (Base, 9.56M)', prior='hold', lazy=False),
    'freeze_expand': dict(label='Freeze + Expand (9.56M)', prior='freeze', lazy=False),
    'kalman_gated': dict(label='KF + AD-Gate (9.56M)', prior='kalman', lazy=False),
    'cv_gated': dict(label='CV + AD-Gate (9.56M)', prior='cv', lazy=False),
    'coastwm_no_glare': dict(label='CoastWM w/o Glare-Adapt', prior='wm', lazy=True, ab=dict(disable_glare_adapt=True)),
    'coastwm_no_soft': dict(label='CoastWM w/o Soft-Relock', prior='wm', lazy=True, ab=dict(disable_soft_relock=True)),
    'coastwm_no_escape': dict(label='CoastWM w/o Escape', prior='wm', lazy=True, ab=dict(disable_escape=True)),
    'coastwm_fixed_thr': dict(label='CoastWM + Fixed-Threshold Gate', prior='wm', lazy=True, ab=dict(fixed_threshold_only=True)),
    'coastwm_thr_m10': dict(label='CoastWM (Thresholds -10%)', prior='wm', lazy=True, thr_scale=0.90),
    'coastwm_thr_p10': dict(label='CoastWM (Thresholds +10%)', prior='wm', lazy=True, thr_scale=1.10),
    'coastwm_k2': dict(label='CoastWM (History K=2)', prior='wm', lazy=True, hist_len=2),
    'coastwm_k4': dict(label='CoastWM (History K=4)', prior='wm', lazy=True, hist_len=4),
    'coastwm_k8': dict(label='CoastWM (History K=8)', prior='wm', lazy=True, hist_len=8),
    'coastwm_h5': dict(label='CoastWM (Horizon H=5)', prior='wm', lazy=True, horizon=5),
    'coastwm_h10': dict(label='CoastWM (Horizon H=10)', prior='wm', lazy=True, horizon=10),
    'coastwm_do_flow0': dict(label='CoastWM do(Flow=0)', prior='wm', lazy=True, intervention='zero_flow'),
    'coastwm_do_point0': dict(label='CoastWM do(Pointmap=0)', prior='wm', lazy=True, intervention='zero_pointmap'),
}


def enforce_deterministic_cuda(torch_mod):
    if torch_mod.cuda.is_available():
        torch_mod.backends.cudnn.benchmark = False
        torch_mod.backends.cudnn.deterministic = True
        torch_mod.backends.cuda.matmul.allow_tf32 = False
        torch_mod.backends.cudnn.allow_tf32 = False


def check_fast_pass_u(default_u_box, prior_box, raw_score, score_ema, gate_cfg, glare_info, ab_flags) -> bool:
    """Return True when the frame is clearly reliable and can skip world-model rollout."""
    if ab_flags and ab_flags.get('fixed_threshold_only', False):
        return False
    if glare_info and (not glare_info['rgb_valid']) and (not glare_info['ir_valid']):
        return False

    diag = max(box_diag(prior_box), 20.0)
    p_area = max(box_area(prior_box), 100.0)
    ema_ref = max(float(score_ema), 0.25)

    u_dist = box_center_dist(default_u_box, prior_box) / diag
    u_ar = box_area(default_u_box) / p_area
    u_rel = float(raw_score) / ema_ref

    u_area_ok = gate_cfg['u_min_area_ratio'] <= u_ar <= gate_cfg['u_max_area_ratio']
    u_jump_tight = u_dist <= 0.85 * float(gate_cfg['u_max_jump_diag'])

    glare_on = (
        (not (ab_flags and ab_flags.get('disable_glare_adapt', False)))
        and bool(glare_info and glare_info.get('glare_active', False))
    )
    g_sc = float(gate_cfg.get('glare_score_scale', 0.58))
    if glare_on and u_area_ok and (u_dist <= 0.50 * float(gate_cfg['u_max_jump_diag'])):
        min_sc = max(0.12, float(gate_cfg['u_min_score']) * min(g_sc + 0.04, 0.85))
        min_rel = max(0.32, float(gate_cfg['u_min_rel_score']) * min(g_sc + 0.07, 0.88))
    else:
        min_sc = float(gate_cfg['u_min_score']) * 1.05
        min_rel = max(float(gate_cfg['u_min_rel_score']) * 1.05, 0.68)

    return bool(u_area_ok and u_jump_tight and (raw_score >= min_sc) and (u_rel >= min_rel))


def default_config_dir() -> Path:
    return Path(__file__).resolve().parents[1] / 'configs'


class CoastWMTracker:
    """Decoupled RGB-T tracker with frozen LightFC-X observer, CoastWMModel, and AD-Gate."""

    def __init__(
        self,
        base_ckpt,
        wm_ckpt=None,
        model_config=None,
        normalization=None,
        gate_config=None,
        lightfcx_source=None,
        wm_variant: str = 'chain',
        device: str = 'cuda',
        short_min_k: int = 2,
        reset_coast_k: int = 5,
    ):
        import torch

        self.torch = torch
        self.device = torch.device(device if (device != 'cuda' or torch.cuda.is_available()) else 'cpu')
        self.short_min_k = int(short_min_k)
        self.reset_coast_k = int(reset_coast_k)
        self._fp16_fallback_warned = False

        cfg_dir = default_config_dir()
        model_cfg_path = Path(model_config) if model_config else (cfg_dir / 'model_config.json')
        norm_path = Path(normalization) if normalization else (cfg_dir / 'normalization.json')
        gate_path = Path(gate_config) if gate_config else (cfg_dir / 'gate_config.json')

        self.model_cfg = json.loads(model_cfg_path.read_text(encoding='utf-8'))
        self.norm = json.loads(norm_path.read_text(encoding='utf-8'))
        gate_raw = json.loads(gate_path.read_text(encoding='utf-8'))
        self.gate_cfg = dict(gate_raw['selected_gate_cfg']) if 'selected_gate_cfg' in gate_raw else dict(gate_raw)

        self.f_mean = np.asarray(self.norm['feature_mean'], dtype=np.float32)[:, None, None]
        self.f_std = np.asarray(self.norm['feature_std'], dtype=np.float32)[:, None, None]

        self.frontend = LightFCObservation(weights=base_ckpt, source=lightfcx_source, device=str(self.device))
        self.frontend_fp = fingerprint_module(self.frontend.network)

        self.wm_chain = None
        self.wm_fp = None
        if wm_ckpt is not None:
            head_ref = self.frontend.network.head
            hann_ref = self.frontend.output_window.detach().clone().contiguous()
            model = CoastWMModel(self.model_cfg, self.norm, wm_variant, head_ref, hann_ref).to(self.device)
            load_weights_into_model(model, wm_ckpt, device=str(self.device))
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.wm_chain = model
            self.wm_fp = fingerprint_module(model)

    def verify_frozen(self):
        require(fingerprint_module(self.frontend.network) == self.frontend_fp, 'Frontend weights changed')
        if self.wm_chain is not None:
            require(
                (not self.wm_chain.training) and (fingerprint_module(self.wm_chain) == self.wm_fp),
                'World model frozen state changed',
            )

    def rollout_world_model(
        self,
        history: OnlineShortHistoryBuffer,
        use_fp16: bool = True,
        intervention: str = None,
        export_internals: bool = False,
    ):
        require(self.wm_chain is not None, 'World model checkpoint is required for CoastWM variants')
        torch = self.torch
        wm_in_np = history.assemble_wm_inputs(self.norm)
        wm_in = {k: torch.as_tensor(v, device=self.device) for k, v in wm_in_np.items()}
        kwargs = dict(intervention=intervention, state_grad_scale=0.0, with_spatial=False)

        def _autocast_ctx():
            if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
                return torch.amp.autocast('cuda', dtype=torch.float16)
            return torch.cuda.amp.autocast(dtype=torch.float16)

        with torch.no_grad():
            if use_fp16 and (self.device.type == 'cuda') and (not self._fp16_fallback_warned):
                try:
                    with _autocast_ctx():
                        out = self.wm_chain(wm_in, **kwargs)
                except RuntimeError as exc:
                    self._fp16_fallback_warned = True
                    print(f'[FP16 fallback] Switching to FP32 rollout ({exc})', flush=True)
                    out = self.wm_chain(wm_in, **kwargs)
            else:
                out = self.wm_chain(wm_in, **kwargs)

            pred_states = out['means'][0].detach().float().cpu().numpy()
            pred_future = out['future'][0].detach().float().cpu().numpy()
            spatial_pack = None
            if export_internals:
                spatial_pack = {}
                for sk in ('flow', 'pointmap', 'logits', 'current_logits', 'located'):
                    if sk in out and out[sk] is not None:
                        spatial_pack[sk] = out[sk][0].detach().float().cpu().numpy()

        boxes = [state_to_clipped_box(pred_states[k], history.image_hw) for k in range(len(pred_states))]
        ref_slot = history.slots[-1]
        ref_meta = dict(origin_xy=list(ref_slot['crop_origin']), side=int(ref_slot['crop_side']))
        return pred_states, boxes, pred_future, ref_meta, spatial_pack

    def track_sequence(
        self,
        seq,
        variant: str = 'coastwm',
        degradation_mode: str = None,
        deg_range=None,
        max_frames: int = 0,
        nuc_period: int = 60,
        nuc_duration: int = 8,
        nuc_start: int = 30,
        use_fp16: bool = True,
        dump_internals_dir: Path = None,
        return_candidates: bool = False,
    ) -> dict:
        """Run closed-loop tracking on an RGB-T sequence implementing (len, hw, initial_box, frame(t))."""
        require(variant in VARIANT_SPECS, f'Unknown variant: {variant}')
        torch = self.torch
        enforce_deterministic_cuda(torch)

        vspec = VARIANT_SPECS[variant]
        prior_type = vspec['prior']
        is_wm = prior_type == 'wm'
        is_freeze = prior_type == 'freeze'
        lazy_wm = bool(vspec.get('lazy', True)) and is_wm
        ab_flags = vspec.get('ab', {})
        hist_len = int(vspec.get('hist_len', 8))
        neural_horizon = int(vspec.get('horizon', 10))
        intervention = vspec.get('intervention', None)
        gate_cfg = scale_gate_cfg(self.gate_cfg, vspec['thr_scale']) if 'thr_scale' in vspec else dict(self.gate_cfg)

        n_frames = min(len(seq), int(max_frames)) if max_frames and int(max_frames) > 0 else len(seq)
        hw = seq.hw

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        wall_start = time.perf_counter()

        _, f0_img = seq.frame(0)
        init_box = clip_box_xywh(seq.initial_box, hw)
        template, _ = self.frontend.initialize(f0_img, init_box)
        tpl_fp = tree_fingerprint(template)
        owner = StateOwner(
            TrackingState(
                0,
                'posterior',
                tuple(init_box),
                hw,
                template,
                tpl_fp,
                history=[{'time': 0, 'source': 'initialization_box'}],
            )
        )

        history = OnlineShortHistoryBuffer(hw, history_length=hist_len)
        history.push_init(init_box)

        kf = KalmanStateTracker(hw) if prior_type == 'kalman' else None
        if kf is not None:
            kf.init_box(init_box)

        recent_rgb_ring = {0: f0_img[:, :, :3].copy()}
        recent_box_ring = {0: list(init_box)}
        last_healthy_ir = f0_img[:, :, 3:6].copy()

        prev_committed = list(owner.state.box_xywh)
        s_factor_base = float(self.frontend.cfg.TEST.SEARCH_FACTOR)
        s_size = int(self.frontend.cfg.TEST.SEARCH_SIZE)

        mode = 'U'
        coast_k = 0
        score_ema = 0.55
        score_ema_inited = False
        pending_state = dict(soft_prev_box=None, escape_prev_box=None)
        plan_states = plan_future_z = plan_ref_meta = None

        h_frames_count = 0
        wm_calls = 0
        glare_frames = 0
        dumped_once = False

        committed_boxes = [list(owner.state.box_xywh)]
        branches_out = ['init']
        candidates_per_frame = [[]] if return_candidates else None

        deg_lo = int(deg_range[0]) if deg_range is not None else -1
        deg_hi = int(deg_range[1]) if deg_range is not None else -2

        def backfill_lazy_bg_if_needed():
            for sl in history.slots:
                if sl.get('_lazy_bg_pending', False):
                    t_cur = sl['time']
                    t_prev = t_cur - 1
                    if t_prev in recent_rgb_ring and t_cur in recent_rgb_ring:
                        bg_est = bg_mod.estimate(
                            recent_rgb_ring[t_prev],
                            recent_rgb_ring[t_cur],
                            recent_box_ring[t_prev],
                            recent_box_ring[t_cur],
                        )
                        if bg_est.get('valid'):
                            sl['background'] = np.asarray(bg_est['condition'], dtype=np.float32)
                    sl['_lazy_bg_pending'] = False

        for t in range(1, n_frames):
            _, raw_img = seq.frame(t)
            if degradation_mode in ('nuc_blank', 'nuc_hold', 'periodic_nuc_both'):
                norm_mode = 'nuc_blank' if degradation_mode == 'periodic_nuc_both' else degradation_mode
                is_deg = is_periodic_nuc_frame(t, period=nuc_period, duration=nuc_duration, start_offset=nuc_start)
                ft_img = apply_outage_degradation(raw_img, norm_mode, is_deg, last_healthy_ir=last_healthy_ir)
                if not is_deg:
                    last_healthy_ir = raw_img[:, :, 3:6].copy()
            else:
                is_deg = (deg_range is not None) and (deg_lo <= t <= deg_hi)
                ft_img = apply_outage_degradation(raw_img, degradation_mode, is_deg, last_healthy_ir=last_healthy_ir)

            glare_info = inspect_frame_modalities_and_glare(ft_img, prev_committed)
            if glare_info['glare_active']:
                glare_frames += 1

            if prior_type == 'hold':
                s_factor = s_factor_base
                prior_box = list(prev_committed)
            elif is_freeze:
                prior_box = list(prev_committed)
                s_factor = (
                    min(
                        s_factor_base + gate_cfg['coast_search_expand_per_step'] * (coast_k + 1),
                        gate_cfg['coast_search_max_factor'],
                    )
                    if mode == 'H'
                    else s_factor_base
                )
            elif mode == 'H' and plan_states is not None:
                prior_box = extend_rollout_box(plan_states, coast_k, hw, gate_cfg, neural_horizon=neural_horizon)
                s_factor = min(
                    s_factor_base + gate_cfg['coast_search_expand_per_step'] * (coast_k + 1),
                    gate_cfg['coast_search_max_factor'],
                )
            else:
                s_factor = s_factor_base
                if is_wm:
                    if lazy_wm:
                        prior_box = list(prev_committed)
                    else:
                        if not history.ready_for_wm(min_k=min(self.short_min_k, hist_len)):
                            st_h = history.predict_hold_state()
                            plan_states = np.repeat(st_h[None, :], 10, axis=0)
                            prior_box = history.predict_hold_box()
                            plan_future_z = plan_ref_meta = None
                        else:
                            plan_states, plan_boxes, plan_future_z, plan_ref_meta, _ = self.rollout_world_model(
                                history, use_fp16=use_fp16, intervention=intervention
                            )
                            wm_calls += 1
                            prior_box = list(plan_boxes[0])
                elif prior_type == 'kalman':
                    plan_states = kf.predict_rollout_states(horizon=10)
                    prior_box = state_to_clipped_box(plan_states[0], hw)
                    plan_future_z = plan_ref_meta = None
                elif prior_type == 'cv':
                    plan_states = predict_cv_from_short_history(history, horizon=10)
                    prior_box = state_to_clipped_box(plan_states[0], hw)
                    plan_future_z = plan_ref_meta = None

            prior_state = owner.state.clone()
            prior_state.time = t
            prior_state.phase = 'prior'
            prior_state.box_xywh = tuple(prior_box)
            prior_state.transition = f'{variant}_{mode}'
            window = CropSpec.make(prior_state.box_xywh, hw, s_factor, s_size)

            obs = self.frontend.observe(ft_img, prior_state.template, window, t)
            branches = owner.propose(prior_state, obs)
            default_u_box = [float(v) for v in branches['U'].box_xywh]
            raw_score = float(obs['raw_score_max'])

            frame_cands = []
            if return_candidates:
                cands_vis = cand_mod.extract(obs['artifacts'], window.metadata())
                frame_cands = [
                    dict(
                        rank=int(c['rank']),
                        box_rgb_xywh=clip_box_xywh(c['box_unclipped_rgb_xywh'], hw),
                        raw_response=float(c['raw_response']),
                    )
                    for c in cands_vis
                ]

            if prior_type == 'hold':
                chosen_box = clip_box_xywh(default_u_box, hw)
                branch_lbl = 'U'
            elif is_freeze:
                both_off = (not glare_info['rgb_valid']) and (not glare_info['ir_valid'])
                u_thr = float(gate_cfg['u_min_score'])
                relock_thr = float(gate_cfg['relock_min_score'])
                if mode == 'U':
                    if both_off or (raw_score < u_thr):
                        mode = 'H'
                        coast_k = 1
                        h_frames_count += 1
                        chosen_box = list(prev_committed)
                        branch_lbl = 'H'
                    else:
                        chosen_box = clip_box_xywh(default_u_box, hw)
                        branch_lbl = 'U'
                else:
                    if (not both_off) and (raw_score >= relock_thr):
                        mode = 'U'
                        coast_k = 0
                        chosen_box = clip_box_xywh(default_u_box, hw)
                        branch_lbl = 'U_relock'
                    else:
                        coast_k += 1
                        h_frames_count += 1
                        chosen_box = list(prev_committed)
                        branch_lbl = 'H'
            else:
                min_k_req = min(self.short_min_k, hist_len)
                warmup_ready = history.ready_for_wm(min_k=min_k_req)

                if (
                    (mode == 'U')
                    and lazy_wm
                    and warmup_ready
                    and check_fast_pass_u(
                        default_u_box, prior_box, raw_score, score_ema, gate_cfg, glare_info, ab_flags
                    )
                ):
                    dec = dict(
                        branch='U',
                        chosen_box=clip_box_xywh(default_u_box, hw),
                        reason='u_fast_pass_ondemand',
                        chosen_rank=0,
                        chosen_score=raw_score,
                        chosen_feat_cos=None,
                        next_pending=dict(soft_prev_box=None, escape_prev_box=None),
                    )
                else:
                    if (mode == 'U') and lazy_wm and warmup_ready:
                        backfill_lazy_bg_if_needed()
                        want_dump = (
                            (dump_internals_dir is not None)
                            and (not dumped_once)
                            and (not glare_info['rgb_valid'])
                            and (not glare_info['ir_valid'])
                        )
                        plan_states, plan_boxes, plan_future_z, plan_ref_meta, sp_pack = self.rollout_world_model(
                            history,
                            use_fp16=use_fp16,
                            intervention=intervention,
                            export_internals=want_dump,
                        )
                        wm_calls += 1
                        prior_box = list(plan_boxes[0])
                        if want_dump and sp_pack is not None:
                            dump_dir = Path(dump_internals_dir)
                            dump_dir.mkdir(parents=True, exist_ok=True)
                            seq_name = getattr(seq, 'name', 'sequence')
                            np.savez_compressed(
                                dump_dir / f'{seq_name}_t{t:03d}_internals.npz',
                                frame_idx=t,
                                prior_box=np.asarray(prior_box, dtype=np.float32),
                                plan_states=plan_states,
                                future_z=plan_future_z,
                                ref_origin=np.asarray(plan_ref_meta['origin_xy'], dtype=np.float32),
                                ref_side=np.int32(plan_ref_meta['side']),
                                **sp_pack,
                            )
                            dumped_once = True

                    cands_raw = cand_mod.extract(obs['artifacts'], window.metadata())
                    slim_cands = [
                        dict(
                            rank=int(c['rank']),
                            box_rgb_xywh=[float(v) for v in c['box_unclipped_rgb_xywh']],
                            raw_response=float(c['raw_response']),
                            hann_response=float(c['hann_response']),
                        )
                        for c in cands_raw
                    ]

                    cand_feat_cos = None
                    if plan_future_z is not None and plan_ref_meta is not None:
                        f_obs = np.asarray(obs['artifacts']['fusion_pre_head'], dtype=np.float32)
                        if f_obs.shape == (1, 416, 16, 16):
                            f_obs = f_obs[0]
                        f_obs_norm = (f_obs - self.f_mean) / self.f_std
                        h_idx = min(coast_k, min(neural_horizon, len(plan_future_z)) - 1) if mode == 'H' else 0
                        wm_vec = sample_box_feature(
                            plan_future_z[h_idx],
                            prior_box,
                            plan_ref_meta['origin_xy'],
                            plan_ref_meta['side'],
                        )
                        wmeta = window.metadata()
                        cand_feat_cos = {}
                        for c in slim_cands:
                            cvec = sample_box_feature(f_obs_norm, c['box_rgb_xywh'], wmeta['origin_xy'], wmeta['side'])
                            cand_feat_cos[c['rank']] = cosine_sim(wm_vec, cvec)

                    if not warmup_ready:
                        dec = dict(
                            branch='U',
                            chosen_box=clip_box_xywh(default_u_box, hw),
                            reason='warmup_U',
                            chosen_rank=0,
                            chosen_score=raw_score,
                            chosen_feat_cos=None,
                            next_pending=dict(soft_prev_box=None, escape_prev_box=None),
                        )
                    else:
                        dec = decide_ad_gate(
                            mode=mode,
                            coast_k=coast_k,
                            prior_box=prior_box,
                            default_u_box=default_u_box,
                            raw_score_max=raw_score,
                            candidates=slim_cands,
                            score_ema=score_ema,
                            gate_cfg=gate_cfg,
                            image_hw=hw,
                            cand_feat_cos=cand_feat_cos,
                            pending_state=pending_state,
                            glare_info=glare_info,
                            ablation_flags=ab_flags,
                        )

                pending_state = dec['next_pending']
                branch_lbl = dec['branch']
                chosen_box = dec['chosen_box']

                if branch_lbl == 'H':
                    mode = 'H'
                    coast_k += 1
                    h_frames_count += 1
                    if kf is not None:
                        kf.step_predict()
                else:
                    was_h = mode == 'H'
                    prev_coast_k = coast_k
                    mode = 'U'
                    coast_k = 0
                    if branch_lbl in ('U', 'U_rescue', 'U_relock'):
                        if not score_ema_inited:
                            score_ema = float(dec['chosen_score'])
                            score_ema_inited = True
                        else:
                            alpha = float(gate_cfg['score_ema_alpha'])
                            score_ema = (1.0 - alpha) * score_ema + alpha * float(dec['chosen_score'])

                    if kf is not None:
                        kf.step_predict()
                        kf.update_box(chosen_box, after_gap=(was_h and prev_coast_k >= self.reset_coast_k))

                    do_reset_short = bool(was_h and prev_coast_k >= self.reset_coast_k)
                    cur_rgb = ft_img[:, :, :3].copy()
                    recent_rgb_ring[t] = cur_rgb
                    recent_box_ring[t] = list(chosen_box)
                    for old_t in [k for k in recent_rgb_ring if k < t - (hist_len + 2)]:
                        recent_rgb_ring.pop(old_t, None)
                        recent_box_ring.pop(old_t, None)

                    if is_wm and (not lazy_wm) and (not was_h) and ((t - 1) in recent_rgb_ring):
                        bg_est = bg_mod.estimate(recent_rgb_ring[t - 1], cur_rgb, prev_committed, chosen_box)
                        lazy_pending = False
                    else:
                        bg_est = dict(valid=False, condition=[0.0] * 9)
                        lazy_pending = bool(is_wm and lazy_wm and (not was_h))

                    history.push_step(
                        time_idx=t,
                        committed_box=chosen_box,
                        fusion_pre_head=obs['artifacts']['fusion_pre_head'],
                        padding_mask=obs['artifacts']['padding_mask'],
                        search_meta=window.metadata(),
                        bg_estimate=bg_est,
                        after_gap=was_h,
                        reset_short=do_reset_short,
                        modality_valid=glare_info['modality_valid'],
                    )
                    if lazy_pending:
                        history.slots[-1]['_lazy_bg_pending'] = True

            committed_state = branches['U' if branch_lbl != 'H' else 'H'].clone()
            committed_state.box_xywh = tuple(chosen_box)
            owner.commit(committed_state)
            committed_box_rgb_xywh = [round(float(v), 3) for v in owner.state.box_xywh]
            prev_committed = list(committed_box_rgb_xywh)

            committed_boxes.append(committed_box_rgb_xywh)
            branches_out.append(branch_lbl)
            if return_candidates:
                candidates_per_frame.append(frame_cands)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        wall_sec = time.perf_counter() - wall_start
        self.verify_frozen()

        denom = max(n_frames - 1, 1)
        stats = dict(
            variant=variant,
            frames=int(n_frames),
            wall_seconds=round(float(wall_sec), 4),
            fps=round(float(denom / max(wall_sec, 1e-6)), 2),
            wm_calls=int(wm_calls),
            wm_call_rate_pct=round(100.0 * wm_calls / denom, 2),
            h_frames=int(h_frames_count),
            coast_ratio_pct=round(100.0 * h_frames_count / denom, 2),
            glare_frames=int(glare_frames),
        )
        out = dict(
            committed_boxes_rgb_xywh=committed_boxes,
            branches=branches_out,
            stats=stats,
        )
        if return_candidates:
            out['candidates_per_frame'] = candidates_per_frame
        return out
