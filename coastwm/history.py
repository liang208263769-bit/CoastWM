"""Online variable short-history observation buffer (K in {1..8})."""

import numpy as np

from .gate_utils import box_to_state, mask16, require, token_positions


class OnlineShortHistoryBuffer:
    """Maintains up to K recent visual/state slots with right-aligned left padding."""

    def __init__(self, image_hw, history_length=8):
        self.image_hw = tuple(int(v) for v in image_hw)
        self.history_length = int(history_length)
        self.slots = []

    def ready_for_wm(self, min_k=2):
        return (
            len(self.slots) >= int(min_k)
            and bool(self.slots[-1]['feature_valid'])
            and bool(self.slots[-1]['token_valid'].any())
        )

    def push_init(self, initial_box):
        require(len(self.slots) == 0, 'History buffer already initialized')
        st = box_to_state(initial_box, self.image_hw)
        self.slots.append(
            dict(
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
            )
        )

    def push_step(
        self,
        time_idx,
        committed_box,
        fusion_pre_head,
        padding_mask,
        search_meta,
        bg_estimate,
        after_gap=False,
        reset_short=False,
        modality_valid=(True, True),
    ):
        require(len(self.slots) > 0 and time_idx > self.slots[-1]['time'], 'Frame index must increase monotonically')
        prev_state = self.slots[-1]['state']
        st = box_to_state(committed_box, self.image_hw)
        f = np.asarray(fusion_pre_head, dtype=np.float32)
        if f.shape == (1, 416, 16, 16):
            f = f[0]
        require(f.shape == (416, 16, 16) and np.isfinite(f).all(), 'Invalid fusion feature tensor')
        tv = mask16(padding_mask)
        bg = np.asarray(
            bg_estimate['condition'] if (not after_gap and bg_estimate.get('valid')) else [0.0] * 9,
            dtype=np.float32,
        )
        s_delta = np.zeros(4, dtype=np.float32) if after_gap else (st - prev_state).astype(np.float32)
        entry = dict(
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
        )
        if reset_short:
            self.slots = [entry]
        else:
            self.slots.append(entry)
            if len(self.slots) > self.history_length:
                self.slots = self.slots[-self.history_length :]

    def predict_hold_state(self):
        return self.slots[-1]['state'].copy()

    def predict_hold_box(self):
        return list(self.slots[-1]['committed_box'])

    def assemble_wm_inputs(self, norm):
        """Pack K in {1..8} history slots into right-aligned normalized tensors."""
        require(
            len(self.slots) >= 1 and self.slots[-1]['feature_valid'] and bool(self.slots[-1]['token_valid'].any()),
            'Latest history slot has no valid visual tokens',
        )
        L = self.history_length
        active = self.slots[-L:]
        k = len(active)
        pad_n = L - k
        first_state = active[0]['state']

        f_mean = np.asarray(norm['feature_mean'], dtype=np.float32)[None, :, None, None]
        f_std = np.asarray(norm['feature_std'], dtype=np.float32)[None, :, None, None]
        c_mean = np.asarray(norm['condition_mean'], dtype=np.float32)[None, :]
        c_std = np.asarray(norm['condition_std'], dtype=np.float32)[None, :]

        raw_fusion = np.zeros((L, 416, 16, 16), dtype=np.float32)
        t_valid = np.zeros((L, 16, 16), dtype=bool)
        f_valid = np.zeros((L,), dtype=bool)
        states = np.repeat(first_state[None, :], L, axis=0).astype(np.float32)
        deltas = np.zeros((L, 4), dtype=np.float32)
        bgs = np.zeros((L, 9), dtype=np.float32)
        m_valid = np.zeros((L, 2), dtype=np.float32)
        d_steps = np.zeros((L, 1), dtype=np.float32)
        c_origins = np.zeros((L, 2), dtype=np.float32)
        c_sides = np.zeros((L,), dtype=np.float32)
        t_offsets = np.full((L,), -1.0, dtype=np.float32)

        for i, s in enumerate(active):
            idx = pad_n + i
            raw_fusion[idx] = s['fusion']
            t_valid[idx] = s['token_valid']
            f_valid[idx] = bool(s['feature_valid'])
            states[idx] = s['state']
            deltas[idx] = s['state_delta']
            bgs[idx] = s['background']
            m_valid[idx] = s['modality_valid'].astype(np.float32)
            d_steps[idx, 0] = float(s['delta_steps'])
            c_origins[idx] = np.asarray(s['crop_origin'], dtype=np.float32)
            c_sides[idx] = float(s['crop_side'])
            t_offsets[idx] = float(idx - (L - 1)) / float(L - 1)

        eff_valid = t_valid & f_valid[:, None, None]
        norm_fusion = np.where(eff_valid[:, None], (raw_fusion - f_mean) / f_std, np.float32(0.0)).astype(np.float32)
        fv_col = f_valid.astype(np.float32)[:, None]
        raw_cond = np.concatenate([states, deltas, bgs, m_valid, fv_col, d_steps], axis=-1).astype(np.float32)
        norm_cond = ((raw_cond - c_mean) / c_std).astype(np.float32)

        hw_arr = np.asarray(self.image_hw, dtype=np.float32)
        tok_pos = token_positions(c_origins[None], c_sides[None], hw_arr[None])
        ref_pos = tok_pos[:, -1].copy()
        crop_scale = (c_sides[:, None] / hw_arr[None, ::-1]).astype(np.float32)[None]

        return dict(
            feature_valid=f_valid[None],
            token_positions=tok_pos,
            reference_positions=ref_pos,
            conditions=norm_cond[None],
            origin=states[-1][None].copy(),
            time_offsets=t_offsets[None],
            crop_scale=crop_scale,
            fusion=norm_fusion[None],
            token_valid=eff_valid[None],
        )
