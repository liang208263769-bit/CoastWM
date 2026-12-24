"""CoastWM world model with variable short-history prefix masking (K=1..8) and batched spatial decode."""

import torch

from .target_wm import TargetWM


class CoastWMModel(TargetWM):
    """CoastWM world model with prefix-masked history encoding and vectorized head decode."""

    def encode_history(self, x):
        b, l, c, h, w = x['fusion'].shape
        assert l == 8 and (c, h, w) == (416, 16, 16)
        fv = x['feature_valid']
        valid = x['token_valid'] & fv[..., None, None]
        assert bool(valid[:, -1].flatten(1).any(1).all()), 'Current reference frame must contain valid tokens'

        feature = self.spatial(x['fusion'].reshape(b * l, c, h, w)).reshape(b, l, self.width, h, w)
        pooled = (feature * valid[:, :, None]).sum((-2, -1)) / valid.sum((-2, -1)).clamp_min(1)[:, :, None]
        conditions = self.condition(x['conditions'])

        # Gated GRU updates keep padded left-prefix slots invariant across K in {1..8}.
        gru_in = torch.cat([pooled, conditions], -1)
        h_state = gru_in.new_zeros((b, self.width))
        for s in range(l):
            _, step_h = self.history_gru(gru_in[:, s:s + 1], h_state[None])
            h_state = torch.where(fv[:, s:s + 1], step_h[0], h_state)
        hidden = h_state

        time = x['time_offsets'][..., None, None, None].expand(-1, -1, 16, 16, 1)
        scale = x['crop_scale'][:, :, None, None, :].expand(-1, -1, 16, 16, -1)
        position = self.position(torch.cat([x['token_positions'], time, scale], -1))
        spatial = (feature.permute(0, 1, 3, 4, 2) + position).reshape(b, l * 256, self.width)
        memory = torch.cat([spatial, conditions], 1)
        mask = torch.cat([~valid.reshape(b, l * 256), ~fv], 1)
        base = (
            feature[:, -1].flatten(2).transpose(1, 2)
            + position[:, -1].reshape(b, 256, self.width)
            + hidden[:, None]
            + self.query
        )
        temporal = self.time_embedding.weight[None, :, None, :]
        q = (base[:, None] + temporal).reshape(b, self.horizon * 256, self.width)
        return q, memory, mask, feature[:, -1], valid[:, -1], temporal

    def spatial_decode(self, inputs, geometry, future):
        """Batched call to the frozen LightFC-X localization head."""
        b, h = future.shape[:2]
        raw = geometry['current_raw'][:, None] + torch.where(
            geometry['delta_valid'][:, None, None],
            (future - inputs['fusion'][:, -1, None]) * self.feature_std,
            torch.zeros_like(future),
        )
        flat = raw.reshape(b * h, 416, 16, 16)
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=self.head_tf32):
            out = self.localization_head(flat)
            response = self.head_hann * out['score_map']
            bbox = self.localization_head.cal_bbox(response, out['size_map'], out['offset_map']).reshape(b * h, 4)
        return dict(
            score_map=out['score_map'].reshape(b, h, *out['score_map'].shape[1:]),
            size_map=out['size_map'].reshape(b, h, *out['size_map'].shape[1:]),
            offset_map=out['offset_map'].reshape(b, h, *out['offset_map'].shape[1:]),
            response_hann=response.reshape(b, h, *response.shape[1:]),
            bbox_crop_normalized=bbox.reshape(b, h, 4),
            raw_head_feature=raw,
            hann=self.head_hann,
        )
