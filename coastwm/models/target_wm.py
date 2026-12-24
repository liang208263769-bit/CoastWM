"""Target-centric world model with differential template readout."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .segment_model import INPUT_KEYS, SegmentModel, splat


class GradScale(torch.autograd.Function):
    """Identity in forward pass; scales backward gradients by `s`."""

    @staticmethod
    def forward(ctx, x, s):
        ctx.s = float(s)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


class TargetWM(SegmentModel):
    """Three-stage C -> F -> P -> Z world model with differential template readout."""

    def __init__(self, c, norm, variant, head, hann):
        super().__init__(c, norm, variant, head, hann)
        del self.state_projection, self.state_readout
        d = self.width
        self.ro_token = nn.Conv2d(416, d, 1)
        self.ro_pos = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.ro_template = nn.Linear(416, d)
        self.ro_key = nn.Linear(d, d)
        self.ro_prior = nn.Linear(d, 1)
        self.ro_log_temperature = nn.Parameter(torch.zeros(()))
        self.ro_history = nn.Sequential(
            nn.Linear(7 * 4 + 8 * 17, d),
            nn.GELU(),
            nn.Dropout(c['dropout']),
            nn.Linear(d, d),
        )
        self.ro_time = nn.Embedding(self.horizon, d)
        self.ro_residual = nn.Sequential(
            nn.Linear(3 * d + 2, d),
            nn.GELU(),
            nn.Dropout(c['dropout']),
            nn.Linear(d, 4),
        )
        nn.init.zeros_(self.ro_residual[-1].weight)
        nn.init.zeros_(self.ro_residual[-1].bias)
        self.register_buffer('cond_mean', torch.tensor(norm['condition_mean'][:4], dtype=torch.float32))
        self.register_buffer('cond_std', torch.tensor(norm['condition_std'][:4], dtype=torch.float32))

    def geom_parameters(self):
        prefixes = (
            'spatial.', 'position.', 'condition.', 'history_gru.', 'time_embedding.', 'query',
            'stages.0.', 'stages.1.', 'flow_head.', 'point_head.', 'flow_projection.', 'point_bridge.',
        )
        return [p for n, p in self.named_parameters() if p.requires_grad and (n == 'query' or n.startswith(prefixes))]

    def future_parameters(self):
        prefixes = ('stages.2.', 'future_head.', 'point_projection.', 'future_bridge.')
        return [p for n, p in self.named_parameters() if p.requires_grad and n.startswith(prefixes)]

    def world_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('ro_') and p.requires_grad]

    def readout_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith('ro_') and p.requires_grad]

    def streams(self, inputs, intervention=None):
        assert intervention in [None, 'zero_flow', 'zero_pointmap']
        q0, C, Cmask, current, valid, temporal = self.encode_history(inputs)
        b = len(current)
        h = self.horizon
        d = self.width

        def grid(q):
            return q.reshape(b, h, 256, d).permute(0, 1, 3, 2).reshape(b * h, d, 16, 16)

        def tokens(v):
            return v.reshape(b, h, d, 256).permute(0, 1, 3, 2).reshape(b, h * 256, d)

        future_mask = (~valid[:, None].expand(-1, h, -1, -1)).reshape(b, h * 256)
        qF = self.stages[0](q0, C, Cmask, future_mask, self.checkpoint_enabled)
        flow = pointmap = None
        if self.variant != 'direct':
            flow = (
                F.interpolate(self.flow_head(grid(qF)), size=(64, 64), mode='bilinear', align_corners=False) * 256
            ).reshape(b, h, 2, 64, 64)

        if self.variant == 'chain':
            used = flow if intervention != 'zero_flow' else torch.zeros_like(flow)
            f16 = F.interpolate(
                used.reshape(b * h, 2, 64, 64), size=(16, 16), mode='bilinear', align_corners=False
            ).reshape(b, h, 2, 16, 16)
            transports, carried_flows, supports = [], [], []
            carried = current
            support_valid = valid.to(current.dtype)
            for step in range(h):
                carried_all, support = splat(torch.cat([carried, f16[:, step] / 256], 1), f16[:, step], support_valid)
                carried = carried_all[:, :d]
                transports.append(carried)
                carried_flows.append(carried_all[:, d:])
                supports.append(support.clamp_max(1))
                support_valid = support[:, 0].clamp_max(1)
            transported = torch.stack(transports, 1)
            carried_flow = torch.stack(carried_flows, 1)
            support = torch.stack(supports, 1)
            numericF = tokens(self.flow_projection(f16.reshape(b * h, 2, 16, 16) / 256)) + temporal.expand(
                b, -1, 256, -1
            ).reshape(b, h * 256, d)
            qP = q0 + tokens(
                self.point_bridge(torch.cat([transported, carried_flow, support], 2).reshape(b * h, d + 3, 16, 16))
            )
            memoryP = torch.cat([C, numericF], 1)
            maskP = torch.cat([Cmask, future_mask], 1)
        else:
            qP, memoryP, maskP = qF, C, Cmask

        qP = self.stages[1](qP, memoryP, maskP, future_mask, self.checkpoint_enabled)
        if self.variant != 'direct':
            raw = F.interpolate(self.point_head(grid(qP)), size=(64, 64), mode='bilinear', align_corners=False)
            pointmap = (torch.cat([raw[:, :2], F.softplus(raw[:, 2:3]) + 1e-4], 1) * self.point_scale).reshape(
                b, h, 3, 64, 64
            )

        if self.variant == 'chain':
            usedP = pointmap if intervention != 'zero_pointmap' else torch.zeros_like(pointmap)
            p16 = (
                F.interpolate(usedP.reshape(b * h, 3, 64, 64), size=(16, 16), mode='bilinear', align_corners=False)
                / self.point_scale
            )
            numericP = tokens(self.point_projection(p16)) + temporal.expand(b, -1, 256, -1).reshape(b, h * 256, d)
            bridge = torch.cat([transported, carried_flow, p16.reshape(b, h, 3, 16, 16), support], 2).reshape(
                b * h, d + 6, 16, 16
            )
            qZ = q0 + tokens(self.future_bridge(bridge))
            memoryZ = torch.cat([C, numericF, numericP], 1)
            maskZ = torch.cat([Cmask, future_mask, future_mask], 1)
        else:
            qZ, memoryZ, maskZ = qP, C, Cmask

        qZ = self.stages[2](qZ, memoryZ, maskZ, future_mask, self.checkpoint_enabled)
        future = self.future_head(grid(qZ)).reshape(b, h, 416, 16, 16) + inputs['fusion'][:, -1, None]
        out = dict(future=future, current_valid=valid)
        if flow is not None:
            out.update(flow=flow, pointmap=pointmap)
        return out

    def history_states(self, inputs):
        return inputs['conditions'][..., :4] * self.cond_std + self.cond_mean

    def readout(self, inputs, future, future_valid=None):
        """Predict future box states via differential template correlation and motion residual."""
        current = inputs['fusion'][:, -1]
        cur_valid = inputs['token_valid'][:, -1]
        ref = inputs['reference_positions']
        origin = inputs['origin']
        b, h = future.shape[:2]
        d = self.width

        wh = origin[:, 2:].clamp(-12, 4).exp().clamp_min(1e-3)
        rel = ((ref - origin[:, None, None, :2]) / wh[:, None, None]).clamp(-8, 8)
        rad = (rel.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        pos = self.ro_pos(torch.cat([rel, rad], -1))
        template = self.ro_template(self.sample_template(current, ref, origin))
        temperature = self.ro_log_temperature.clamp(-3, 3).exp()

        def locate(features, valid, n_rep):
            pos_r = pos.repeat_interleave(n_rep, 0)
            ref_r = ref.repeat_interleave(n_rep, 0)
            t_r = template.repeat_interleave(n_rep, 0)
            k = self.ro_token(features).permute(0, 2, 3, 1) + pos_r
            logit = (self.ro_key(k) * t_r[:, None, None]).sum(-1) / math.sqrt(d) + self.ro_prior(pos_r).squeeze(-1)
            logit = (logit / temperature).masked_fill(~valid, -1e4)
            weight = torch.softmax(logit.flatten(1), 1).view_as(logit)
            point = (weight[..., None] * ref_r).sum((1, 2))
            attended = (weight[..., None] * k).sum((1, 2))
            return point, attended, logit

        p0, a0, logit0 = locate(current, cur_valid, 1)
        if future_valid is None:
            fv = cur_valid[:, None].expand(-1, h, -1, -1)
        else:
            empty = ~future_valid.flatten(2).any(-1)
            fv = torch.where(empty[..., None, None], cur_valid[:, None].expand(-1, h, -1, -1), future_valid)

        ph, ah, logith = locate(future.reshape(b * h, 416, 16, 16), fv.reshape(b * h, 16, 16), h)
        ph = ph.reshape(b, h, 2)
        ah = ah.reshape(b, h, d)
        logith = logith.reshape(b, h, 16, 16)

        states = self.history_states(inputs)
        rel_states = torch.cat(
            [(states[..., :2] - origin[:, None, :2]) / wh[:, None], states[..., 2:] - origin[:, None, 2:]],
            -1,
        )
        vel_states = rel_states[:, 1:] - rel_states[:, :-1]
        inv_cond = inputs['conditions'][..., 4:].flatten(1).clamp(-20, 20)
        hist_in = torch.cat([vel_states.flatten(1).clamp(-20, 20), inv_cond], -1)
        hist = self.ro_history(hist_in)
        delta_p_norm = ((ph - p0[:, None]) / wh[:, None]).clamp(-16, 16)
        residual = self.ro_residual(
            torch.cat(
                [
                    ah - a0[:, None],
                    delta_p_norm,
                    hist[:, None].expand(-1, h, -1),
                    self.ro_time.weight[None].expand(b, -1, -1),
                ],
                -1,
            )
        )
        center = origin[:, None, :2] + (ph - p0[:, None]) + residual[..., :2] * wh[:, None]
        size = origin[:, None, 2:] + residual[..., 2:].clamp(-3, 3)
        return dict(
            means=torch.cat([center, size], -1),
            logits=logith,
            current_logits=logit0,
            located=ph,
            located_current=p0,
            readout_valid=fv,
        )

    @staticmethod
    def sample_template(current, ref, origin):
        """Bilinearly sample 3x3 features inside the current box to form the readout template."""
        x0, y0 = ref[:, 0, 0, 0], ref[:, 0, 0, 1]
        dx, dy = ref[:, 0, 1, 0] - x0, ref[:, 1, 0, 1] - y0
        wh = origin[:, 2:].clamp(-12, 4).exp()
        frac = current.new_tensor([-0.25, 0.0, 0.25])
        px = origin[:, None, None, 0] + frac[None, None, :] * wh[:, None, None, 0]
        py = origin[:, None, None, 1] + frac[None, :, None] * wh[:, None, None, 1]
        px, py = torch.broadcast_tensors(px, py)
        gx = ((px - x0[:, None, None]) / dx[:, None, None] + 0.5) * 2 / 16 - 1
        gy = ((py - y0[:, None, None]) / dy[:, None, None] + 0.5) * 2 / 16 - 1
        sampled = F.grid_sample(
            current, torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=False
        )
        return sampled.mean((-2, -1))

    def spatial_decode(self, inputs, geometry, future):
        """Decode predicted future features using the frozen LightFC-X localization head."""
        b, h = future.shape[:2]
        raw = geometry['current_raw'][:, None] + torch.where(
            geometry['delta_valid'][:, None, None],
            (future - inputs['fusion'][:, -1, None]) * self.feature_std,
            torch.zeros_like(future),
        )
        pieces = {k: [] for k in ['score_map', 'size_map', 'offset_map', 'response_hann', 'bbox_crop_normalized']}
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=self.head_tf32):
            for value in raw.reshape(b * h, 416, 16, 16):
                out = self.localization_head(value[None])
                response = self.head_hann * out['score_map']
                for k in ['score_map', 'size_map', 'offset_map']:
                    pieces[k].append(out[k])
                pieces['response_hann'].append(response)
                pieces['bbox_crop_normalized'].append(
                    self.localization_head.cal_bbox(response, out['size_map'], out['offset_map']).reshape(1, 4)
                )
        result = {k: torch.cat(v, 0).reshape(b, h, *v[0].shape[1:]) for k, v in pieces.items()}
        result.update(raw_head_feature=raw, hann=self.head_hann)
        return result

    def forward(self, inputs, geometry=None, intervention=None, state_grad_scale=1.0, with_spatial=False):
        assert set(inputs) == INPUT_KEYS, 'Unexpected input key set'
        s = self.streams(inputs, intervention)
        z = s['future'] if state_grad_scale == 1.0 else GradScale.apply(s['future'], state_grad_scale)
        s.update(self.readout(inputs, z))
        if with_spatial:
            assert geometry is not None and set(geometry) == {'current_raw', 'delta_valid'}
            s.update(self.spatial_decode(inputs, geometry, s['future']))
        return s
