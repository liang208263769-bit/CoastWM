"""Three-stage directed latent world model base architecture (C -> F -> P -> Z)."""

import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

INPUT_KEYS = {
    'feature_valid',
    'token_positions',
    'reference_positions',
    'conditions',
    'origin',
    'time_offsets',
    'crop_scale',
    'fusion',
    'token_valid',
}


def splat(source, flow, valid):
    """Differentiable bilinear forward splatting on a 16x16 grid (flow in 256-px units)."""
    b, c, h, w = source.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=source.device, dtype=source.dtype),
        torch.arange(w, device=source.device, dtype=source.dtype),
        indexing='ij',
    )
    x = xx[None] + flow[:, 0] * (w / 256.0)
    y = yy[None] + flow[:, 1] * (h / 256.0)
    x0, y0 = torch.floor(x), torch.floor(y)

    numerator = source.new_zeros(b, c, h * w)
    denominator = source.new_zeros(b, 1, h * w)
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        xi, yi = x0 + dx, y0 + dy
        weight = (
            (1.0 - (x - xi).abs())
            * (1.0 - (y - yi).abs())
            * valid
            * ((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h))
        )
        address = (yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)).long().flatten(1)
        weight = weight.flatten(1)[:, None]
        numerator = numerator.scatter_add(2, address[:, None].expand(-1, c, -1), source.flatten(2) * weight)
        denominator = denominator.scatter_add(2, address[:, None], weight)
    return (numerator / denominator.clamp_min(1e-6)).reshape(b, c, h, w), denominator.reshape(b, 1, h, w)


class WholeStage(nn.Module):
    """Transformer decoder stack with bidirectional self-attention across H*256 queries."""

    def __init__(self, c):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            c['width'],
            c['heads'],
            dim_feedforward=c['width'] * 4,
            dropout=c['dropout'],
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(c['layers_per_stage'])])
        self.norm = nn.LayerNorm(c['width'])

    def forward(self, q, memory, key_padding, query_padding, use_checkpoint=False):
        for layer in self.layers:
            if use_checkpoint and self.training:
                def run(a, b, layer=layer, key_padding=key_padding, query_padding=query_padding):
                    return layer(a, b, tgt_key_padding_mask=query_padding, memory_key_padding_mask=key_padding)

                q = checkpoint(run, q, memory)
            else:
                q = layer(q, memory, tgt_key_padding_mask=query_padding, memory_key_padding_mask=key_padding)
        return self.norm(q)


class SegmentModel(nn.Module):
    """Base multi-step world model supporting 'chain', 'direct_aux', and 'direct' variants."""

    def __init__(self, c, norm, variant, head, hann):
        super().__init__()
        assert variant in ['chain', 'direct', 'direct_aux']
        self.variant = variant
        self.horizon = c['horizon']
        self.width = d = c['width']
        self.checkpoint_enabled = c['activation_checkpointing']
        self.head_tf32 = c['head_cudnn_allow_tf32']
        self.point_scale = float(norm['point_scale'])

        self.spatial = nn.Conv2d(416, d, 1)
        self.position = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.condition = nn.Sequential(nn.Linear(21, d), nn.GELU(), nn.Linear(d, d))
        self.history_gru = nn.GRU(d * 2, d, batch_first=True)
        self.time_embedding = nn.Embedding(self.horizon, d)
        self.query = nn.Parameter(torch.empty(1, 256, d))
        nn.init.normal_(self.query, std=0.02)

        self.stages = nn.ModuleList([WholeStage(c) for _ in range(3)])
        self.flow_head = nn.Conv2d(d, 2, 1)
        self.point_head = nn.Conv2d(d, 3, 1)
        self.future_head = nn.Conv2d(d, 416, 1)
        self.flow_projection = nn.Conv2d(2, d, 1)
        self.point_projection = nn.Conv2d(3, d, 1)
        self.point_bridge = nn.Conv2d(d + 3, d, 1)
        self.future_bridge = nn.Conv2d(d + 6, d, 1)
        self.state_projection = nn.Linear(416, d)
        self.state_readout = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))

        for module in [self.flow_head, self.future_head, self.state_readout[-1]]:
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.normal_(self.point_head.weight, std=0.001)
        nn.init.zeros_(self.point_head.bias)

        self.register_buffer(
            'feature_std',
            torch.tensor(norm['feature_std'], dtype=torch.float32)[None, None, :, None, None].contiguous(),
        )
        self.register_buffer('state_scale', torch.tensor(norm['state_scale'], dtype=torch.float32).contiguous())
        self.register_buffer('head_hann', hann.detach().clone().contiguous())
        self.localization_head = head
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()

    def train(self, mode=True):
        super().train(mode)
        self.localization_head.eval()
        return self

    def encode_history(self, x):
        b, l, c, h, w = x['fusion'].shape
        assert l == 8 and (c, h, w) == (416, 16, 16)
        valid = x['token_valid'] & x['feature_valid'][..., None, None]
        assert bool(valid[:, -1].flatten(1).any(1).all()), 'Current reference frame must contain valid tokens'

        feature = self.spatial(x['fusion'].reshape(b * l, c, h, w)).reshape(b, l, self.width, h, w)
        pooled = (feature * valid[:, :, None]).sum((-2, -1)) / valid.sum((-2, -1)).clamp_min(1)[:, :, None]
        conditions = self.condition(x['conditions'])
        _, hidden = self.history_gru(torch.cat([pooled, conditions], -1))
        hidden = hidden[0]

        time = x['time_offsets'][..., None, None, None].expand(-1, -1, 16, 16, 1)
        scale = x['crop_scale'][:, :, None, None, :].expand(-1, -1, 16, 16, -1)
        position = self.position(torch.cat([x['token_positions'], time, scale], -1))
        spatial = (feature.permute(0, 1, 3, 4, 2) + position).reshape(b, l * 256, self.width)
        memory = torch.cat([spatial, conditions], 1)
        mask = torch.cat(
            [~valid.reshape(b, l * 256), torch.zeros((b, l), dtype=torch.bool, device=memory.device)],
            1,
        )
        base = (
            feature[:, -1].flatten(2).transpose(1, 2)
            + position[:, -1].reshape(b, 256, self.width)
            + hidden[:, None]
            + self.query
        )
        temporal = self.time_embedding.weight[None, :, None, :]
        q = (base[:, None] + temporal).reshape(b, self.horizon * 256, self.width)
        return q, memory, mask, feature[:, -1], valid[:, -1], temporal

    def forward(self, inputs, geometry, intervention=None):
        assert set(inputs) == INPUT_KEYS, 'Unexpected input key set'
        assert set(geometry) == {'current_raw', 'delta_valid'}, 'Unexpected geometry key set'
        assert intervention in [None, 'zero_flow', 'zero_pointmap']
        assert not self.localization_head.training and not any(
            p.requires_grad for p in self.localization_head.parameters()
        )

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
        pooled = (future * valid[:, None, None]).sum((-2, -1)) / valid.sum((-2, -1)).clamp_min(1)[:, None, None]
        state_feature = self.state_projection(pooled) + self.time_embedding.weight[None]
        means = inputs['origin'][:, None] + self.state_readout(state_feature) * self.state_scale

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
        result.update(means=means, future=future, raw_head_feature=raw, hann=self.head_hann)
        if flow is not None:
            result.update(flow=flow, pointmap=pointmap)
        return result
